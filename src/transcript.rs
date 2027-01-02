//! Crash-safe session transcript and the supervised ASR worker that fills it.
//!
//! The worker consumes finalized-turn events published by the diarizers, reads each
//! finished intervention WAV off disk, and appends one JSON object per recognized turn
//! to `transcript.jsonl` in the session directory. It never runs on a capture or
//! diarizer thread, never holds PCM, and is bounded by the audio its queued turns
//! reference, so a slow or stuck ASR pass costs transcript lines, never audio.

use std::fs;
use std::fs::File;
use std::io::Write;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{
  Receiver, RecvTimeoutError, SyncSender, TryRecvError, TrySendError, sync_channel,
};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};

use crate::diarization::{FinalizedTurn, SplitReason, TurnSink};
use crate::speaker_map::{
  AutoEvidence, SessionSpeakers, session_auto_speakers_path, session_speakers_path,
  update_auto_evidence,
};
use crate::transcribe::{
  ModelOverrides, PARAKEET_ULTRA, ParakeetTranscriber, Transcriber, hf_cache_roots, read_wav,
  resolve_model_with_roots, to_16k_mono_f32,
};

/// Transcript file name inside the session directory.
pub const TRANSCRIPT_FILE: &str = "transcript.jsonl";
/// Byte bound on the audio referenced by queued turns, mirroring the diarizer channel's
/// 8 MiB target. One turn is always admitted on an empty queue so a large island is not
/// starved, which makes the bound `target + one turn`.
pub const TRANSCRIPT_QUEUE_TARGET_BYTES: u64 = 8 * 1024 * 1024;
/// Hard message valve, independent of the byte bound.
pub const TRANSCRIPT_QUEUE_MESSAGES: usize = 256;
/// Budget the worker may spend transcribing turns that were already queued when the
/// recorder closed the queue. Beyond it the remaining turns are dropped and counted, so
/// pressing stop never waits on an unbounded amount of ASR work (audio is already
/// complete and synced by then). One in-flight turn cannot be interrupted.
///
/// Kept at 30 s on measurement rather than guess: `examples/transcript_bench` over 48
/// stratified turns of the real 608-intervention session
/// `notes/simulation-live/2026-12-31_15-37-28` measures ~0.057 ASR wall-seconds per
/// audio-second on this production path (p50 ~0.06, p95 ~0.11), measured with the machine
/// otherwise idle and the ASR call alone, so it is a lower bound: a real stop also faces
/// diarizer/ONNX work and chunk `sync_data` contention, and run-to-run drift here is under
/// half a thousandth of RTF. So the largest backlog admission allows (the 8 MiB target:
/// 262.1 s of audio in 43 turns on that session) drains in ~15 s and the whole 478 s sample
/// drains in ~27 s with nothing dropped. The margin is machine-dependent — at the measured
/// p95 that sample needs ~55 s, and the worst-case backlog ~30 s — so re-measure on the
/// slowest deployment target before changing this.
pub const TRANSCRIPT_SHUTDOWN_BUDGET: Duration = Duration::from_secs(30);
/// Entries returned by a live snapshot: the TUI pane needs a screenful, and capping the
/// clone bounds how long the state mutex is held against the diarizer's drop accounting.
pub const TRANSCRIPT_SNAPSHOT_TAIL: usize = 500;
/// Shutdown poll interval: the worker exits within one interval of `shutdown()` even if
/// a sender leaks somewhere, so `Recorder::stop` can never hang on the ASR worker.
pub const TRANSCRIPT_SHUTDOWN_POLL: Duration = Duration::from_millis(100);
/// In-memory snapshot cap; older entries fall out of the live snapshot (the file keeps
/// everything) so a long session cannot grow the snapshot without bound.
pub const MAX_SNAPSHOT_ENTRIES: usize = 10_000;

/// One recognized turn, as written to `transcript.jsonl`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranscriptEntry {
  pub track_id: String,
  pub file: String,
  /// Track-local diarizer label: `S1..Sn` or `U`.
  pub speaker: String,
  /// Legacy embedded identity fields, read only from transcripts written before the
  /// session speaker maps (`speakers.json`/`speakers.auto.json`). New lines leave them
  /// `None` and omit them.
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub speaker_id: Option<String>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub speaker_name: Option<String>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub speaker_score: Option<f32>,
  pub start_ms: u64,
  pub duration_ms: u64,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub lang: Option<String>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub lang_prob: Option<f32>,
  /// Open-set probability mass on `en`+`es` (see `transcribe::IN_SCOPE_LANGUAGES`): how
  /// much of the language-ID model's confidence belongs to the languages this deployment
  /// serves. `lang`/`lang_prob` stay the model's honest open-set label either way, and the
  /// field is absent when language ID did not run.
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub in_scope_prob: Option<f32>,
  /// Sequence of the intervention WAV this line was cut from, per track (matches the
  /// `NNNNNN_` prefix of `file`). `None` only in files written before this field existed.
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub turn_seq: Option<u64>,
  /// VAD segment this turn belongs to, per track, counting from 1. A jump means segments
  /// that produced no recognizable line, not a missing line.
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub segment_seq: Option<u64>,
  /// Post-pad gap in ms between this line's start and the end of the previous finalized
  /// turn on the same track: 0 for the first turn and for contiguous files (including
  /// rotation). The reference is the previous finalized turn, not the previous transcript
  /// line, because a turn with empty recognition or a queue drop writes no line.
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub gap_before_ms: Option<u64>,
  /// Why this line ended: `speaker_change`, `pause` (only reachable with a non-default
  /// `merge_gap_ms`), `rotation`, `segment_close` or `session_end`.
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub split_reason: Option<SplitReason>,
  pub text: String,
}

impl TranscriptEntry {
  /// Legacy embedded identity fallback: enrolled name, then profile id, then the local
  /// label. New sessions resolve names from the mutable session speaker map instead.
  pub fn display_name(&self) -> &str {
    crate::speaker_map::legacy_label(
      &self.speaker,
      self.speaker_id.as_deref(),
      self.speaker_name.as_deref(),
    )
  }
}

pub fn transcript_path(session_dir: &Path) -> PathBuf {
  session_dir.join(TRANSCRIPT_FILE)
}

/// Sorts by session time, ties broken by track id (which is index-prefixed).
pub fn sort_entries(entries: &mut [TranscriptEntry]) {
  entries.sort_by(|a, b| {
    a.start_ms
      .cmp(&b.start_ms)
      .then_with(|| a.track_id.cmp(&b.track_id))
  });
}

/// Append-only JSONL writer: one fsynced object per line, created lazily so a session
/// that recognizes nothing has no transcript file. A failed append is rolled back to the
/// last complete line and disables the writer, so the file can never gain a corrupt
/// mid-file line that would make the whole transcript unreadable.
#[derive(Debug)]
pub struct TranscriptWriter {
  path: PathBuf,
  file: Option<File>,
  written: usize,
  good_len: u64,
  poisoned: Option<String>,
  #[cfg(test)]
  inject_failure: bool,
}

impl TranscriptWriter {
  pub fn new(path: &Path) -> Self {
    Self {
      path: path.to_path_buf(),
      file: None,
      written: 0,
      good_len: 0,
      poisoned: None,
      #[cfg(test)]
      inject_failure: false,
    }
  }

  #[cfg(test)]
  pub fn fail_next_append(&mut self) {
    self.inject_failure = true;
  }

  pub fn written(&self) -> usize {
    self.written
  }

  pub fn append(&mut self, entry: &TranscriptEntry) -> Result<()> {
    if let Some(reason) = &self.poisoned {
      bail!("transcript writer is disabled after an earlier failure: {reason}");
    }
    let mut line = serde_json::to_string(entry).context("serialize transcript entry")?;
    line.push('\n');
    let file = match self.file.as_mut() {
      Some(file) => file,
      None => {
        let file = fs::OpenOptions::new()
          .create(true)
          .append(true)
          .open(&self.path)
          .with_context(|| format!("open transcript {}", self.path.display()))?;
        self.good_len = file.metadata().map(|meta| meta.len()).unwrap_or(0);
        self.file.insert(file)
      }
    };
    let appended = (|| -> Result<()> {
      #[cfg(test)]
      if self.inject_failure {
        self.inject_failure = false;
        // Half a line is exactly the fault the rollback has to survive.
        file.write_all(&line.as_bytes()[..line.len() / 2])?;
        bail!("injected partial write");
      }
      // One buffer, one write, then fsync: the documented crash window is at most the
      // line being appended, even against power loss.
      file
        .write_all(line.as_bytes())
        .with_context(|| format!("write {}", self.path.display()))?;
      file
        .sync_all()
        .with_context(|| format!("sync {}", self.path.display()))
    })();
    if let Err(error) = appended {
      let reason = format!("{error:#}");
      if let Err(truncate_error) = file.set_len(self.good_len) {
        let _ = truncate_error;
      }
      self.poisoned = Some(reason.clone());
      return Err(anyhow!("write {}: {reason}", self.path.display()));
    }
    self.good_len += line.len() as u64;
    self.written += 1;
    Ok(())
  }

  /// Durability point for `Recorder::stop`.
  pub fn sync_to_disk(&mut self) -> Result<()> {
    if let Some(file) = &self.file {
      file
        .sync_all()
        .with_context(|| format!("sync transcript {}", self.path.display()))?;
    }
    Ok(())
  }
}

/// Reads a transcript, tolerating a missing file and a truncated final line (the crash
/// window between the per-line flush and the stop `sync_all`).
pub fn read_transcript(path: &Path) -> Result<Vec<TranscriptEntry>> {
  let text = match fs::read_to_string(path) {
    Ok(text) => text,
    Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
    Err(error) => return Err(error).with_context(|| format!("read {}", path.display())),
  };
  let lines: Vec<&str> = text.lines().collect();
  let mut entries = Vec::with_capacity(lines.len());
  for (index, line) in lines.iter().enumerate() {
    let line = line.trim_end_matches(['\r']);
    if line.is_empty() {
      continue;
    }
    match serde_json::from_str::<TranscriptEntry>(line) {
      Ok(entry) => entries.push(entry),
      Err(_error) if index + 1 == lines.len() => break,
      Err(error) => {
        return Err(anyhow!(
          "{} line {} is corrupt: {error}",
          path.display(),
          index + 1
        ));
      }
    }
  }
  Ok(entries)
}

#[derive(Debug, Default)]
struct SharedState {
  entries: Vec<TranscriptEntry>,
  problem: Option<String>,
}

/// Session-wide transcript state the recorder and TUI read: counters, the first problem,
/// and a bounded live snapshot.
#[derive(Debug)]
pub struct TranscriptShared {
  state: Mutex<SharedState>,
  dropped: AtomicU64,
  written: AtomicU64,
  available: AtomicBool,
}

impl Default for TranscriptShared {
  fn default() -> Self {
    Self {
      state: Mutex::new(SharedState::default()),
      dropped: AtomicU64::new(0),
      written: AtomicU64::new(0),
      available: AtomicBool::new(true),
    }
  }
}

impl TranscriptShared {
  pub fn new() -> Self {
    Self::default()
  }

  pub fn record(&self, entry: TranscriptEntry) {
    let mut state = self
      .state
      .lock()
      .unwrap_or_else(|poisoned| poisoned.into_inner());
    state.entries.push(entry);
    if state.entries.len() > MAX_SNAPSHOT_ENTRIES {
      let excess = state.entries.len() - MAX_SNAPSHOT_ENTRIES;
      state.entries.drain(0..excess);
    }
    self.written.fetch_add(1, Ordering::SeqCst);
  }

  /// First problem wins, like the per-track problem field.
  pub fn set_problem(&self, message: impl Into<String>) {
    let mut state = self
      .state
      .lock()
      .unwrap_or_else(|poisoned| poisoned.into_inner());
    if state.problem.is_none() {
      state.problem = Some(message.into());
    }
  }

  /// Turns off transcription for the session and records why.
  pub fn set_unavailable(&self, message: impl Into<String>) {
    self.available.store(false, Ordering::SeqCst);
    self.set_problem(message);
  }

  pub fn problem(&self) -> Option<String> {
    self
      .state
      .lock()
      .unwrap_or_else(|poisoned| poisoned.into_inner())
      .problem
      .clone()
  }

  /// Counts a turn that produced no transcript line and keeps the first reason; the
  /// counter is atomic and rendered by the TUI, so the stored reason never freezes a
  /// stale count or masks a different later reason. The reason is stored bare: the TUI
  /// adds the "transcript lines dropped" wording once, in `tui::transcript_warning`.
  pub fn count_dropped(&self, reason: &str) {
    self.dropped.fetch_add(1, Ordering::SeqCst);
    self.set_problem(reason);
  }

  pub fn dropped(&self) -> u64 {
    self.dropped.load(Ordering::SeqCst)
  }

  pub fn written(&self) -> u64 {
    self.written.load(Ordering::SeqCst)
  }

  pub fn available(&self) -> bool {
    self.available.load(Ordering::SeqCst)
  }

  /// Live snapshot: the most recent `TRANSCRIPT_SNAPSHOT_TAIL` entries, sorted by
  /// session time. The full transcript is always on disk for the review screen.
  pub fn snapshot(&self) -> Vec<TranscriptEntry> {
    let mut entries = {
      let state = self
        .state
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
      let keep = state.entries.len().min(TRANSCRIPT_SNAPSHOT_TAIL);
      state.entries[state.entries.len() - keep..].to_vec()
    };
    sort_entries(&mut entries);
    entries
  }
}

/// Bounded, non-blocking turn queue shared by every diarizer.
#[derive(Clone)]
pub struct TranscriptQueue {
  sender: SyncSender<FinalizedTurn>,
  shared: Arc<TranscriptShared>,
  queued_bytes: Arc<AtomicU64>,
  admission: Arc<Mutex<bool>>,
  closed: Arc<AtomicBool>,
  target_bytes: u64,
}

impl TranscriptQueue {
  pub fn new(
    shared: Arc<TranscriptShared>,
    messages: usize,
    target_bytes: u64,
  ) -> (Self, Receiver<FinalizedTurn>) {
    let (sender, receiver) = sync_channel::<FinalizedTurn>(messages.max(1));
    (
      Self {
        sender,
        shared,
        queued_bytes: Arc::new(AtomicU64::new(0)),
        admission: Arc::new(Mutex::new(false)),
        closed: Arc::new(AtomicBool::new(false)),
        target_bytes,
      },
      receiver,
    )
  }

  pub fn queued_bytes(&self) -> u64 {
    self.queued_bytes.load(Ordering::SeqCst)
  }

  /// Reserves queue bytes atomically with the cap check, so concurrent diarizers cannot
  /// overshoot the bound or leak bytes past the worker's release. An empty queue always
  /// admits one turn so a large island is never starved.
  fn reserve(&self, bytes: u64) -> bool {
    let mut current = self.queued_bytes.load(Ordering::SeqCst);
    loop {
      if current > 0 && current.saturating_add(bytes) > self.target_bytes {
        return false;
      }
      match self.queued_bytes.compare_exchange_weak(
        current,
        current.saturating_add(bytes),
        Ordering::SeqCst,
        Ordering::SeqCst,
      ) {
        Ok(_) => return true,
        Err(actual) => current = actual,
      }
    }
  }

  fn release(&self, bytes: u64) {
    release_bytes(&self.queued_bytes, bytes);
  }

  /// Tells every sender to stop accepting turns; the worker then drains the queue and
  /// exits. Admission and close share one lock, so once this returns no sender can still
  /// enqueue a turn that the drain would miss. `shutdown` calls this, so a leaked sender
  /// can only delay, never hang, a stop.
  pub fn close(&self) {
    let mut admission = self
      .admission
      .lock()
      .unwrap_or_else(|poisoned| poisoned.into_inner());
    *admission = true;
    self.closed.store(true, Ordering::SeqCst);
  }
}

impl TurnSink for TranscriptQueue {
  /// Never blocks: an over-cap turn is dropped, counted, and reported.
  fn publish(&self, turn: &FinalizedTurn) {
    let bytes = turn.data_bytes;
    let admission = self
      .admission
      .lock()
      .unwrap_or_else(|poisoned| poisoned.into_inner());
    if *admission {
      drop(admission);
      self
        .shared
        .count_dropped("transcript worker is shutting down");
      return;
    }
    if !self.reserve(bytes) {
      drop(admission);
      self
        .shared
        .count_dropped("transcript queue byte cap reached");
      return;
    }
    match self.sender.try_send(turn.clone()) {
      Ok(()) => {
        drop(admission);
      }
      Err(TrySendError::Full(_)) => {
        self.release(bytes);
        drop(admission);
        self.shared.count_dropped("transcript queue full");
      }
      Err(TrySendError::Disconnected(_)) => {
        self.release(bytes);
        drop(admission);
        self.shared.count_dropped("transcript worker is gone");
      }
    }
  }
}

/// Result of shutting the worker down.
#[derive(Debug, Clone, PartialEq)]
pub struct TranscriptSummary {
  pub written: u64,
  pub dropped: u64,
  pub problem: Option<String>,
  pub path: PathBuf,
}

/// The supervised transcript worker plus the queue handle handed to diarizers.
pub struct TranscriptWorker {
  queue: Option<TranscriptQueue>,
  receiver_dropped: bool,
  handle: Option<JoinHandle<()>>,
  shared: Arc<TranscriptShared>,
  path: PathBuf,
}

impl TranscriptWorker {
  /// Starts the worker thread. `factory` builds the transcriber **on the worker
  /// thread**, so resolving, hashing and loading the 740 MB GGUF never stalls
  /// `Recorder::start_with_options`.
  pub fn start<F>(session_dir: &Path, track_ids: Vec<String>, factory: F) -> Self
  where
    F: FnOnce() -> Result<Box<dyn Transcriber>> + Send + 'static,
  {
    Self::start_with(
      Arc::new(TranscriptShared::new()),
      session_dir,
      track_ids,
      factory,
    )
  }

  pub fn start_with<F>(
    shared: Arc<TranscriptShared>,
    session_dir: &Path,
    track_ids: Vec<String>,
    factory: F,
  ) -> Self
  where
    F: FnOnce() -> Result<Box<dyn Transcriber>> + Send + 'static,
  {
    Self::start_with_budget(
      shared,
      session_dir,
      track_ids,
      TRANSCRIPT_SHUTDOWN_BUDGET,
      factory,
    )
  }

  fn start_with_budget<F>(
    shared: Arc<TranscriptShared>,
    session_dir: &Path,
    track_ids: Vec<String>,
    shutdown_budget: Duration,
    factory: F,
  ) -> Self
  where
    F: FnOnce() -> Result<Box<dyn Transcriber>> + Send + 'static,
  {
    let path = transcript_path(session_dir);
    let auto_evidence_path = session_auto_speakers_path(session_dir);
    let manual_path = session_speakers_path(session_dir);
    let (queue, receiver) = TranscriptQueue::new(
      shared.clone(),
      TRANSCRIPT_QUEUE_MESSAGES,
      TRANSCRIPT_QUEUE_TARGET_BYTES,
    );
    // The worker thread takes the byte counter but never a sender: the channel closes
    // exactly when every diarizer and the recorder have dropped theirs.
    let queued_for_thread = queue.queued_bytes.clone();
    let closed_for_thread = queue.closed.clone();
    let shared_for_panic = shared.clone();
    let path_for_thread = path.clone();
    let auto_evidence_path_for_thread = auto_evidence_path;
    let manual_path_for_thread = manual_path;
    let handle = thread::Builder::new()
      .name("transcript".to_string())
      .spawn(move || {
        let shared = shared_for_panic;
        let shared_for_run = shared.clone();
        let outcome = catch_unwind(AssertUnwindSafe(move || {
          run_worker(
            receiver,
            queued_for_thread,
            closed_for_thread,
            shared_for_run,
            path_for_thread,
            auto_evidence_path_for_thread,
            manual_path_for_thread,
            track_ids,
            shutdown_budget,
            factory,
          )
        }));
        match outcome {
          Ok(result) => {
            if let Err(error) = result {
              shared.set_problem(format!("transcript worker stopped: {error:#}"));
            }
          }
          Err(payload) => shared.set_problem(format!(
            "transcript worker panicked: {}",
            crate::recorder::panic_message(payload)
          )),
        }
      });
    match handle {
      Ok(handle) => Self {
        queue: Some(queue),
        receiver_dropped: false,
        handle: Some(handle),
        shared,
        path,
      },
      Err(error) => {
        shared.set_problem(format!("transcript worker could not start: {error}"));
        Self {
          queue: Some(queue),
          receiver_dropped: true,
          handle: None,
          shared,
          path,
        }
      }
    }
  }

  /// Clone this handle for every diarizer thread.
  pub fn queue(&self) -> Option<TranscriptQueue> {
    self.queue.clone()
  }

  pub fn shared(&self) -> Arc<TranscriptShared> {
    self.shared.clone()
  }

  /// Drops the recorder's own senders (the diarizers dropped theirs when they joined)
  /// and joins the worker, which drains what is queued and syncs the file.
  pub fn shutdown(mut self) -> TranscriptSummary {
    let shared = self.shared.clone();
    if let Some(queue) = self.queue.take() {
      queue.close();
      drop(queue);
    }
    if !self.receiver_dropped
      && let Some(handle) = self.handle.take()
      && handle.join().is_err()
    {
      shared.set_problem("transcript worker thread panicked");
    }
    TranscriptSummary {
      written: shared.written(),
      dropped: shared.dropped(),
      problem: shared.problem(),
      path: self.path.clone(),
    }
  }
}

fn release_bytes(counter: &AtomicU64, bytes: u64) {
  let mut current = counter.load(Ordering::SeqCst);
  loop {
    let next = current.saturating_sub(bytes);
    match counter.compare_exchange_weak(current, next, Ordering::SeqCst, Ordering::SeqCst) {
      Ok(_) => break,
      Err(actual) => current = actual,
    }
  }
}

fn count_queued_drops(
  receiver: &Receiver<FinalizedTurn>,
  queued_bytes: &AtomicU64,
  shared: &TranscriptShared,
  reason: &str,
) -> usize {
  let mut counted = 0usize;
  while let Ok(turn) = receiver.try_recv() {
    release_bytes(queued_bytes, turn.data_bytes);
    shared.count_dropped(reason);
    counted += 1;
  }
  counted
}

#[allow(clippy::too_many_arguments)]
fn run_worker<F>(
  receiver: Receiver<FinalizedTurn>,
  queued_bytes: Arc<AtomicU64>,
  closed: Arc<AtomicBool>,
  shared: Arc<TranscriptShared>,
  path: PathBuf,
  auto_evidence_path: PathBuf,
  manual_path: PathBuf,
  track_ids: Vec<String>,
  shutdown_budget: Duration,
  factory: F,
) -> Result<()>
where
  F: FnOnce() -> Result<Box<dyn Transcriber>>,
{
  // A failed model load disables transcription for the session, but the thread keeps
  // consuming until every sender is gone so no turn vanishes uncounted.
  let mut transcriber = match factory() {
    Ok(transcriber) => Some(transcriber),
    Err(error) => {
      shared.set_unavailable(format!("transcription disabled: {error:#}"));
      None
    }
  };
  let mut writer = TranscriptWriter::new(&path);
  // Once the recorder closes the queue, remaining turns get at most
  // `shutdown_budget` of ASR time; the rest are dropped and counted, so stop never
  // waits on an unbounded backlog (audio is already complete and synced by then).
  let mut shutdown_deadline: Option<Instant> = None;
  loop {
    let received = match receiver.recv_timeout(TRANSCRIPT_SHUTDOWN_POLL) {
      Ok(turn) => Some(turn),
      Err(RecvTimeoutError::Disconnected) => None,
      Err(RecvTimeoutError::Timeout) => {
        if closed.load(Ordering::SeqCst) {
          // Closed admission means no new turn can arrive, so an empty channel is final.
          match receiver.try_recv() {
            Ok(turn) => Some(turn),
            Err(TryRecvError::Empty) | Err(TryRecvError::Disconnected) => None,
          }
        } else {
          continue;
        }
      }
    };
    let Some(turn) = received else { break };
    release_bytes(&queued_bytes, turn.data_bytes);
    match transcriber.as_mut() {
      Some(model) => process_turn(
        model.as_mut(),
        &mut writer,
        &turn,
        &track_ids,
        &auto_evidence_path,
        &manual_path,
        &shared,
      ),
      None => {
        shared.count_dropped("transcription was disabled before the turn could be recognized")
      }
    }
    if transcriber.is_some() && closed.load(Ordering::SeqCst) {
      let deadline = *shutdown_deadline.get_or_insert_with(|| Instant::now() + shutdown_budget);
      if Instant::now() >= deadline {
        count_queued_drops(
          &receiver,
          &queued_bytes,
          &shared,
          "transcript shutdown budget exhausted",
        );
        break;
      }
    }
  }
  writer.sync_to_disk()?;
  Ok(())
}

fn process_turn(
  transcriber: &mut dyn Transcriber,
  writer: &mut TranscriptWriter,
  turn: &FinalizedTurn,
  track_ids: &[String],
  auto_evidence_path: &Path,
  manual_path: &Path,
  shared: &TranscriptShared,
) {
  let track_id = track_ids
    .get(turn.track_index)
    .cloned()
    .unwrap_or_else(|| format!("track-{}", turn.track_index));
  let manual_override = SessionSpeakers::load(manual_path)
    .map(|map| map.entry(&track_id, &turn.speaker).is_some())
    .unwrap_or(false);
  if !manual_override && (turn.matched_id.is_some() || !turn.candidates.is_empty()) {
    let evidence = AutoEvidence {
      speaker_id: turn.matched_id.as_deref(),
      speaker_name: turn.matched_name.as_deref(),
      speaker_score: turn.matched_score,
      candidates: &turn.candidates,
    };
    if let Err(error) = update_auto_evidence(auto_evidence_path, &track_id, &turn.speaker, evidence)
    {
      shared.set_problem(format!("session speaker evidence update failed: {error:#}"));
    }
  }
  let Some(path) = turn.path.as_ref() else {
    shared.count_dropped("turn has no audio file");
    return;
  };
  let wav = match read_wav(path) {
    Ok(wav) => wav,
    Err(error) => {
      shared.count_dropped(&format!("could not read {}: {error:#}", path.display()));
      return;
    }
  };
  let samples = match to_16k_mono_f32(&wav.spec, &wav.pcm) {
    Ok(samples) => samples,
    Err(error) => {
      shared.count_dropped(&format!("could not convert {}: {error:#}", path.display()));
      return;
    }
  };
  let recognized = match transcriber.transcribe(&samples) {
    Ok(recognized) => recognized,
    Err(error) => {
      shared.count_dropped(&format!("transcription failed: {error:#}"));
      return;
    }
  };
  let text = recognized.text.trim();
  if text.is_empty() {
    // Nothing recognizable (silence, noise): not a failure, and no line is written.
    return;
  }
  let entry = TranscriptEntry {
    track_id,
    file: turn.file.clone(),
    speaker: turn.speaker.clone(),
    // Identity is mutable and lives in the session speaker map, never in transcript lines.
    speaker_id: None,
    speaker_name: None,
    speaker_score: None,
    start_ms: turn.start_ms,
    duration_ms: turn.duration_ms,
    lang: recognized.language,
    lang_prob: recognized.language_probability,
    in_scope_prob: recognized.in_scope_probability,
    turn_seq: Some(turn.turn_seq),
    segment_seq: Some(turn.segment_seq),
    gap_before_ms: Some(turn.gap_before_ms),
    split_reason: Some(turn.split_reason),
    text: text.to_string(),
  };
  match writer.append(&entry) {
    Ok(()) => shared.record(entry),
    Err(error) => shared.count_dropped(&format!("could not append transcript: {error:#}")),
  }
}

/// Production transcriber factory: resolve + verify the pinned GGUFs, then load.
pub fn real_transcriber(
  models_dir: &Path,
  overrides: &ModelOverrides,
) -> Result<Box<dyn Transcriber>> {
  ParakeetTranscriber::open_resolved(models_dir, overrides)
    .map(|transcriber| Box::new(transcriber) as Box<dyn Transcriber>)
}

/// Cheap start-time probe: resolves the pinned ASR GGUF path only, no hashing and no
/// load, so the picker can say "transcription unavailable" before recording starts.
pub fn availability_reason(models_dir: &Path, overrides: &ModelOverrides) -> Option<String> {
  availability_reason_in(models_dir, overrides, &hf_cache_roots())
}

/// Probe with explicit Hugging Face cache roots so a test does not depend on the real
/// download cache.
fn availability_reason_in(
  models_dir: &Path,
  overrides: &ModelOverrides,
  roots: &[PathBuf],
) -> Option<String> {
  match resolve_model_with_roots(&PARAKEET_ULTRA, overrides.asr.as_deref(), models_dir, roots) {
    Ok(path) => {
      if path
        .metadata()
        .is_ok_and(|meta| meta.len() != PARAKEET_ULTRA.size_bytes)
      {
        Some(format!(
          "{} has the wrong size; transcription is disabled",
          path.display()
        ))
      } else {
        None
      }
    }
    Err(error) => Some(format!("{error:#}")),
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::diarization::{DiarizationConfig, LiveSplitter, SpeakerEmbedder};
  use crate::pulse::{Device, DeviceKind, SampleFormat, SampleSpec};
  use crate::recorder::TrackShared;
  use crate::session::ManifestStore;
  use crate::transcribe::Transcribed;
  use crate::vad::{GateFrame, VadConfig};
  use crate::wav::WavChunkWriter;
  use anyhow::bail;
  use chrono::{Local, TimeZone};
  use std::sync::Mutex;
  use std::time::{SystemTime, UNIX_EPOCH};

  fn temp_dir(tag: &str) -> PathBuf {
    let unique = SystemTime::now()
      .duration_since(UNIX_EPOCH)
      .map(|since| since.as_nanos())
      .unwrap_or(0);
    let path = std::env::temp_dir().join(format!(
      "dnotetaker-transcript-{tag}-{}-{unique}",
      std::process::id()
    ));
    fs::create_dir_all(&path).expect("create temp dir");
    path
  }

  fn entry(track_id: &str, start_ms: u64, text: &str) -> TranscriptEntry {
    TranscriptEntry {
      track_id: track_id.to_string(),
      file: format!("01-mic/interventions/000001_S1_{start_ms:09}ms.wav"),
      speaker: "S1".to_string(),
      speaker_id: None,
      speaker_name: None,
      speaker_score: None,
      start_ms,
      duration_ms: 1_000,
      lang: Some("en".to_string()),
      lang_prob: Some(0.9),
      in_scope_prob: Some(0.95),
      turn_seq: None,
      segment_seq: None,
      gap_before_ms: None,
      split_reason: None,
      text: text.to_string(),
    }
  }

  /// A `transcript.jsonl` written before the provenance fields existed must still read,
  /// with the four fields `None`, and must serialize without them; a line written by the
  /// current producer carries all four.
  #[test]
  fn entry_provenance_legacy_lines_read_none_and_current_lines_carry_all_four() {
    let dir = temp_dir("entry-provenance");
    let path = transcript_path(&dir);
    let legacy = concat!(
      "{\"track_id\":\"01-mic\",",
      "\"file\":\"01-mic/interventions/000001_S1_000000000ms.wav\",",
      "\"speaker\":\"S1\",\"start_ms\":0,\"duration_ms\":1000,",
      "\"lang\":\"en\",\"lang_prob\":0.9,\"text\":\"older session line\"}"
    );
    fs::write(&path, format!("{legacy}\n")).expect("write legacy line");
    let legacy_entries = read_transcript(&path).expect("legacy transcript must read");
    assert_eq!(legacy_entries.len(), 1);
    let old = &legacy_entries[0];
    assert_eq!(old.text, "older session line");
    assert_eq!(old.turn_seq, None, "a pre-plan line has no turn sequence");
    assert_eq!(old.segment_seq, None);
    assert_eq!(old.gap_before_ms, None);
    assert_eq!(old.split_reason, None);

    let mut current = entry("01-mic", 12_000, "current line");
    current.turn_seq = Some(7);
    current.segment_seq = Some(3);
    current.gap_before_ms = Some(120);
    current.split_reason = Some(SplitReason::SessionEnd);
    let json = serde_json::to_string(&current).expect("serialize current entry");
    assert!(json.contains("\"turn_seq\":7"), "{json}");
    assert!(json.contains("\"segment_seq\":3"), "{json}");
    assert!(json.contains("\"gap_before_ms\":120"), "{json}");
    assert!(json.contains("\"split_reason\":\"session_end\""), "{json}");

    let bare_json =
      serde_json::to_string(&entry("01-mic", 0, "shaped like a legacy line")).expect("serialize");
    assert!(
      !bare_json.contains("turn_seq") && !bare_json.contains("split_reason"),
      "absent provenance is omitted, not written as null: {bare_json}"
    );

    {
      use std::io::Write as _;
      let mut handle = std::fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .expect("open transcript for append");
      handle
        .write_all(format!("{json}\n").as_bytes())
        .expect("append current line");
    }
    let entries = read_transcript(&path).expect("mixed transcript must read");
    assert_eq!(entries.len(), 2, "old and new lines coexist in one file");
    assert_eq!(entries[1].turn_seq, Some(7));
    assert_eq!(entries[1].segment_seq, Some(3));
    assert_eq!(entries[1].gap_before_ms, Some(120));
    assert_eq!(entries[1].split_reason, Some(SplitReason::SessionEnd));
    assert_eq!(
      entries[0].split_reason, None,
      "the older line stays untouched"
    );
    fs::remove_dir_all(dir).expect("clean temp dir");
  }

  /// Writes an intervention-shaped WAV and returns the metadata a turn would carry.
  fn intervention_turn(dir: &Path, name: &str, rate: u32, frames: usize) -> FinalizedTurn {
    let spec = SampleSpec {
      format: SampleFormat::S16Le,
      channels: 1,
      rate,
    };
    let path = dir.join(name);
    let mut writer = WavChunkWriter::create(&path, spec).expect("create wav");
    let mut pcm = Vec::new();
    for index in 0..frames {
      pcm.extend_from_slice(&((index % 500) as i16).to_le_bytes());
    }
    writer.write_pcm(&pcm).expect("write pcm");
    let data_bytes = writer.finish().expect("finish wav");
    FinalizedTurn {
      file: format!("01-mic/interventions/{name}"),
      path: Some(path),
      track_index: 0,
      speaker: "S1".to_string(),
      start_ms: 0,
      duration_ms: (frames as u64 * 1_000) / u64::from(rate),
      data_bytes,
      confidence: Some(0.8),
      uncertain: false,
      matched_id: Some("spk_0001".to_string()),
      matched_name: Some("Ada Q".to_string()),
      matched_score: Some(0.91),
      candidates: vec![crate::speakers::SpeakerCandidate {
        profile_id: "spk_0001".to_string(),
        name: Some("Ada Q".to_string()),
        score: 0.91,
      }],
      turn_seq: 1,
      segment_seq: 1,
      gap_before_ms: 0,
      split_reason: SplitReason::SegmentClose,
    }
  }

  #[derive(Clone, Default)]
  struct ScriptedTranscriber {
    texts: Arc<Mutex<Vec<String>>>,
    seen: Arc<Mutex<Vec<usize>>>,
  }

  impl ScriptedTranscriber {
    fn new(texts: &[&str]) -> Self {
      Self {
        texts: Arc::new(Mutex::new(
          texts.iter().map(|text| text.to_string()).collect(),
        )),
        seen: Arc::new(Mutex::new(Vec::new())),
      }
    }
  }

  impl Transcriber for ScriptedTranscriber {
    fn transcribe(&mut self, samples: &[f32]) -> Result<Transcribed> {
      self.seen.lock().unwrap().push(samples.len());
      let next = self.texts.lock().unwrap().remove(0);
      if next == "__fail__" {
        bail!("synthetic transcription failure");
      }
      Ok(Transcribed {
        text: next,
        language: Some("en".to_string()),
        language_probability: Some(0.75),
        in_scope_probability: Some(0.9),
      })
    }
  }

  fn fake_worker(
    session_dir: &Path,
    shared: Arc<TranscriptShared>,
    texts: &[&str],
  ) -> TranscriptWorker {
    let scripted = ScriptedTranscriber::new(texts);
    TranscriptWorker::start_with(shared, session_dir, vec!["01-mic".to_string()], move || {
      Ok(Box::new(scripted) as Box<dyn Transcriber>)
    })
  }

  #[test]
  fn writer_creates_file_on_first_entry_and_appends_one_object_per_line() {
    let dir = temp_dir("writer");
    let path = transcript_path(&dir);
    assert!(!path.exists(), "no transcript file before the first entry");
    let mut writer = TranscriptWriter::new(&path);
    writer
      .append(&entry("01-mic", 0, "hello"))
      .expect("append 1");
    writer
      .append(&entry("02-out", 1_000, "hola"))
      .expect("append 2");
    writer.sync_to_disk().expect("sync");
    let text = fs::read_to_string(&path).expect("read back");
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 2, "one JSON object per line");
    assert!(lines[0].starts_with('{') && lines[0].ends_with('}'));
    assert_eq!(writer.written(), 2);
    assert_eq!(read_transcript(&path).expect("read").len(), 2);
  }

  #[test]
  fn in_scope_probability_is_recorded_and_omitted_when_language_id_did_not_run() {
    let dir = temp_dir("scope-prob");
    let path = transcript_path(&dir);
    let mut writer = TranscriptWriter::new(&path);
    let mut scoped = entry("01-mic", 0, "hola");
    scoped.in_scope_prob = Some(0.93);
    let mut unknown = entry("02-out", 1_000, "hello");
    unknown.in_scope_prob = None;
    writer.append(&scoped).expect("append scoped");
    writer.append(&unknown).expect("append unknown");
    writer.sync_to_disk().expect("sync");
    let text = fs::read_to_string(&path).expect("read back");
    assert!(
      text.contains("\"in_scope_prob\":0.93"),
      "in-scope mass must persist in the line: {text}"
    );
    assert_eq!(
      text.matches("in_scope_prob").count(),
      1,
      "an unknown scope must stay omitted instead of becoming a fake 0.0"
    );
    let entries = read_transcript(&path).expect("read");
    assert_eq!(entries[0].in_scope_prob, Some(0.93));
    assert_eq!(entries[1].in_scope_prob, None);
  }

  #[test]
  fn reader_tolerates_missing_file_and_truncated_tail() {
    let dir = temp_dir("reader");
    let path = transcript_path(&dir);
    assert!(read_transcript(&path).expect("missing file").is_empty());

    fs::write(
      &path,
      format!(
        "{}\n{{\"track_id\":\"01-mic\",\"file\":\"x\",\"speaker\":\"S1\",\"start_ms\":100\n",
        serde_json::to_string(&entry("01-mic", 0, "hello")).expect("serialize")
      ),
    )
    .expect("write partial transcript");
    let entries = read_transcript(&path).expect("truncated tail tolerated");
    assert_eq!(entries.len(), 1, "only the complete line is kept");
    assert_eq!(entries[0].text, "hello");

    // A corrupt line that is *not* the last line is a real error, not a crash tail.
    fs::write(
      &path,
      format!(
        "not json\n{}\n",
        serde_json::to_string(&entry("01-mic", 0, "hello")).expect("serialize")
      ),
    )
    .expect("write corrupt transcript");
    assert!(
      read_transcript(&path).is_err(),
      "corrupt mid-file line is an error"
    );
  }

  #[test]
  fn entries_sort_by_time_then_track() {
    let dir = temp_dir("sort");
    let path = transcript_path(&dir);
    let mut writer = TranscriptWriter::new(&path);
    for (track, start) in [("02-out", 500u64), ("01-mic", 900), ("02-out", 500)] {
      writer.append(&entry(track, start, "x")).expect("append");
    }
    let mut entries = read_transcript(&path).expect("read");
    entries[0].start_ms = 500;
    sort_entries(&mut entries);
    assert_eq!(
      entries
        .iter()
        .map(|entry| (entry.start_ms, entry.track_id.as_str()))
        .collect::<Vec<_>>(),
      vec![(500, "02-out"), (500, "02-out"), (900, "01-mic")]
    );
  }

  #[test]
  fn worker_writes_entries_for_queued_turns() {
    let dir = temp_dir("worker");
    let shared = Arc::new(TranscriptShared::new());
    let worker = fake_worker(&dir, shared.clone(), &["hello world"]);
    let turn = intervention_turn(&dir, "turn.wav", 48_000, 4_800);
    let queue = worker.queue().expect("queue");
    queue.publish(&turn);
    drop(queue);
    let summary = worker.shutdown();
    assert_eq!(summary.written, 1, "{summary:?}");
    assert_eq!(summary.dropped, 0);
    assert_eq!(summary.path, transcript_path(&dir));

    let entries = read_transcript(&transcript_path(&dir)).expect("read transcript");
    assert_eq!(entries.len(), 1);
    let entry = &entries[0];
    assert_eq!(entry.track_id, "01-mic");
    assert_eq!(entry.file, "01-mic/interventions/turn.wav");
    assert_eq!(entry.speaker, "S1");
    assert_eq!(entry.text, "hello world");
    assert_eq!(entry.lang.as_deref(), Some("en"));
    assert_eq!(
      entry.speaker_id, None,
      "new lines defer identity to the session speaker maps"
    );
    assert_eq!(entry.speaker_name, None);
    assert_eq!(entry.duration_ms, 100);
    let auto =
      crate::speaker_map::SessionAutoSpeakers::load_for_session(&dir).expect("auto evidence");
    let auto_entry = auto
      .entry(&entry.track_id, &entry.speaker)
      .expect("auto entry");
    let resolved =
      crate::speaker_map::resolve_identity(None, Some(auto_entry), &entry.speaker, None, None);
    assert_eq!(resolved.display_name, "Ada Q");
    assert_eq!(resolved.source, crate::speaker_map::IdentitySource::Auto);
    assert_eq!(shared.written(), 1);
    assert_eq!(shared.dropped(), 0);
    assert!(shared.available());
    assert_eq!(shared.snapshot().len(), 1);
  }

  #[test]
  fn worker_writes_auto_evidence_for_unmatched_candidates() {
    let dir = temp_dir("worker-auto-candidates");
    let shared = Arc::new(TranscriptShared::new());
    let worker = fake_worker(&dir, shared.clone(), &["hello candidates"]);
    let mut turn = intervention_turn(&dir, "turn.wav", 16_000, 1_600);
    turn.speaker = "S2".to_string();
    turn.matched_id = None;
    turn.matched_name = None;
    turn.matched_score = None;
    let candidates = vec![crate::speakers::SpeakerCandidate {
      profile_id: "spk_0009".to_string(),
      name: Some("Grace".to_string()),
      score: 0.58,
    }];
    turn.candidates = candidates.clone();
    let queue = worker.queue().expect("queue");
    queue.publish(&turn);
    drop(queue);
    let summary = worker.shutdown();
    assert_eq!(summary.written, 1, "{summary:?}");
    assert_eq!(summary.dropped, 0);

    let auto = crate::speaker_map::SessionAutoSpeakers::load_for_session(&dir).expect("auto");
    let entry = auto.entry("01-mic", "S2").expect("candidate-only entry");
    assert!(entry.speaker_id.is_none());
    assert!(entry.speaker_score.is_none());
    assert_eq!(entry.candidates, candidates);
    let entries = read_transcript(&transcript_path(&dir)).expect("transcript");
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].speaker, "S2");
    assert_eq!(entries[0].speaker_id, None);
    fs::remove_dir_all(dir).unwrap();
  }

  #[test]
  fn manual_override_freezes_and_resumes_auto_evidence() {
    let dir = temp_dir("worker-manual-freeze");
    let auto_path = crate::speaker_map::session_auto_speakers_path(&dir);
    let manual_path = crate::speaker_map::session_speakers_path(&dir);
    let old_candidates = vec![crate::speakers::SpeakerCandidate {
      profile_id: "spk_0001".to_string(),
      name: Some("Ada Q".to_string()),
      score: 0.70,
    }];
    crate::speaker_map::update_auto_evidence(
      &auto_path,
      "01-mic",
      "S1",
      crate::speaker_map::AutoEvidence {
        speaker_id: Some("spk_0001"),
        speaker_name: Some("Ada Q"),
        speaker_score: Some(0.70),
        candidates: &old_candidates,
      },
    )
    .expect("seed auto evidence");
    crate::speaker_map::set_manual_identity(&manual_path, "01-mic", "S1", None, Some("Efren"))
      .expect("manual override");

    let shared = Arc::new(TranscriptShared::new());
    let worker = fake_worker(&dir, shared.clone(), &["hello manual"]);
    let turn = intervention_turn(&dir, "turn.wav", 16_000, 1_600);
    let queue = worker.queue().expect("queue");
    queue.publish(&turn);
    drop(queue);
    let summary = worker.shutdown();
    assert_eq!(summary.written, 1, "{summary:?}");
    assert_eq!(summary.dropped, 0);
    let entry = crate::speaker_map::SessionAutoSpeakers::load(&auto_path)
      .expect("auto")
      .entry("01-mic", "S1")
      .cloned()
      .expect("frozen entry");
    assert_eq!(entry.speaker_score, Some(0.70));
    assert_eq!(entry.candidates, old_candidates);
    assert_eq!(
      crate::speaker_map::SessionSpeakers::load(&manual_path)
        .unwrap()
        .entry("01-mic", "S1")
        .unwrap()
        .speaker_name
        .as_deref(),
      Some("Efren")
    );

    // Clearing the manual override lets later turns resume automatic evidence updates.
    crate::speaker_map::clear_manual_identity(&manual_path, "01-mic", "S1").unwrap();
    let shared = Arc::new(TranscriptShared::new());
    let worker = fake_worker(&dir, shared.clone(), &["hello auto"]);
    let turn = intervention_turn(&dir, "turn2.wav", 16_000, 1_600);
    let queue = worker.queue().expect("queue");
    queue.publish(&turn);
    drop(queue);
    let summary = worker.shutdown();
    assert_eq!(summary.written, 1, "{summary:?}");
    let entry = crate::speaker_map::SessionAutoSpeakers::load(&auto_path)
      .expect("auto")
      .entry("01-mic", "S1")
      .cloned()
      .expect("updated entry");
    assert_eq!(entry.speaker_score, Some(0.91));
    assert_eq!(entry.candidates.len(), 1);
    assert_eq!(entry.candidates[0].profile_id, "spk_0001");
    assert!(entry.candidates[0].score > 0.9);
    fs::remove_dir_all(dir).unwrap();
  }

  #[test]
  fn new_transcript_lines_defer_identity_to_session_speakers() {
    let dir = temp_dir("speaker-maps-identity");
    let shared = Arc::new(TranscriptShared::new());
    let worker = fake_worker(&dir, shared.clone(), &["hello maps"]);
    let turn = intervention_turn(&dir, "turn.wav", 16_000, 1_600);
    let queue = worker.queue().expect("queue");
    queue.publish(&turn);
    drop(queue);
    let summary = worker.shutdown();
    assert_eq!(summary.written, 1, "{summary:?}");
    assert_eq!(summary.dropped, 0);

    let raw = fs::read_to_string(transcript_path(&dir)).expect("raw transcript");
    assert!(
      !raw.contains("speaker_id"),
      "new line must not embed id: {raw}"
    );
    assert!(
      !raw.contains("speaker_name") && !raw.contains("speaker_score"),
      "new line must not embed name/score: {raw}"
    );
    let entries = read_transcript(&transcript_path(&dir)).expect("read transcript");
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].speaker, "S1");
    assert_eq!(entries[0].speaker_id, None);

    let auto_path = crate::speaker_map::session_auto_speakers_path(&dir);
    let auto = crate::speaker_map::SessionAutoSpeakers::load(&auto_path).expect("auto evidence");
    let entry = auto.entry("01-mic", "S1").expect("auto mapping");
    assert_eq!(entry.speaker_id.as_deref(), Some("spk_0001"));
    assert_eq!(entry.speaker_name.as_deref(), Some("Ada Q"));
    assert_eq!(entry.speaker_score, Some(0.91));
    assert_eq!(entry.candidates.len(), 1);
    assert_eq!(
      crate::speaker_map::resolve_identity(None, Some(entry), "S1", None, None).display_name,
      "Ada Q"
    );
    assert!(
      !crate::speaker_map::session_speakers_path(&dir).exists(),
      "the worker must not write the manual override file"
    );

    // Legacy line: embedded fields still read and resolve when the speaker maps have no entry.
    let legacy = concat!(
      "{\"track_id\":\"01-mic\",",
      "\"file\":\"01-mic/interventions/000001_S1_000000000ms.wav\",",
      "\"speaker\":\"S2\",\"speaker_id\":\"spk_0002\",\"speaker_name\":\"Octavio\",",
      "\"speaker_score\":0.91,\"start_ms\":0,\"duration_ms\":1000,",
      "\"text\":\"legacy line\"}\n"
    );
    let legacy_entry = serde_json::from_str::<TranscriptEntry>(legacy.trim()).expect("legacy");
    assert_eq!(legacy_entry.speaker_name.as_deref(), Some("Octavio"));
    assert_eq!(
      crate::speaker_map::resolve_identity(
        None,
        None,
        &legacy_entry.speaker,
        legacy_entry.speaker_id.as_deref(),
        legacy_entry.speaker_name.as_deref()
      )
      .display_name,
      "Octavio"
    );

    // Manual override wins over legacy and automatic evidence.
    let manual_path = crate::speaker_map::session_speakers_path(&dir);
    crate::speaker_map::set_manual_identity(
      &manual_path,
      "01-mic",
      "S2",
      Some("spk_0001"),
      Some("Efren"),
    )
    .expect("manual override");
    let manual = crate::speaker_map::SessionSpeakers::load(&manual_path).expect("manual map");
    assert_eq!(
      crate::speaker_map::resolve_identity(
        manual.entry("01-mic", "S2"),
        Some(entry),
        "S2",
        Some("spk_0002"),
        Some("Octavio")
      )
      .display_name,
      "Efren"
    );
    fs::remove_dir_all(dir).unwrap();
  }

  #[test]
  fn writer_rolls_back_a_partial_line_and_disables_itself() {
    let dir = temp_dir("writer-partial");
    let path = transcript_path(&dir);
    let mut writer = TranscriptWriter::new(&path);
    writer
      .append(&entry("01-mic", 0, "first"))
      .expect("append 1");
    writer.fail_next_append();
    assert!(
      writer.append(&entry("01-mic", 1_000, "second")).is_err(),
      "injected partial write must fail"
    );
    let text = fs::read_to_string(&path).expect("read back");
    assert_eq!(
      text.lines().count(),
      1,
      "the partial line was truncated away"
    );
    assert_eq!(read_transcript(&path).expect("still readable").len(), 1);
    assert!(
      writer.append(&entry("01-mic", 2_000, "third")).is_err(),
      "the writer stays disabled after a failure"
    );
    assert_eq!(
      fs::read_to_string(&path)
        .expect("unchanged")
        .lines()
        .count(),
      1
    );
  }

  #[test]
  fn snapshot_returns_only_the_recent_tail() {
    let shared = Arc::new(TranscriptShared::new());
    for index in 0..(MAX_SNAPSHOT_ENTRIES + 5) {
      shared.record(entry("01-mic", index as u64 * 1_000, "line"));
    }
    let snapshot = shared.snapshot();
    assert_eq!(snapshot.len(), TRANSCRIPT_SNAPSHOT_TAIL);
    assert_eq!(
      snapshot.last().expect("last").start_ms,
      (MAX_SNAPSHOT_ENTRIES + 4) as u64 * 1_000,
      "the newest entries are the ones kept in the live view"
    );
  }

  #[test]
  fn byte_accounting_stays_exact_under_concurrent_publishers() {
    let shared = Arc::new(TranscriptShared::new());
    let (queue, _receiver) = TranscriptQueue::new(shared.clone(), 1024, 8 * 1024 * 1024);
    let turn = FinalizedTurn {
      file: "x.wav".to_string(),
      path: None,
      track_index: 0,
      speaker: "S1".to_string(),
      start_ms: 0,
      duration_ms: 1,
      data_bytes: 1024 * 1024,
      confidence: None,
      uncertain: false,
      matched_id: None,
      matched_name: None,
      matched_score: None,
      candidates: Vec::new(),
      turn_seq: 1,
      segment_seq: 1,
      gap_before_ms: 0,
      split_reason: SplitReason::SegmentClose,
    };
    let mut handles = Vec::new();
    for _ in 0..8 {
      let queue = queue.clone();
      let turn = turn.clone();
      handles.push(std::thread::spawn(move || {
        for _ in 0..8 {
          queue.publish(&turn);
        }
      }));
    }
    for handle in handles {
      handle.join().unwrap();
    }
    let published = 64u64;
    let bytes = 1024u64 * 1024;
    assert_eq!(
      queue.queued_bytes() + shared.dropped() * bytes,
      published * bytes,
      "every published turn is either queued or counted as dropped, never phantom-queued"
    );
    assert!(
      queue.queued_bytes() <= 8 * 1024 * 1024 + bytes,
      "the byte bound holds apart from the one empty-queue turn"
    );
  }

  #[test]
  fn shutdown_budget_drops_and_counts_the_turns_it_cannot_finish() {
    let dir = temp_dir("worker-budget");
    let shared = Arc::new(TranscriptShared::new());
    let worker = TranscriptWorker::start_with_budget(
      shared.clone(),
      &dir,
      vec!["01-mic".to_string()],
      Duration::from_millis(50),
      || Ok(Box::new(SleepyTranscriber) as Box<dyn Transcriber>),
    );
    let queue = worker.queue().expect("queue");
    for index in 0..6 {
      let mut turn = intervention_turn(&dir, &format!("t{index}.wav"), 16_000, 1_600);
      turn.start_ms = index * 1_000;
      queue.publish(&turn);
    }
    drop(queue);
    let summary = worker.shutdown();
    assert!(summary.written >= 1, "some turns must still be written");
    assert!(
      summary.dropped >= 1,
      "the budget must cut the drain short: {summary:?}"
    );
    assert_eq!(
      summary.written + summary.dropped,
      6,
      "every queued turn is accounted for: {summary:?}"
    );
    assert!(
      summary
        .problem
        .unwrap_or_default()
        .contains("shutdown budget exhausted")
    );
  }

  struct SleepyTranscriber;
  impl Transcriber for SleepyTranscriber {
    fn transcribe(&mut self, _samples: &[f32]) -> Result<Transcribed> {
      std::thread::sleep(Duration::from_millis(120));
      Ok(Transcribed {
        text: "line".to_string(),
        language: Some("en".to_string()),
        language_probability: None,
        in_scope_probability: None,
      })
    }
  }

  #[test]
  fn display_name_prefers_enrolled_name_then_profile_id() {
    let mut entry = entry("01-mic", 0, "hi");
    assert_eq!(entry.display_name(), "S1");
    entry.speaker_id = Some("spk_0007".to_string());
    assert_eq!(entry.display_name(), "spk_0007", "unnamed enrolled profile");
    entry.speaker_name = Some("Ada Q".to_string());
    assert_eq!(entry.display_name(), "Ada Q");
    entry.speaker_name = Some("   ".to_string());
    assert_eq!(entry.display_name(), "spk_0007", "blank names fall back");
  }

  #[test]
  fn worker_snapshot_is_sorted_across_tracks() {
    let dir = temp_dir("worker-sorted");
    let shared = Arc::new(TranscriptShared::new());
    let worker = TranscriptWorker::start_with(
      shared.clone(),
      &dir,
      vec!["01-mic".to_string(), "02-out".to_string()],
      || Ok(Box::new(EchoTranscriber) as Box<dyn Transcriber>),
    );
    let queue = worker.queue().expect("queue");
    let mut first = intervention_turn(&dir, "late.wav", 16_000, 1_600);
    first.start_ms = 9_000;
    first.track_index = 1;
    let mut second = intervention_turn(&dir, "early.wav", 16_000, 1_600);
    second.start_ms = 1_000;
    second.track_index = 0;
    queue.publish(&first);
    queue.publish(&second);
    drop(queue);
    let summary = worker.shutdown();
    assert_eq!(summary.written, 2);
    let snapshot = shared.snapshot();
    assert_eq!(
      snapshot
        .iter()
        .map(|entry| (entry.start_ms, entry.track_id.as_str()))
        .collect::<Vec<_>>(),
      vec![(1_000, "01-mic"), (9_000, "02-out")]
    );
  }

  struct EchoTranscriber;
  impl Transcriber for EchoTranscriber {
    fn transcribe(&mut self, samples: &[f32]) -> Result<Transcribed> {
      Ok(Transcribed {
        text: format!("samples {}", samples.len()),
        language: Some("en".to_string()),
        language_probability: None,
        in_scope_probability: None,
      })
    }
  }

  #[test]
  fn queue_enforces_the_byte_cap_and_counts_drops() {
    let shared = Arc::new(TranscriptShared::new());
    let (queue, _receiver) = TranscriptQueue::new(shared.clone(), 8, 8 * 1024 * 1024);
    let mut turn = FinalizedTurn {
      file: "x.wav".to_string(),
      path: None,
      track_index: 0,
      speaker: "S1".to_string(),
      start_ms: 0,
      duration_ms: 1,
      data_bytes: 4 * 1024 * 1024,
      confidence: None,
      uncertain: false,
      matched_id: None,
      matched_name: None,
      matched_score: None,
      candidates: Vec::new(),
      turn_seq: 1,
      segment_seq: 1,
      gap_before_ms: 0,
      split_reason: SplitReason::SegmentClose,
    };
    queue.publish(&turn); // empty queue: admitted even though it is half the target
    turn.start_ms = 1;
    queue.publish(&turn); // now 8 MiB queued, still within the target
    assert_eq!(queue.queued_bytes(), 8 * 1024 * 1024);
    turn.start_ms = 2;
    queue.publish(&turn); // over the cap: dropped
    assert_eq!(shared.dropped(), 1);
    assert!(
      shared
        .problem()
        .unwrap_or_default()
        .contains("byte cap reached")
    );
    assert_eq!(
      queue.queued_bytes(),
      8 * 1024 * 1024,
      "dropped turn is not queued"
    );
  }

  #[test]
  fn queue_counts_full_channel_drops() {
    let shared = Arc::new(TranscriptShared::new());
    let (queue, _receiver) = TranscriptQueue::new(shared.clone(), 1, TRANSCRIPT_QUEUE_TARGET_BYTES);
    let turn = FinalizedTurn {
      file: "x.wav".to_string(),
      path: None,
      track_index: 0,
      speaker: "S1".to_string(),
      start_ms: 0,
      duration_ms: 1,
      data_bytes: 1024,
      confidence: None,
      uncertain: false,
      matched_id: None,
      matched_name: None,
      matched_score: None,
      candidates: Vec::new(),
      turn_seq: 1,
      segment_seq: 1,
      gap_before_ms: 0,
      split_reason: SplitReason::SegmentClose,
    };
    queue.publish(&turn);
    queue.publish(&turn);
    assert_eq!(
      queue.queued_bytes(),
      1024,
      "the second turn never entered the queue"
    );
    assert_eq!(shared.dropped(), 1);
    assert!(shared.problem().unwrap_or_default().contains("queue full"));
  }

  #[test]
  fn publishing_after_close_is_refused_and_counted() {
    let shared = Arc::new(TranscriptShared::new());
    let (queue, _receiver) = TranscriptQueue::new(shared.clone(), 8, TRANSCRIPT_QUEUE_TARGET_BYTES);
    let turn = FinalizedTurn {
      file: "x.wav".to_string(),
      path: None,
      track_index: 0,
      speaker: "S1".to_string(),
      start_ms: 0,
      duration_ms: 1,
      data_bytes: 1024,
      confidence: None,
      uncertain: false,
      matched_id: None,
      matched_name: None,
      matched_score: None,
      candidates: Vec::new(),
      turn_seq: 1,
      segment_seq: 1,
      gap_before_ms: 0,
      split_reason: SplitReason::SegmentClose,
    };
    queue.publish(&turn);
    assert_eq!(queue.queued_bytes(), 1024);
    queue.close();
    queue.publish(&turn);
    assert_eq!(shared.dropped(), 1, "a closed queue refuses new turns");
    assert_eq!(
      queue.queued_bytes(),
      1024,
      "the refused turn did not reserve bytes"
    );
    assert!(
      shared
        .problem()
        .unwrap_or_default()
        .contains("shutting down"),
      "{:?}",
      shared.problem()
    );
  }

  #[test]
  fn worker_drops_empty_transcripts_without_a_problem() {
    let dir = temp_dir("worker-empty");
    let shared = Arc::new(TranscriptShared::new());
    let worker = fake_worker(&dir, shared.clone(), &["   "]);
    let queue = worker.queue().expect("queue");
    queue.publish(&intervention_turn(&dir, "quiet.wav", 16_000, 1_600));
    drop(queue);
    let summary = worker.shutdown();
    assert_eq!(summary.written, 0);
    assert_eq!(summary.dropped, 0, "nothing recognizable is not a failure");
    assert!(summary.problem.is_none());
    assert!(
      !transcript_path(&dir).exists(),
      "no transcript file is created for an empty transcript"
    );
  }

  #[test]
  fn worker_reports_read_failures_and_keeps_running() {
    let dir = temp_dir("worker-badpath");
    let shared = Arc::new(TranscriptShared::new());
    let worker = fake_worker(&dir, shared.clone(), &["still works"]);
    let queue = worker.queue().expect("queue");
    let mut missing = intervention_turn(&dir, "gone.wav", 16_000, 1_600);
    missing.path = Some(dir.join("does-not-exist.wav"));
    queue.publish(&missing);
    queue.publish(&intervention_turn(&dir, "present.wav", 16_000, 1_600));
    drop(queue);
    let summary = worker.shutdown();
    assert_eq!(
      summary.dropped, 1,
      "the unreadable turn is counted as dropped"
    );
    assert_eq!(summary.written, 1, "the worker kept going");
    assert!(
      summary
        .problem
        .unwrap_or_default()
        .contains("could not read")
    );
  }

  #[test]
  fn transcription_failure_is_reported_not_fatal() {
    let dir = temp_dir("worker-fail");
    let shared = Arc::new(TranscriptShared::new());
    let worker = fake_worker(&dir, shared.clone(), &["__fail__", "recovered"]);
    let queue = worker.queue().expect("queue");
    queue.publish(&intervention_turn(&dir, "a.wav", 16_000, 1_600));
    queue.publish(&intervention_turn(&dir, "b.wav", 16_000, 1_600));
    drop(queue);
    let summary = worker.shutdown();
    assert_eq!(summary.dropped, 1);
    assert_eq!(summary.written, 1);
    assert!(
      summary
        .problem
        .unwrap_or_default()
        .contains("transcription failed")
    );
  }

  #[test]
  fn factory_failure_disables_transcription_with_a_warning() {
    let dir = temp_dir("worker-nomodel");
    let shared = Arc::new(TranscriptShared::new());
    let worker = TranscriptWorker::start_with(shared.clone(), &dir, Vec::new(), || {
      Err(anyhow!("no parakeet-ultra-Q8_0.gguf model found"))
    });
    let queue = worker.queue().expect("queue");
    queue.publish(&intervention_turn(&dir, "a.wav", 16_000, 1_600));
    drop(queue);
    let summary = worker.shutdown();
    assert!(!shared.available(), "transcription is off for the session");
    assert_eq!(summary.written, 0);
    assert_eq!(
      summary.dropped, 1,
      "a turn the disabled worker could not recognize is still accounted for"
    );
    assert!(
      summary
        .problem
        .unwrap_or_default()
        .contains("transcription disabled")
    );
  }

  #[test]
  fn availability_probe_reports_a_missing_pinned_model() {
    let dir = temp_dir("availability");
    let no_cache: [PathBuf; 0] = [];
    let reason = availability_reason_in(&dir, &ModelOverrides::default(), &no_cache)
      .expect("no model in an empty models dir");
    assert!(reason.contains(PARAKEET_ULTRA.filename), "{reason}");

    let models = dir.join("models");
    fs::create_dir_all(&models).expect("models dir");
    fs::write(models.join(PARAKEET_ULTRA.filename), b"wrong size").expect("write stub");
    let reason = availability_reason_in(&models, &ModelOverrides::default(), &no_cache)
      .expect("stub has the wrong size");
    assert!(reason.contains("wrong size"), "{reason}");

    // A correctly sized override satisfies the probe (sparse file, no 740 MB write).
    let good = dir.join("explicit.gguf");
    let file = fs::File::create(&good).expect("create sparse stub");
    file.set_len(PARAKEET_ULTRA.size_bytes).expect("size stub");
    let overrides = ModelOverrides {
      asr: Some(good),
      langid: None,
    };
    assert_eq!(availability_reason_in(&dir, &overrides, &no_cache), None);
    // The real probe on this machine resolves the pinned model from the download cache.
    assert_eq!(availability_reason(&dir, &ModelOverrides::default()), None);
  }

  #[test]
  fn conversion_and_queue_are_bounded_by_the_asr_input_cap() {
    // A turn whose audio is longer than the ASR input cap must be refused by the
    // conversion, counted, and never allocated.
    let dir = temp_dir("cap");
    let shared = Arc::new(TranscriptShared::new());
    let worker = fake_worker(&dir, shared.clone(), &["unused"]);
    let spec = SampleSpec {
      format: SampleFormat::S16Le,
      channels: 1,
      rate: 1,
    };
    let path = dir.join("huge.wav");
    {
      let mut writer = WavChunkWriter::create(&path, spec).expect("create wav");
      writer
        .write_pcm(&vec![0u8; (10 * 60 * 1_000 + 1) * 2])
        .expect("write pcm");
      writer.finish().expect("finish");
    }
    let mut turn = intervention_turn(&dir, "small.wav", 16_000, 16);
    turn.path = Some(path);
    let queue = worker.queue().expect("queue");
    queue.publish(&turn);
    drop(queue);
    let summary = worker.shutdown();
    assert_eq!(summary.dropped, 1, "over-long turn is dropped");
    assert!(
      summary
        .problem
        .unwrap_or_default()
        .contains("ASR input cap")
    );
  }

  fn diar_frame(index: u64, is_speech: bool) -> GateFrame {
    GateFrame {
      index,
      data: vec![0u8; 640],
      is_speech,
    }
  }

  /// Scripted, mutually orthogonal voices so the splitter mints one cluster per island.
  struct ScriptedEmbedder {
    vectors: Mutex<Vec<Vec<f32>>>,
  }

  impl SpeakerEmbedder for ScriptedEmbedder {
    fn dim(&self) -> usize {
      4
    }
    fn embed(&self, _samples_16k: &[f32]) -> Result<Vec<f32>> {
      let mut vectors = self.vectors.lock().unwrap();
      if vectors.is_empty() {
        bail!("no more scripted embeddings");
      }
      Ok(vectors.remove(0))
    }
  }

  fn manifest_for(root: &Path) -> (Arc<ManifestStore>, String) {
    let device = Device {
      name: "mic".to_string(),
      description: "Mic".to_string(),
      kind: DeviceKind::Input,
      sample_spec: Some(SampleSpec {
        format: SampleFormat::S16Le,
        channels: 1,
        rate: 16_000,
      }),
      raw_sample_spec: "s16le 1ch 16000Hz".to_string(),
      is_virtual_sink: false,
    };
    let started = Local
      .with_ymd_and_hms(2027, 1, 1, 12, 0, 0)
      .single()
      .unwrap();
    let store = ManifestStore::create(
      root,
      std::slice::from_ref(&device),
      started,
      &VadConfig::default(),
    )
    .expect("create manifest");
    let track_id = store.snapshot().tracks[0].id.clone();
    (Arc::new(store), track_id)
  }

  /// Composition gate for the whole fan-out: one VAD segment with four voices becomes
  /// four intervention files, four published turns and four `transcript.jsonl` lines,
  /// with the diarizer's provenance intact on every line. No microphone and no model:
  /// the splitter is fed frames and the recogniser is scripted.
  #[test]
  fn fan_out_one_segment_four_speakers_writes_four_transcript_lines() {
    let root = temp_dir("fan-out-transcript");
    let (manifest, track_id) = manifest_for(&root);
    let shared = Arc::new(TranscriptShared::new());
    let worker = TranscriptWorker::start_with(
      shared.clone(),
      manifest.dir(),
      vec![track_id.clone()],
      || {
        Ok(Box::new(ScriptedTranscriber::new(&[
          "first", "second", "third", "fourth",
        ])) as Box<dyn Transcriber>)
      },
    );
    let queue = worker.queue().expect("queue of a live worker");
    let mut splitter = LiveSplitter::new(
      SampleSpec {
        format: SampleFormat::S16Le,
        channels: 1,
        rate: 16_000,
      },
      20,
      Arc::new(ScriptedEmbedder {
        vectors: Mutex::new(vec![
          vec![1.0, 0.0, 0.0, 0.0],
          vec![0.0, 1.0, 0.0, 0.0],
          vec![0.0, 0.0, 1.0, 0.0],
          vec![0.0, 0.0, 0.0, 1.0],
        ]),
      }),
      manifest.clone(),
      0,
      track_id.clone(),
      Arc::new(TrackShared::new()),
      DiarizationConfig {
        min_new_speaker_ms: 300,
        min_new_speaker_islands: 1,
        single_island_mint_ms: 0,
        ..DiarizationConfig::default()
      },
    )
    .with_turn_sink(Arc::new(queue) as Arc<dyn TurnSink>);
    let mut index = 0u64;
    for run in 0..4u64 {
      if run > 0 {
        for _ in 0..10 {
          splitter.push_frame(diar_frame(index, false)).unwrap();
          index += 1;
        }
      }
      for _ in 0..20 {
        splitter.push_frame(diar_frame(index, true)).unwrap();
        index += 1;
      }
    }
    splitter.end_segment().expect("close the segment");

    let summary = worker.shutdown();
    assert_eq!(summary.written, 4, "{summary:?}");
    assert_eq!(summary.dropped, 0);

    let entries = read_transcript(&transcript_path(manifest.dir())).expect("read transcript");
    assert_eq!(entries.len(), 4, "one line per turn: {entries:?}");
    assert_eq!(
      entries
        .iter()
        .map(|entry| entry.text.as_str())
        .collect::<Vec<_>>(),
      vec!["first", "second", "third", "fourth"]
    );
    assert!(
      entries.iter().all(|entry| entry.track_id == track_id),
      "{entries:?}"
    );
    assert_eq!(
      entries
        .iter()
        .map(|entry| entry.turn_seq)
        .collect::<Vec<_>>(),
      vec![Some(1), Some(2), Some(3), Some(4)],
      "every line written now carries its intervention sequence"
    );
    assert_eq!(
      entries
        .iter()
        .map(|entry| entry.segment_seq)
        .collect::<Vec<_>>(),
      vec![Some(1); 4],
      "all four lines belong to the same VAD segment"
    );
    assert_eq!(
      entries
        .iter()
        .map(|entry| entry.gap_before_ms)
        .collect::<Vec<_>>(),
      vec![Some(0), Some(120), Some(120), Some(120)]
    );
    assert_eq!(
      entries
        .iter()
        .map(|entry| entry.split_reason)
        .collect::<Vec<_>>(),
      vec![
        Some(SplitReason::SpeakerChange),
        Some(SplitReason::SpeakerChange),
        Some(SplitReason::SpeakerChange),
        Some(SplitReason::SegmentClose)
      ]
    );
    let interventions = &manifest.snapshot().tracks[0].interventions;
    assert_eq!(interventions.len(), 4);
    for (position, entry) in entries.iter().enumerate() {
      assert_eq!(entry.file, interventions[position].file);
      assert!(
        entry.file.contains(&format!("{:06}_", position + 1)),
        "line {position} names its own WAV: {}",
        entry.file
      );
    }
    let starts: Vec<u64> = entries.iter().map(|entry| entry.start_ms).collect();
    assert!(
      starts.windows(2).all(|pair| pair[0] < pair[1]),
      "distinct starts: {starts:?}"
    );
    fs::remove_dir_all(root).expect("clean temp dir");
  }

  /// The backlog the recording screen shows is the queue's own byte accounting read
  /// through the worker handle: publishing raises it and the worker catching up drains it.
  /// No second accounting exists anywhere.
  #[test]
  fn backlog_is_readable_through_the_worker_handle() {
    let dir = temp_dir("backlog");
    let shared = Arc::new(TranscriptShared::new());
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let worker = TranscriptWorker::start_with(
      shared.clone(),
      &dir,
      vec!["01-mic".to_string()],
      move || {
        // Keep the worker parked before its loop so queued turns stay visible.
        let _ = release_rx.recv();
        Ok(Box::new(ScriptedTranscriber::new(&["first", "second"])) as Box<dyn Transcriber>)
      },
    );
    let queue = worker.queue().expect("queue of a live worker");
    let turn = intervention_turn(&dir, "000001_S1_000000000ms.wav", 16_000, 40);
    queue.publish(&turn);
    queue.publish(&turn);
    assert_eq!(
      queue.queued_bytes(),
      turn.data_bytes * 2,
      "the gauge counts queued audio bytes"
    );
    assert_eq!(
      worker.queue().expect("second handle").queued_bytes(),
      queue.queued_bytes(),
      "every handle reads the same accounting"
    );
    release_tx.send(()).expect("release the worker");
    let summary = worker.shutdown();
    assert_eq!(summary.written, 2, "{summary:?}");
    assert_eq!(
      queue.queued_bytes(),
      0,
      "the gauge drains as the worker catches up"
    );
    fs::remove_dir_all(dir).expect("clean temp dir");
  }
}
