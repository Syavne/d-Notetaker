use crate::diarization::{
  DiarEvent, DiarizationConfig, LiveSplitter, SherpaSpeakerEmbedder, SpeakerEmbedder, TurnSink,
  default_model_path,
};
use crate::native_log::{self, NATIVE_LOG_FILE, NativeLogGuard, StderrCaptureGuard};
use crate::pulse::{Device, SampleSpec};
use crate::session::{ChunkManifest, ManifestStore};
use crate::speakers::{EnrolledProfile, STORE_JSON, SpeakerStore, store_dir_from_env};
use crate::transcribe::ModelOverrides;
use crate::transcript::{TranscriptShared, TranscriptSummary, TranscriptWorker, transcript_path};
use crate::vad::{
  GateDecision, GateFrame, SpeechDetector, VadConfig, VadGate, WebrtcVad, rms_level,
};
use crate::wav::{MAX_CHUNK_BYTES, MAX_CHUNK_DURATION_MS, WavChunkWriter};
use anyhow::{Context, Result, anyhow, bail};
use chrono::{DateTime, Local};
use std::any::Any;
use std::fs;
use std::io::Read;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError, sync_channel};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const PAREC_LATENCY_MSEC: u32 = 20;
const READ_BUFFER_BYTES: usize = 8192;
const MAX_FRAME_BYTES: usize = 4 * 1024 * 1024;
const DIARIZER_QUEUE_MAX_BYTES: usize = 8 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum TrackState {
  Starting = 0,
  Idle = 1,
  Active = 2,
  Stopped = 3,
  Error = 4,
}

impl TrackState {
  fn from_u8(value: u8) -> Self {
    match value {
      0 => Self::Starting,
      1 => Self::Idle,
      2 => Self::Active,
      3 => Self::Stopped,
      _ => Self::Error,
    }
  }

  pub fn label(self) -> &'static str {
    match self {
      Self::Starting => "starting",
      Self::Idle => "idle",
      Self::Active => "recording",
      Self::Stopped => "stopped",
      Self::Error => "error",
    }
  }
}

pub struct TrackShared {
  state: AtomicU8,
  active: AtomicBool,
  frames_seen: AtomicU64,
  chunks_opened: AtomicU64,
  chunks_finished: AtomicU64,
  interventions_opened: AtomicU64,
  interventions_finished: AtomicU64,
  bytes_saved: AtomicU64,
  problem: Mutex<Option<String>>,
}

impl Default for TrackShared {
  fn default() -> Self {
    Self::new()
  }
}

impl TrackShared {
  pub fn new() -> Self {
    Self {
      state: AtomicU8::new(TrackState::Starting as u8),
      active: AtomicBool::new(false),
      frames_seen: AtomicU64::new(0),
      chunks_opened: AtomicU64::new(0),
      chunks_finished: AtomicU64::new(0),
      interventions_opened: AtomicU64::new(0),
      interventions_finished: AtomicU64::new(0),
      bytes_saved: AtomicU64::new(0),
      problem: Mutex::new(None),
    }
  }

  pub fn state(&self) -> TrackState {
    TrackState::from_u8(self.state.load(Ordering::SeqCst))
  }

  fn set_state(&self, state: TrackState) {
    self.state.store(state as u8, Ordering::SeqCst);
  }

  pub fn is_active(&self) -> bool {
    self.active.load(Ordering::SeqCst)
  }

  fn set_active(&self, active: bool) {
    self.active.store(active, Ordering::SeqCst);
    self.set_state(if active {
      TrackState::Active
    } else {
      TrackState::Idle
    });
  }

  pub fn frames_seen(&self) -> u64 {
    self.frames_seen.load(Ordering::Relaxed)
  }

  pub fn chunks_opened(&self) -> u64 {
    self.chunks_opened.load(Ordering::Relaxed)
  }

  pub fn chunks_finished(&self) -> u64 {
    self.chunks_finished.load(Ordering::Relaxed)
  }

  pub fn bytes_saved(&self) -> u64 {
    self.bytes_saved.load(Ordering::Relaxed)
  }

  pub fn interventions_opened(&self) -> u64 {
    self.interventions_opened.load(Ordering::Relaxed)
  }

  pub fn interventions_finished(&self) -> u64 {
    self.interventions_finished.load(Ordering::Relaxed)
  }

  pub(crate) fn intervention_opened(&self) {
    self.interventions_opened.fetch_add(1, Ordering::Relaxed);
  }

  pub(crate) fn intervention_finished(&self) {
    self.interventions_finished.fetch_add(1, Ordering::Relaxed);
  }

  pub fn problem(&self) -> Option<String> {
    self
      .problem
      .lock()
      .unwrap_or_else(|poisoned| poisoned.into_inner())
      .clone()
  }

  pub(crate) fn set_problem(&self, message: impl Into<String>) {
    let mut problem = self
      .problem
      .lock()
      .unwrap_or_else(|poisoned| poisoned.into_inner());
    if problem.is_none() {
      *problem = Some(message.into());
    }
  }

  fn fail(&self, message: impl Into<String>) {
    self.set_problem(message);
    self.active.store(false, Ordering::SeqCst);
    self.set_state(TrackState::Error);
  }
}

#[derive(Clone)]
pub struct TrackInfo {
  pub id: String,
  pub device: Device,
  pub shared: Arc<TrackShared>,
}

struct Worker {
  child: Option<Child>,
  handle: Option<JoinHandle<()>>,
}

#[derive(Debug, Clone)]
pub struct RecorderOptions {
  pub live_split: bool,
  /// ASR of finalized speaker turns into `transcript.jsonl`; requires live splitting.
  pub transcription: bool,
  pub speaker_model_path: Option<PathBuf>,
  /// Directory holding the pinned ASR GGUFs (default `models`).
  pub asr_model_dir: Option<PathBuf>,
  /// Read-only STT-TTS speaker store directory (default `./speakers`, env override).
  pub speaker_store_dir: Option<PathBuf>,
}

impl Default for RecorderOptions {
  fn default() -> Self {
    Self {
      live_split: true,
      transcription: true,
      speaker_model_path: None,
      asr_model_dir: None,
      speaker_store_dir: None,
    }
  }
}

pub struct Recorder {
  manifest: Arc<ManifestStore>,
  tracks: Vec<TrackInfo>,
  workers: Vec<Worker>,
  diarizers: Vec<JoinHandle<()>>,
  started: Instant,
  started_at: DateTime<Local>,
  stop_flag: Arc<AtomicBool>,
  stopped: bool,
  live_split_enabled: bool,
  warning: Option<String>,
  notes: Vec<String>,
  native_log: Option<NativeLogGuard>,
  stderr_capture: Option<StderrCaptureGuard>,
  transcript: Option<TranscriptWorker>,
  transcript_shared: Option<Arc<TranscriptShared>>,
  transcript_summary: Option<TranscriptSummary>,
  enrolled_profiles: Vec<EnrolledProfile>,
}

impl Recorder {
  pub fn start(notes_root: &Path, devices: &[Device]) -> Result<Self> {
    Self::start_with_config(notes_root, devices, VadConfig::default(), Local::now())
  }

  pub fn start_with_config(
    notes_root: &Path,
    devices: &[Device],
    vad_config: VadConfig,
    started_at: DateTime<Local>,
  ) -> Result<Self> {
    Self::start_with_options(
      notes_root,
      devices,
      vad_config,
      started_at,
      RecorderOptions::default(),
    )
  }

  pub fn start_with_live_split(
    notes_root: &Path,
    devices: &[Device],
    live_split: bool,
  ) -> Result<Self> {
    Self::start_with_options(
      notes_root,
      devices,
      VadConfig::default(),
      Local::now(),
      RecorderOptions {
        live_split,
        ..RecorderOptions::default()
      },
    )
  }

  pub fn start_with_options(
    notes_root: &Path,
    devices: &[Device],
    vad_config: VadConfig,
    started_at: DateTime<Local>,
    options: RecorderOptions,
  ) -> Result<Self> {
    vad_config.validate()?;
    if devices.is_empty() {
      bail!("no audio sources selected");
    }
    let specs: Vec<SampleSpec> = devices
      .iter()
      .map(Device::sample_spec)
      .collect::<Result<Vec<_>>>()?;
    let manifest = Arc::new(ManifestStore::create(
      notes_root,
      devices,
      started_at,
      &vad_config,
    )?);
    let track_ids: Vec<String> = manifest
      .snapshot()
      .tracks
      .iter()
      .map(|track| track.id.clone())
      .collect();
    if track_ids.len() != devices.len() {
      bail!("manifest track count does not match selected sources");
    }

    let mut notes: Vec<String> = Vec::new();
    // Native ASR/ggml diagnostics go to this session's file, never to the terminal.
    // Attach before any model load (including the live-split speaker embedder) so the
    // first `install()` is still a startup-time operation on library and test paths.
    let native_log = match native_log::attach(&manifest.dir().join(NATIVE_LOG_FILE)) {
      Ok(guard) => Some(guard),
      Err(error) => {
        notes.push(format!("native log off: {error:#}"));
        None
      }
    };
    // Keep direct fd 2 writes (transcribe-debug, geometry errors, ggml backtraces) in
    // this session's log too, with a deterministic drain before the log is detached.
    let stderr_capture = match native_log::capture_stderr() {
      Ok(guard) => Some(guard),
      Err(error) => {
        notes.push(format!("native stderr capture off: {error:#}"));
        None
      }
    };
    let (embedder, warning) = init_live_embedder(&options);
    let live_split_enabled = embedder.is_some();
    if let Some(text) = warning.as_ref() {
      notes.push(text.clone());
    }
    let speaker_store = match embedder.as_ref() {
      Some(embedder) => load_speaker_store(&options, embedder.dim(), &mut notes),
      None => None,
    };
    let enrolled_profiles = speaker_store
      .as_ref()
      .map(|store| store.enrolled_profiles())
      .unwrap_or_default();
    let model_dir = options
      .asr_model_dir
      .clone()
      .unwrap_or_else(|| PathBuf::from("models"));
    let overrides = ModelOverrides::from_env();

    let stop_flag = Arc::new(AtomicBool::new(false));
    let mut spawned_children = Vec::with_capacity(devices.len());
    for (device, spec) in devices.iter().zip(specs.iter()) {
      match spawn_parec(device, spec) {
        Ok(child) => spawned_children.push(child),
        Err(error) => {
          for mut child in spawned_children {
            let _ = child.kill();
            let _ = child.wait();
          }
          let _ = fs::remove_dir_all(manifest.dir());
          return Err(error);
        }
      }
    }

    let mut transcript =
      match transcript_decision(&options, live_split_enabled, &model_dir, &overrides) {
        Some(reason) => {
          notes.push(format!("transcript off: {reason}"));
          None
        }
        None => {
          let factory_dir = model_dir.clone();
          let factory_overrides = overrides.clone();
          let worker = TranscriptWorker::start(manifest.dir(), track_ids.clone(), move || {
            crate::transcript::real_transcriber(&factory_dir, &factory_overrides)
          });
          Some(worker)
        }
      };
    let transcript_shared = transcript.as_ref().map(TranscriptWorker::shared);

    let mut workers: Vec<Worker> = Vec::with_capacity(devices.len());
    let mut tracks: Vec<TrackInfo> = Vec::with_capacity(devices.len());
    let mut diarizers: Vec<JoinHandle<()>> = Vec::with_capacity(devices.len());
    for (track_index, (((device, spec), track_id), mut child)) in devices
      .iter()
      .zip(specs)
      .zip(track_ids)
      .zip(spawned_children)
      .enumerate()
    {
      let Some(stdout) = child.stdout.take() else {
        let had_started_workers = workers.iter().any(|worker| worker.handle.is_some());
        stop_flag.store(true, Ordering::SeqCst);
        let _ = child.kill();
        let _ = child.wait();
        cleanup_workers(&mut workers, &stop_flag);
        cleanup_diarizers(&mut diarizers);
        if let Some(worker) = transcript.take() {
          worker.shutdown();
        }
        if !had_started_workers {
          let _ = fs::remove_dir_all(manifest.dir());
        }
        bail!("parec stdout pipe was not available for {}", device.name);
      };
      let shared = Arc::new(TrackShared::new());
      let info = TrackInfo {
        id: track_id.clone(),
        device: device.clone(),
        shared: shared.clone(),
      };
      workers.push(Worker {
        child: Some(child),
        handle: None,
      });

      let diarizer_sender = if let Some(embedder) = embedder.as_ref() {
        let turn_sink = transcript
          .as_ref()
          .and_then(TranscriptWorker::queue)
          .map(|queue| Arc::new(queue) as Arc<dyn TurnSink>);
        match spawn_diarizer(
          spec,
          vad_config.frame_ms,
          embedder.clone(),
          manifest.clone(),
          track_index,
          track_id.clone(),
          shared.clone(),
          turn_sink,
          speaker_store.clone(),
        ) {
          Ok((sender, handle)) => {
            diarizers.push(handle);
            Some(sender)
          }
          Err(error) => {
            let had_started_workers = workers.iter().any(|worker| worker.handle.is_some());
            stop_flag.store(true, Ordering::SeqCst);
            cleanup_workers(&mut workers, &stop_flag);
            cleanup_diarizers(&mut diarizers);
            if let Some(worker) = transcript.take() {
              worker.shutdown();
            }
            if !had_started_workers {
              let _ = fs::remove_dir_all(manifest.dir());
            }
            return Err(error);
          }
        }
      } else {
        None
      };

      let manifest_for_worker = manifest.clone();
      let stop_for_worker = stop_flag.clone();
      let shared_for_worker = shared.clone();
      let spec_for_worker = spec;
      let vad_for_worker = vad_config.clone();
      let id_for_worker = track_id.clone();
      let spawn_result = thread::Builder::new()
        .name(format!("track-{track_index}"))
        .spawn(move || {
          supervise_worker(
            || {
              run_track_worker(
                stdout,
                &spec_for_worker,
                track_index,
                &id_for_worker,
                &manifest_for_worker,
                &shared_for_worker,
                &vad_for_worker,
                &stop_for_worker,
                diarizer_sender,
              )
            },
            &shared_for_worker,
            &manifest_for_worker,
          );
        });
      match spawn_result {
        Ok(handle) => {
          workers.last_mut().unwrap().handle = Some(handle);
          tracks.push(info);
        }
        Err(error) => {
          let had_started_workers = workers.iter().any(|worker| worker.handle.is_some());
          stop_flag.store(true, Ordering::SeqCst);
          cleanup_workers(&mut workers, &stop_flag);
          cleanup_diarizers(&mut diarizers);
          if let Some(worker) = transcript.take() {
            worker.shutdown();
          }
          if !had_started_workers {
            let _ = fs::remove_dir_all(manifest.dir());
          }
          return Err(error).context("spawn track worker thread");
        }
      }
    }

    Ok(Self {
      manifest,
      tracks,
      workers,
      diarizers,
      started: Instant::now(),
      started_at,
      stop_flag,
      stopped: false,
      live_split_enabled,
      warning,
      notes,
      native_log,
      stderr_capture,
      transcript,
      transcript_shared,
      transcript_summary: None,
      enrolled_profiles,
    })
  }

  pub fn session_dir(&self) -> &Path {
    self.manifest.dir()
  }

  pub fn manifest(&self) -> &ManifestStore {
    &self.manifest
  }

  pub fn elapsed(&self) -> Duration {
    self.started.elapsed()
  }

  pub fn started_at(&self) -> &DateTime<Local> {
    &self.started_at
  }

  pub fn tracks(&self) -> &[TrackInfo] {
    &self.tracks
  }

  pub fn live_split_enabled(&self) -> bool {
    self.live_split_enabled
  }

  pub fn warning(&self) -> Option<&str> {
    self.warning.as_deref()
  }

  /// Start-time status lines: live splitting, speaker store hash, transcript status. The
  /// TUI renders them in the review screen's status line, so a disabled feature always
  /// carries its reason to the operator instead of dying in a field.
  pub fn notes(&self) -> &[String] {
    &self.notes
  }

  /// Lightweight descriptors of the confirmed enrolled profiles loaded for this
  /// session, used by the TUI speaker editor (empty when names are off or the store
  /// failed to load).
  pub fn enrolled_profiles(&self) -> &[EnrolledProfile] {
    &self.enrolled_profiles
  }

  /// True only while the transcript worker is actually able to produce lines: a worker
  /// whose model failed to load marks itself unavailable for the rest of the session.
  pub fn transcription_enabled(&self) -> bool {
    self
      .transcript_shared
      .as_ref()
      .is_some_and(|shared| shared.available())
  }

  pub fn transcript_shared(&self) -> Option<Arc<TranscriptShared>> {
    self.transcript_shared.clone()
  }

  /// Audio bytes sitting in the recogniser queue right now (0 when transcription is off).
  /// The recording screen shows this so the operator can see the backlog that the fixed
  /// stop budget (`TRANSCRIPT_SHUTDOWN_BUDGET`) has to drain before it starts dropping
  /// the newest turns. The drop counter, not this gauge, is the loss indicator.
  pub fn transcript_backlog_bytes(&self) -> u64 {
    self
      .transcript
      .as_ref()
      .and_then(|worker| worker.queue())
      .map_or(0, |queue| queue.queued_bytes())
  }

  pub fn transcript_path(&self) -> PathBuf {
    transcript_path(self.manifest.dir())
  }

  /// Set once `stop` has shut the transcript worker down.
  pub fn transcript_summary(&self) -> Option<&TranscriptSummary> {
    self.transcript_summary.as_ref()
  }

  pub fn stop(&mut self) -> Result<()> {
    if self.stopped {
      return Ok(());
    }
    self.stopped = true;
    self.stop_flag.store(true, Ordering::SeqCst);
    for worker in &mut self.workers {
      if let Some(child) = worker.child.as_mut() {
        match child.try_wait() {
          Ok(Some(_)) => {}
          _ => {
            let _ = child.kill();
          }
        }
      }
    }

    let mut first_error: Option<anyhow::Error> = None;
    for worker in &mut self.workers {
      if let Some(handle) = worker.handle.take()
        && handle.join().is_err()
      {
        first_error.get_or_insert_with(|| anyhow!("track worker thread panicked"));
      }
      if let Some(mut child) = worker.child.take()
        && let Err(error) = child.wait()
      {
        first_error.get_or_insert_with(|| anyhow!("wait for parec failed: {error}"));
      }
    }
    for handle in self.diarizers.drain(..) {
      if handle.join().is_err() {
        first_error.get_or_insert_with(|| anyhow!("diarizer thread panicked"));
      }
    }
    // Transcript last: the diarizers have dropped their turn-queue senders, so the
    // worker drains what it was given and syncs transcript.jsonl. Transcript problems
    // are warnings, they never fail a stop.
    if let Some(worker) = self.transcript.take() {
      self.transcript_summary = Some(worker.shutdown());
    }
    // Restore fd 2 and join its reader while the log is still attached, so the last
    // raw stderr lines (including shutdown errors) are flushed into this session.
    self.stderr_capture = None;
    // Detach the native log last: the ASR drain above still emits diagnostics.
    self.native_log = None;
    if let Err(error) = self.manifest.flush() {
      first_error.get_or_insert(error);
    }
    match first_error {
      Some(error) => Err(error),
      None => Ok(()),
    }
  }
}

impl Drop for Recorder {
  fn drop(&mut self) {
    let _ = self.stop();
  }
}

pub(crate) fn panic_message(payload: Box<dyn Any + Send>) -> String {
  if let Some(message) = payload.downcast_ref::<&str>() {
    (*message).to_string()
  } else if let Some(message) = payload.downcast_ref::<String>() {
    message.clone()
  } else {
    "unknown panic payload".to_string()
  }
}

fn supervise_worker<F>(run: F, shared: &TrackShared, manifest: &ManifestStore)
where
  F: FnOnce() -> Result<()>,
{
  match catch_unwind(AssertUnwindSafe(run)) {
    Ok(Ok(())) => {
      if shared.state() != TrackState::Error {
        shared.set_active(false);
        shared.set_state(TrackState::Stopped);
      }
    }
    Ok(Err(error)) => shared.fail(format!("{error:#}")),
    Err(payload) => {
      shared.fail(format!("track worker panicked: {}", panic_message(payload)));
      let _ = manifest.flush();
    }
  }
}

fn cleanup_workers(workers: &mut [Worker], stop_flag: &Arc<AtomicBool>) {
  stop_flag.store(true, Ordering::SeqCst);
  for worker in workers.iter_mut() {
    if let Some(child) = worker.child.as_mut() {
      match child.try_wait() {
        Ok(Some(_)) => {}
        _ => {
          let _ = child.kill();
        }
      }
    }
  }
  for worker in workers.iter_mut() {
    if let Some(handle) = worker.handle.take() {
      let _ = handle.join();
    }
    if let Some(mut child) = worker.child.take() {
      let _ = child.wait();
    }
  }
}

fn init_live_embedder(
  options: &RecorderOptions,
) -> (Option<Arc<dyn SpeakerEmbedder>>, Option<String>) {
  if !options.live_split {
    return (None, None);
  }
  let model_path = options
    .speaker_model_path
    .clone()
    .unwrap_or_else(default_model_path);
  match SherpaSpeakerEmbedder::load(&model_path, 2) {
    Ok(embedder) => (Some(Arc::new(embedder)), None),
    Err(error) => (
      None,
      Some(format!(
        "live speaker splitting disabled: {error:#} (model: {})",
        model_path.display()
      )),
    ),
  }
}

/// Loads the read-only STT-TTS speaker store used to name matched turns. A missing or
/// broken store only disables names: local `S1..Sn` labels and raw audio are unaffected.
fn load_speaker_store(
  options: &RecorderOptions,
  dim: usize,
  notes: &mut Vec<String>,
) -> Option<Arc<SpeakerStore>> {
  let dir = options
    .speaker_store_dir
    .clone()
    .unwrap_or_else(store_dir_from_env);
  if !dir.join(STORE_JSON).is_file() {
    notes.push(format!(
      "speaker names off: no {} in {}",
      STORE_JSON,
      dir.display()
    ));
    return None;
  }
  match SpeakerStore::load(&dir, dim) {
    Ok(store) => {
      notes.push(format!(
        "speaker names from {} ({} profiles, speakers.json sha256 {}, prototypes.npz sha256 {})",
        dir.display(),
        store.profiles.len(),
        store.speakers_json_sha256,
        store.prototypes_npz_sha256
      ));
      Some(Arc::new(store))
    }
    Err(error) => {
      notes.push(format!("speaker names off: {error:#}"));
      None
    }
  }
}

/// Decides whether this session gets a transcript worker; `Some(reason)` explains why
/// not. Raw capture is never affected by this decision.
fn transcript_decision(
  options: &RecorderOptions,
  live_split_enabled: bool,
  model_dir: &Path,
  overrides: &ModelOverrides,
) -> Option<String> {
  if !options.transcription {
    return Some("transcription is disabled in the recorder options".to_string());
  }
  if !live_split_enabled {
    return Some(
      "live speaker splitting is off, so there are no speaker turns to transcribe".to_string(),
    );
  }
  crate::transcript::availability_reason(model_dir, overrides)
}

fn diarizer_queue_capacity(spec: &SampleSpec, frame_ms: u32) -> usize {
  let frame_bytes = spec
    .frames_for_ms(frame_ms)
    .max(1)
    .saturating_mul(spec.block_align() as u64)
    .max(1);
  let target = (DIARIZER_QUEUE_MAX_BYTES as u64 / frame_bytes) as usize;
  target.clamp(16, 1024)
}

#[allow(clippy::too_many_arguments)]
fn spawn_diarizer(
  spec: SampleSpec,
  frame_ms: u32,
  embedder: Arc<dyn SpeakerEmbedder>,
  manifest: Arc<ManifestStore>,
  track_index: usize,
  track_id: String,
  shared: Arc<TrackShared>,
  turn_sink: Option<Arc<dyn TurnSink>>,
  speaker_store: Option<Arc<SpeakerStore>>,
) -> Result<(SyncSender<DiarEvent>, JoinHandle<()>)> {
  let capacity = diarizer_queue_capacity(&spec, frame_ms);
  let (sender, receiver) = sync_channel::<DiarEvent>(capacity);
  let shared_for_panic = shared.clone();
  let handle = thread::Builder::new()
    .name(format!("track-diarizer-{track_index}"))
    .spawn(move || {
      let shared_for_run = shared;
      let outcome = catch_unwind(AssertUnwindSafe(move || -> Result<()> {
        let mut splitter = LiveSplitter::new(
          spec,
          frame_ms,
          embedder,
          manifest,
          track_index,
          track_id,
          shared_for_run.clone(),
          DiarizationConfig::default(),
        );
        if let Some(sink) = turn_sink {
          splitter = splitter.with_turn_sink(sink);
        }
        if let Some(store) = speaker_store {
          splitter = splitter.with_speaker_store(store);
        }
        run_diarizer(receiver, &mut splitter, &shared_for_run)
      }));
      match outcome {
        Ok(Ok(())) => {}
        Ok(Err(error)) => {
          shared_for_panic.set_problem(format!("live splitting stopped: {error:#}"));
        }
        Err(payload) => {
          shared_for_panic.set_problem(format!(
            "diarizer thread panicked: {}",
            panic_message(payload)
          ));
        }
      }
    })
    .context("spawn diarizer thread")?;
  Ok((sender, handle))
}

fn cleanup_diarizers(diarizers: &mut Vec<JoinHandle<()>>) {
  for handle in diarizers.drain(..) {
    let _ = handle.join();
  }
}

fn run_diarizer(
  receiver: Receiver<DiarEvent>,
  splitter: &mut LiveSplitter,
  shared: &TrackShared,
) -> Result<()> {
  while let Ok(event) = receiver.recv() {
    let result = match event {
      DiarEvent::Frame(frame) => splitter.push_frame(frame),
      DiarEvent::SegmentClosed => splitter.end_segment(),
      DiarEvent::SessionEnd => splitter.end_session(),
    };
    if let Err(error) = result {
      shared.set_problem(format!("live splitting error: {error:#}"));
    }
  }
  // Channel closed without an explicit `SessionEnd` (queue full / disconnected sender):
  // `end_session` is idempotent, so the turn that the `SessionEnd` event already closed
  // is published once with `session_end`.
  splitter.end_session()
}

fn build_parec_command(device: &Device, spec: &SampleSpec) -> Command {
  let mut command = Command::new("parec");
  command
    .arg("--raw")
    .arg(format!("--device={}", device.name))
    .arg(format!("--format={}", spec.format.as_str()))
    .arg(format!("--rate={}", spec.rate))
    .arg(format!("--channels={}", spec.channels))
    .arg(format!("--latency-msec={PAREC_LATENCY_MSEC}"))
    .arg("--client-name=d-notetaker")
    .stdin(Stdio::null())
    .stdout(Stdio::piped())
    .stderr(Stdio::null());
  command
}

fn spawn_parec(device: &Device, spec: &SampleSpec) -> Result<Child> {
  build_parec_command(device, spec)
    .spawn()
    .with_context(|| format!("spawn parec for {} ({})", device.description, device.name))
}

struct ActiveChunk {
  writer: WavChunkWriter,
  manifest_index: Option<usize>,
}

fn frames_to_ms(frame_count: u64, frame_samples: u64, rate: u32) -> u64 {
  frame_count
    .saturating_mul(frame_samples)
    .saturating_mul(1000)
    / rate as u64
}

fn bytes_to_ms(data_bytes: u64, spec: &SampleSpec) -> u64 {
  let frames = data_bytes / spec.block_align() as u64;
  frames.saturating_mul(1000) / spec.rate as u64
}

#[derive(Debug, Clone, Copy)]
struct ChunkLimits {
  max_duration_ms: u64,
  max_bytes: u64,
  progress_interval: Duration,
}

impl Default for ChunkLimits {
  fn default() -> Self {
    Self {
      max_duration_ms: MAX_CHUNK_DURATION_MS,
      max_bytes: MAX_CHUNK_BYTES,
      progress_interval: Duration::from_secs(2),
    }
  }
}

struct TrackWorkerState<'a> {
  track_index: usize,
  track_id: &'a str,
  track_dir: PathBuf,
  spec: SampleSpec,
  frame_samples: u64,
  manifest: &'a ManifestStore,
  shared: &'a TrackShared,
  gate: VadGate,
  detector: Box<dyn SpeechDetector>,
  next_chunk_number: u64,
  active_chunk: Option<ActiveChunk>,
  limits: ChunkLimits,
  last_progress_update: Instant,
  diarizer: Option<SyncSender<DiarEvent>>,
}

impl<'a> TrackWorkerState<'a> {
  #[allow(clippy::too_many_arguments)]
  fn new_with_limits(
    track_index: usize,
    track_id: &'a str,
    track_dir: PathBuf,
    spec: SampleSpec,
    manifest: &'a ManifestStore,
    shared: &'a TrackShared,
    vad_config: &VadConfig,
    limits: ChunkLimits,
    detector: Box<dyn SpeechDetector>,
    diarizer: Option<SyncSender<DiarEvent>>,
  ) -> Result<Self> {
    let frame_samples = ((spec.rate as u64 * vad_config.frame_ms as u64) + 500) / 1000;
    Ok(Self {
      track_index,
      track_id,
      track_dir,
      spec,
      frame_samples: frame_samples.max(1),
      manifest,
      shared,
      gate: VadGate::new(vad_config.clone())?,
      detector,
      next_chunk_number: 1,
      active_chunk: None,
      limits,
      last_progress_update: Instant::now(),
      diarizer,
    })
  }

  fn open_chunk(&mut self, start_frame_index: u64) -> Result<ActiveChunk> {
    let start_ms = frames_to_ms(start_frame_index, self.frame_samples, self.spec.rate);
    let filename = format!("{:06}_{:09}ms.wav", self.next_chunk_number, start_ms);
    let relative_file = format!("{}/{}", self.track_id, filename);
    let path = self.track_dir.join(&filename);
    let writer = WavChunkWriter::create(&path, self.spec)?;
    let chunk = ChunkManifest {
      file: relative_file,
      start_ms,
      duration_ms: None,
      data_bytes: 0,
      finalized: false,
    };
    let manifest_index = match self.manifest.add_chunk(self.track_index, chunk) {
      Ok(index) => Some(index),
      Err(error) => {
        self
          .shared
          .set_problem(format!("manifest update failed: {error:#}"));
        None
      }
    };
    self.next_chunk_number += 1;
    self.last_progress_update = Instant::now();
    self.shared.chunks_opened.fetch_add(1, Ordering::Relaxed);
    Ok(ActiveChunk {
      writer,
      manifest_index,
    })
  }

  fn finish_chunk(&mut self, chunk: ActiveChunk) -> Result<()> {
    let data_bytes = chunk.writer.finish()?;
    let duration_ms = bytes_to_ms(data_bytes, &self.spec);
    if let Some(manifest_index) = chunk.manifest_index
      && let Err(error) =
        self
          .manifest
          .finish_chunk(self.track_index, manifest_index, duration_ms, data_bytes)
    {
      self
        .shared
        .set_problem(format!("manifest update failed: {error:#}"));
    }
    self.shared.chunks_finished.fetch_add(1, Ordering::Relaxed);
    Ok(())
  }

  fn apply_gate_decision(&mut self, decision: GateDecision, close_event: DiarEvent) -> Result<()> {
    match decision {
      GateDecision::Idle => {
        self.shared.set_active(false);
      }
      GateDecision::Pending => {}
      GateDecision::Start { frames } => {
        if self.active_chunk.is_some() {
          bail!("VAD start decision while a chunk is already open");
        }
        self.shared.set_active(true);
        let Some(first) = frames.first() else {
          bail!("VAD start decision without frames");
        };
        let chunk = self.open_chunk(first.index)?;
        self.active_chunk = Some(chunk);
        self.write_gate_frames(frames)?;
      }
      GateDecision::Write { frames } => {
        self.write_gate_frames(frames)?;
      }
      GateDecision::Close { frames } => {
        self.write_gate_frames(frames)?;
        self.send_diarizer_event(close_event);
        if let Some(chunk) = self.active_chunk.take() {
          self.finish_chunk(chunk)?;
        }
        self.shared.set_active(false);
      }
    }
    Ok(())
  }

  fn send_diarizer_event(&mut self, event: DiarEvent) {
    let Some(sender) = self.diarizer.as_ref() else {
      return;
    };
    match sender.try_send(event) {
      Ok(()) => {}
      Err(TrySendError::Full(_)) => {
        self
          .shared
          .set_problem("live splitting queue full; interventions may be incomplete");
        self.diarizer = None;
      }
      Err(TrySendError::Disconnected(_)) => {
        self
          .shared
          .set_problem("live splitting stopped; interventions may be incomplete");
        self.diarizer = None;
      }
    }
  }

  fn write_gate_frames(&mut self, frames: Vec<GateFrame>) -> Result<()> {
    for frame in frames {
      self.rotate_if_needed(frame.index, frame.data.len())?;
      self.write_frame_to_active(&frame.data)?;
      self.send_diarizer_event(DiarEvent::Frame(frame));
    }
    Ok(())
  }

  fn finish_active(&mut self) -> Result<()> {
    let flush_decision = self.gate.flush();
    let already_closed = matches!(&flush_decision, GateDecision::Close { .. });
    // The track worker's final flush, whether the stop flag or a stream error ended the
    // stream: it always closes the diarizer's open turn as `session_end`, never as an
    // ordinary VAD `SegmentClosed`.
    self.apply_gate_decision(flush_decision, DiarEvent::SessionEnd)?;
    if !already_closed {
      self.send_diarizer_event(DiarEvent::SessionEnd);
    }
    if let Some(chunk) = self.active_chunk.take() {
      self.finish_chunk(chunk)?;
    }
    self.shared.set_active(false);
    Ok(())
  }

  fn rotate_if_needed(&mut self, frame_index: u64, frame_len: usize) -> Result<()> {
    let should_rotate = match &self.active_chunk {
      Some(chunk) => {
        let next_bytes = chunk.writer.data_bytes() + frame_len as u64;
        bytes_to_ms(next_bytes, &self.spec) > self.limits.max_duration_ms
          || next_bytes > self.limits.max_bytes
      }
      None => false,
    };
    if should_rotate {
      if let Some(chunk) = self.active_chunk.take() {
        self.finish_chunk(chunk)?;
      }
      let chunk = self.open_chunk(frame_index)?;
      self.active_chunk = Some(chunk);
    }
    Ok(())
  }

  fn write_frame_to_active(&mut self, frame: &[u8]) -> Result<()> {
    let (manifest_index, data_bytes) = {
      let chunk = self
        .active_chunk
        .as_mut()
        .ok_or_else(|| anyhow!("write requested without an active chunk"))?;
      chunk.writer.write_pcm(frame)?;
      (chunk.manifest_index, chunk.writer.data_bytes())
    };
    self
      .shared
      .bytes_saved
      .fetch_add(frame.len() as u64, Ordering::Relaxed);
    if self.last_progress_update.elapsed() >= self.limits.progress_interval {
      if let Some(manifest_index) = manifest_index {
        let duration_ms = bytes_to_ms(data_bytes, &self.spec);
        if let Err(error) = self.manifest.update_chunk(
          self.track_index,
          manifest_index,
          Some(duration_ms),
          data_bytes,
          false,
        ) {
          self
            .shared
            .set_problem(format!("manifest update failed: {error:#}"));
        }
      }
      self.last_progress_update = Instant::now();
    }
    Ok(())
  }

  fn push_frame(&mut self, frame: Vec<u8>) -> Result<()> {
    self.shared.frames_seen.fetch_add(1, Ordering::Relaxed);
    let rms = rms_level(self.spec.format, &frame);
    let is_speech = self.detector.is_speech(&frame)?;
    let decision = self.gate.push(frame, is_speech, rms);
    self.apply_gate_decision(decision, DiarEvent::SegmentClosed)
  }
}

impl Drop for TrackWorkerState<'_> {
  fn drop(&mut self) {
    if let Some(chunk) = self.active_chunk.take() {
      let data_bytes = chunk.writer.data_bytes();
      let duration_ms = bytes_to_ms(data_bytes, &self.spec);
      if let Some(manifest_index) = chunk.manifest_index
        && let Err(error) =
          self
            .manifest
            .finish_chunk(self.track_index, manifest_index, duration_ms, data_bytes)
      {
        self
          .shared
          .set_problem(format!("manifest update failed: {error:#}"));
      }
      self.shared.chunks_finished.fetch_add(1, Ordering::Relaxed);
    }
    self.shared.set_active(false);
  }
}

#[allow(clippy::too_many_arguments)]
fn run_track_worker<R: Read>(
  reader: R,
  spec: &SampleSpec,
  track_index: usize,
  track_id: &str,
  manifest: &ManifestStore,
  shared: &TrackShared,
  vad_config: &VadConfig,
  stop_flag: &AtomicBool,
  diarizer: Option<SyncSender<DiarEvent>>,
) -> Result<()> {
  let detector = WebrtcVad::new(*spec, vad_config.frame_ms, vad_config.aggressiveness)?;
  run_track_worker_full(
    reader,
    spec,
    track_index,
    track_id,
    manifest,
    shared,
    vad_config,
    stop_flag,
    ChunkLimits::default(),
    Box::new(detector),
    diarizer,
  )
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn run_track_worker_with_detector<R: Read>(
  reader: R,
  spec: &SampleSpec,
  track_index: usize,
  track_id: &str,
  manifest: &ManifestStore,
  shared: &TrackShared,
  vad_config: &VadConfig,
  stop_flag: &AtomicBool,
  limits: ChunkLimits,
  detector: Box<dyn SpeechDetector>,
) -> Result<()> {
  run_track_worker_full(
    reader,
    spec,
    track_index,
    track_id,
    manifest,
    shared,
    vad_config,
    stop_flag,
    limits,
    detector,
    None,
  )
}

#[allow(clippy::too_many_arguments)]
fn run_track_worker_full<R: Read>(
  mut reader: R,
  spec: &SampleSpec,
  track_index: usize,
  track_id: &str,
  manifest: &ManifestStore,
  shared: &TrackShared,
  vad_config: &VadConfig,
  stop_flag: &AtomicBool,
  limits: ChunkLimits,
  detector: Box<dyn SpeechDetector>,
  diarizer: Option<SyncSender<DiarEvent>>,
) -> Result<()> {
  spec.validate()?;
  vad_config.validate()?;
  let block_align = usize::try_from(spec.block_align())
    .context("sample block alignment does not fit in memory address space")?;
  let frame_samples = (((spec.rate as u64 * vad_config.frame_ms as u64) + 500) / 1000).max(1);
  let frame_samples_usize =
    usize::try_from(frame_samples).context("frame sample count does not fit in memory")?;
  let frame_bytes = frame_samples_usize
    .checked_mul(block_align)
    .ok_or_else(|| anyhow!("audio frame size overflow"))?;
  if frame_bytes == 0 || frame_bytes > MAX_FRAME_BYTES {
    bail!("audio frame size {frame_bytes} bytes exceeds supported limit ({MAX_FRAME_BYTES})");
  }
  let pending_capacity = frame_bytes
    .checked_add(READ_BUFFER_BYTES)
    .ok_or_else(|| anyhow!("audio buffer capacity overflow"))?;
  let track_dir = manifest.dir().join(track_id);
  shared.set_active(false);

  let mut state = TrackWorkerState::new_with_limits(
    track_index,
    track_id,
    track_dir,
    *spec,
    manifest,
    shared,
    vad_config,
    limits,
    detector,
    diarizer,
  )?;
  let mut pending: Vec<u8> = Vec::with_capacity(pending_capacity);
  let mut read_buffer = vec![0u8; READ_BUFFER_BYTES];

  let read_result: Result<()> = (|| {
    loop {
      match reader.read(&mut read_buffer) {
        Ok(0) => break,
        Ok(bytes_read) => {
          pending.extend_from_slice(&read_buffer[..bytes_read]);
          while pending.len() >= frame_bytes {
            let frame: Vec<u8> = pending.drain(..frame_bytes).collect();
            state.push_frame(frame)?;
          }
        }
        Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
        Err(error) => {
          if stop_flag.load(Ordering::SeqCst) {
            return Ok(());
          }
          return Err(error).context("read parec stream");
        }
      }
    }

    if pending.len() >= block_align {
      let aligned_len = pending.len() - (pending.len() % block_align);
      let final_frame = pending[..aligned_len].to_vec();
      state.push_frame(final_frame)?;
    }
    Ok(())
  })();

  let finish_result = state.finish_active();
  read_result.and(finish_result)?;

  if !stop_flag.load(Ordering::SeqCst) {
    bail!("capture stream ended unexpectedly");
  }
  Ok(())
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::diarization::{FinalizedTurn, SplitReason};
  use crate::pulse::{DeviceKind, SampleFormat};
  use crate::session::ManifestStore;
  use crate::transcribe::{Transcribed, Transcriber};
  use crate::transcript;
  use crate::vad::{SpeechDetector, VadConfig, rms_dbfs};
  use chrono::{Local, TimeZone};
  use std::fs;
  use std::io::Cursor;
  use std::sync::atomic::AtomicU64;

  static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

  fn temp_dir(tag: &str) -> PathBuf {
    let n = NEXT_TEMP.fetch_add(1, Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!(
      "dnotetaker-recorder-{}-{}-{}",
      std::process::id(),
      tag,
      n
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
  }

  fn device(name: &str, description: &str) -> Device {
    Device {
      name: name.to_string(),
      description: description.to_string(),
      kind: DeviceKind::Input,
      sample_spec: Some(SampleSpec {
        format: SampleFormat::S16Le,
        channels: 1,
        rate: 16000,
      }),
      raw_sample_spec: "s16le 1ch 16000Hz".to_string(),
      is_virtual_sink: false,
    }
  }

  fn started_time() -> DateTime<Local> {
    Local
      .with_ymd_and_hms(2026, 12, 31, 14, 5, 9)
      .single()
      .unwrap()
  }

  fn s16_frame(amplitude: i16, samples: usize) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(samples * 2);
    for _ in 0..samples {
      bytes.extend_from_slice(&amplitude.to_le_bytes());
    }
    bytes
  }

  struct NonZeroDetector;
  impl SpeechDetector for NonZeroDetector {
    fn is_speech(&mut self, frame: &[u8]) -> Result<bool> {
      Ok(frame.iter().any(|byte| *byte != 0))
    }
  }

  struct NeverSpeech;
  impl SpeechDetector for NeverSpeech {
    fn is_speech(&mut self, _frame: &[u8]) -> Result<bool> {
      Ok(false)
    }
  }

  fn fast_config() -> VadConfig {
    VadConfig {
      frame_ms: 20,
      aggressiveness: 2,
      pre_roll_ms: 20,
      speech_start_ms: 20,
      silence_ms: 700,
      min_utterance_ms: 20,
      rms_floor: 0.008,
      trailing_trim_ms: 200,
    }
  }

  fn spec_16k_mono() -> SampleSpec {
    SampleSpec {
      format: SampleFormat::S16Le,
      channels: 1,
      rate: 16000,
    }
  }

  #[test]
  fn parec_command_uses_native_spec() {
    let device = device("mic-source", "Camera Mono");
    let spec = device.sample_spec().unwrap();
    let command = build_parec_command(&device, &spec);
    let args: Vec<String> = command
      .get_args()
      .map(|arg| arg.to_string_lossy().into_owned())
      .collect();
    assert!(args.contains(&"--raw".to_string()));
    assert!(args.contains(&"--device=mic-source".to_string()));
    assert!(args.contains(&"--format=s16le".to_string()));
    assert!(args.contains(&"--rate=16000".to_string()));
    assert!(args.contains(&"--channels=1".to_string()));
    assert!(args.contains(&"--latency-msec=20".to_string()));
    assert!(args.iter().all(|arg| !arg.contains("48000")));
  }

  #[test]
  fn background_noise_never_creates_chunks() {
    let root = temp_dir("noise");
    let device = device("mic-source", "Camera Mono");
    let vad = VadConfig::default();
    let manifest =
      ManifestStore::create(&root, std::slice::from_ref(&device), started_time(), &vad).unwrap();
    let track_id = manifest.snapshot().tracks[0].id.clone();
    let shared = TrackShared::new();
    let stop_flag = AtomicBool::new(true);
    let mut pcm = Vec::new();
    for _ in 0..200 {
      pcm.extend_from_slice(&s16_frame(8192, 320));
    }
    run_track_worker_with_detector(
      Cursor::new(pcm),
      &spec_16k_mono(),
      0,
      &track_id,
      &manifest,
      &shared,
      &vad,
      &stop_flag,
      ChunkLimits::default(),
      Box::new(NeverSpeech),
    )
    .unwrap();
    assert_eq!(shared.chunks_opened(), 0);
    assert_eq!(shared.chunks_finished(), 0);
    assert_eq!(shared.bytes_saved(), 0);
    assert!(manifest.snapshot().tracks[0].chunks.is_empty());
    assert_eq!(
      fs::read_dir(manifest.dir().join(&track_id))
        .unwrap()
        .count(),
      0
    );
    fs::remove_dir_all(root).unwrap();
  }

  #[test]
  fn worker_skips_silence_and_trims_with_webbrtc_style_windows() {
    let root = temp_dir("gating");
    let device = device("mic-source", "Camera Mono");
    let vad = VadConfig::default();
    let manifest =
      ManifestStore::create(&root, std::slice::from_ref(&device), started_time(), &vad).unwrap();
    let track_id = manifest.snapshot().tracks[0].id.clone();
    let shared = TrackShared::new();
    let stop_flag = AtomicBool::new(true);

    let samples_per_frame = 320;
    let mut pcm = Vec::new();
    for _ in 0..100 {
      pcm.extend_from_slice(&s16_frame(0, samples_per_frame));
    }
    for _ in 0..75 {
      pcm.extend_from_slice(&s16_frame(8192, samples_per_frame));
    }
    for _ in 0..200 {
      pcm.extend_from_slice(&s16_frame(0, samples_per_frame));
    }
    for _ in 0..25 {
      pcm.extend_from_slice(&s16_frame(8192, samples_per_frame));
    }

    run_track_worker_with_detector(
      Cursor::new(pcm),
      &spec_16k_mono(),
      0,
      &track_id,
      &manifest,
      &shared,
      &vad,
      &stop_flag,
      ChunkLimits::default(),
      Box::new(NonZeroDetector),
    )
    .unwrap();

    assert!(!shared.is_active());
    assert_eq!(shared.chunks_opened(), 2);
    assert_eq!(shared.chunks_finished(), 2);
    assert_eq!(shared.bytes_saved(), 105 * 640 + 45 * 640);
    assert!(shared.problem().is_none());

    let snapshot = manifest.snapshot();
    let chunks = &snapshot.tracks[0].chunks;
    assert_eq!(chunks.len(), 2);
    assert_eq!(chunks[0].start_ms, 1600);
    assert_eq!(chunks[0].duration_ms, Some(2100));
    assert_eq!(chunks[0].data_bytes, 105 * 640);
    assert!(chunks[0].finalized);
    assert_eq!(chunks[1].start_ms, 7100);
    assert_eq!(chunks[1].duration_ms, Some(900));
    assert_eq!(chunks[1].data_bytes, 45 * 640);
    assert!(chunks[1].finalized);

    for chunk in chunks {
      let path = manifest.dir().join(&chunk.file);
      let bytes = fs::read(&path).unwrap();
      assert_eq!(&bytes[0..4], b"RIFF");
      assert_eq!(&bytes[36..40], b"data");
      let data_len = u32::from_le_bytes([bytes[40], bytes[41], bytes[42], bytes[43]]) as usize;
      assert_eq!(data_len, chunk.data_bytes as usize);
      assert_eq!(bytes.len(), 44 + data_len);
      let level = rms_dbfs(SampleFormat::S16Le, &bytes[44..]);
      assert!(level > -35.0, "chunk {} RMS level {level}", chunk.file);
    }
    fs::remove_dir_all(root).unwrap();
  }

  #[test]
  fn worker_does_not_create_files_for_silence_only() {
    let root = temp_dir("silence");
    let device = device("mic-source", "Camera Mono");
    let manifest = ManifestStore::create(
      &root,
      std::slice::from_ref(&device),
      started_time(),
      &VadConfig::default(),
    )
    .unwrap();
    let track_id = manifest.snapshot().tracks[0].id.clone();
    let shared = TrackShared::new();
    let stop_flag = AtomicBool::new(true);
    let mut pcm = Vec::new();
    for _ in 0..50 {
      pcm.extend_from_slice(&s16_frame(0, 320));
    }
    run_track_worker_with_detector(
      Cursor::new(pcm),
      &spec_16k_mono(),
      0,
      &track_id,
      &manifest,
      &shared,
      &VadConfig::default(),
      &stop_flag,
      ChunkLimits::default(),
      Box::new(NonZeroDetector),
    )
    .unwrap();
    assert_eq!(shared.chunks_opened(), 0);
    assert_eq!(shared.bytes_saved(), 0);
    assert!(manifest.snapshot().tracks[0].chunks.is_empty());
    assert_eq!(
      fs::read_dir(manifest.dir().join(&track_id))
        .unwrap()
        .count(),
      0
    );
    fs::remove_dir_all(root).unwrap();
  }

  #[test]
  fn worker_rotates_chunk_at_max_duration() {
    let root = temp_dir("rotation");
    let device = device("mic-source", "Camera Mono");
    let vad = VadConfig::default();
    let manifest =
      ManifestStore::create(&root, std::slice::from_ref(&device), started_time(), &vad).unwrap();
    let track_id = manifest.snapshot().tracks[0].id.clone();
    let shared = TrackShared::new();
    let stop_flag = AtomicBool::new(true);
    let frame = s16_frame(4096, 320);
    let total_frames = 15_005usize;
    let mut pcm = Vec::with_capacity(total_frames * frame.len());
    for _ in 0..total_frames {
      pcm.extend_from_slice(&frame);
    }
    run_track_worker_with_detector(
      Cursor::new(pcm),
      &spec_16k_mono(),
      0,
      &track_id,
      &manifest,
      &shared,
      &vad,
      &stop_flag,
      ChunkLimits::default(),
      Box::new(NonZeroDetector),
    )
    .unwrap();
    let snapshot = manifest.snapshot();
    let chunks = &snapshot.tracks[0].chunks;
    assert_eq!(chunks.len(), 2);
    assert_eq!(chunks[0].start_ms, 0);
    assert_eq!(chunks[0].duration_ms, Some(300_000));
    assert_eq!(chunks[1].start_ms, 300_000);
    assert_eq!(chunks[1].duration_ms, Some(100));
    assert_eq!(
      shared.bytes_saved(),
      total_frames as u64 * frame.len() as u64
    );
    assert!(manifest.dir().join(&chunks[0].file).is_file());
    assert!(manifest.dir().join(&chunks[1].file).is_file());
    fs::remove_dir_all(root).unwrap();
  }

  #[test]
  fn worker_flushes_kept_trailing_silence_on_clean_stop() {
    let root = temp_dir("flush-tail");
    let device = device("mic-source", "Camera Mono");
    let vad = VadConfig::default();
    let manifest =
      ManifestStore::create(&root, std::slice::from_ref(&device), started_time(), &vad).unwrap();
    let track_id = manifest.snapshot().tracks[0].id.clone();
    let shared = TrackShared::new();
    let stop_flag = AtomicBool::new(true);
    let mut pcm = Vec::new();
    for _ in 0..20 {
      pcm.extend_from_slice(&s16_frame(8192, 320));
    }
    for _ in 0..20 {
      pcm.extend_from_slice(&s16_frame(0, 320));
    }
    run_track_worker_with_detector(
      Cursor::new(pcm),
      &spec_16k_mono(),
      0,
      &track_id,
      &manifest,
      &shared,
      &vad,
      &stop_flag,
      ChunkLimits::default(),
      Box::new(NonZeroDetector),
    )
    .unwrap();
    let snapshot = manifest.snapshot();
    let chunks = &snapshot.tracks[0].chunks;
    assert_eq!(chunks.len(), 1);
    assert_eq!(chunks[0].start_ms, 0);
    assert_eq!(chunks[0].duration_ms, Some(600));
    assert_eq!(chunks[0].data_bytes, 30 * 640);
    assert!(chunks[0].finalized);
    fs::remove_dir_all(root).unwrap();
  }

  #[test]
  fn worker_uses_actual_bytes_for_partial_final_frame_duration() {
    let root = temp_dir("partial");
    let device = device("mic-source", "Camera Mono");
    let vad = fast_config();
    let manifest =
      ManifestStore::create(&root, std::slice::from_ref(&device), started_time(), &vad).unwrap();
    let track_id = manifest.snapshot().tracks[0].id.clone();
    let shared = TrackShared::new();
    let stop_flag = AtomicBool::new(true);
    let mut pcm = Vec::new();
    for _ in 0..3 {
      pcm.extend_from_slice(&s16_frame(8192, 320));
    }
    pcm.extend_from_slice(&s16_frame(8192, 50));
    run_track_worker_with_detector(
      Cursor::new(pcm),
      &spec_16k_mono(),
      0,
      &track_id,
      &manifest,
      &shared,
      &vad,
      &stop_flag,
      ChunkLimits::default(),
      Box::new(NonZeroDetector),
    )
    .unwrap();
    let chunk = &manifest.snapshot().tracks[0].chunks[0];
    assert_eq!(chunk.data_bytes, 3 * 640 + 100);
    assert_eq!(chunk.duration_ms, Some(63));
    fs::remove_dir_all(root).unwrap();
  }

  #[test]
  fn worker_rotates_chunk_at_byte_limit() {
    let root = temp_dir("byte-rotation");
    let device = device("mic-source", "Camera Mono");
    let vad = fast_config();
    let manifest =
      ManifestStore::create(&root, std::slice::from_ref(&device), started_time(), &vad).unwrap();
    let track_id = manifest.snapshot().tracks[0].id.clone();
    let shared = TrackShared::new();
    let stop_flag = AtomicBool::new(true);
    let frame = s16_frame(4096, 320);
    let mut pcm = Vec::new();
    for _ in 0..5 {
      pcm.extend_from_slice(&frame);
    }
    let limits = ChunkLimits {
      max_duration_ms: 300_000,
      max_bytes: 1500,
      progress_interval: Duration::from_secs(2),
    };
    run_track_worker_with_detector(
      Cursor::new(pcm),
      &spec_16k_mono(),
      0,
      &track_id,
      &manifest,
      &shared,
      &vad,
      &stop_flag,
      limits,
      Box::new(NonZeroDetector),
    )
    .unwrap();
    let snapshot = manifest.snapshot();
    let chunks = &snapshot.tracks[0].chunks;
    assert_eq!(chunks.len(), 3);
    assert_eq!(chunks[0].data_bytes, 1280);
    assert_eq!(chunks[0].duration_ms, Some(40));
    assert_eq!(chunks[1].data_bytes, 1280);
    assert_eq!(chunks[1].duration_ms, Some(40));
    assert_eq!(chunks[2].data_bytes, 640);
    assert_eq!(chunks[2].duration_ms, Some(20));
    assert!(chunks.iter().all(|chunk| chunk.data_bytes <= 1500));
    fs::remove_dir_all(root).unwrap();
  }

  #[test]
  fn open_chunk_progress_is_persisted_before_finalization() {
    let root = temp_dir("progress");
    let device = device("mic-source", "Camera Mono");
    let vad = fast_config();
    let manifest =
      ManifestStore::create(&root, std::slice::from_ref(&device), started_time(), &vad).unwrap();
    let track_id = manifest.snapshot().tracks[0].id.clone();
    let shared = TrackShared::new();
    let limits = ChunkLimits {
      max_duration_ms: 300_000,
      max_bytes: 256 * 1024 * 1024,
      progress_interval: Duration::ZERO,
    };
    let mut state = TrackWorkerState::new_with_limits(
      0,
      &track_id,
      manifest.dir().join(&track_id),
      spec_16k_mono(),
      &manifest,
      &shared,
      &vad,
      limits,
      Box::new(NonZeroDetector),
      None,
    )
    .unwrap();
    state.push_frame(s16_frame(8192, 320)).unwrap();
    let snapshot = manifest.snapshot();
    let chunk = &snapshot.tracks[0].chunks[0];
    assert_eq!(chunk.duration_ms, Some(20));
    assert_eq!(chunk.data_bytes, 640);
    assert!(!chunk.finalized);
    state.finish_active().unwrap();
    let snapshot = manifest.snapshot();
    let chunk = &snapshot.tracks[0].chunks[0];
    assert_eq!(chunk.duration_ms, Some(20));
    assert!(chunk.finalized);
    fs::remove_dir_all(root).unwrap();
  }

  #[test]
  fn worker_reports_unexpected_eof_but_keeps_finalized_chunk() {
    let root = temp_dir("eof");
    let device = device("mic-source", "Camera Mono");
    let vad = fast_config();
    let manifest =
      ManifestStore::create(&root, std::slice::from_ref(&device), started_time(), &vad).unwrap();
    let track_id = manifest.snapshot().tracks[0].id.clone();
    let shared = TrackShared::new();
    let stop_flag = AtomicBool::new(false);
    let mut pcm = Vec::new();
    for _ in 0..3 {
      pcm.extend_from_slice(&s16_frame(8192, 320));
    }
    let error = run_track_worker_with_detector(
      Cursor::new(pcm),
      &spec_16k_mono(),
      0,
      &track_id,
      &manifest,
      &shared,
      &vad,
      &stop_flag,
      ChunkLimits::default(),
      Box::new(NonZeroDetector),
    )
    .unwrap_err();
    assert!(
      error
        .to_string()
        .contains("capture stream ended unexpectedly")
    );
    let snapshot = manifest.snapshot();
    assert_eq!(snapshot.tracks[0].chunks.len(), 1);
    let chunk = &snapshot.tracks[0].chunks[0];
    assert!(chunk.finalized);
    assert_eq!(chunk.duration_ms, Some(60));
    assert_eq!(chunk.data_bytes, 3 * 640);
    fs::remove_dir_all(root).unwrap();
  }

  #[test]
  fn recorder_rejects_empty_selection_and_unsupported_source() {
    let root = temp_dir("start-errors");
    let error = match Recorder::start(&root, &[]) {
      Ok(_) => panic!("expected empty selection error"),
      Err(error) => error,
    };
    assert!(error.to_string().contains("no audio sources selected"));
    let mut bad = device("weird", "Weird");
    bad.sample_spec = None;
    bad.raw_sample_spec = "u8 1ch 8000Hz".to_string();
    let error = match Recorder::start(&root, &[bad]) {
      Ok(_) => panic!("expected unsupported source error"),
      Err(error) => error,
    };
    assert!(error.to_string().contains("unsupported sample format"));
    assert_eq!(fs::read_dir(&root).unwrap().count(), 0);
    fs::remove_dir_all(root).unwrap();
  }
  #[test]
  fn supervise_worker_turns_panic_into_track_error() {
    let root = temp_dir("supervisor-panic");
    let device = device("mic-source", "Camera Mono");
    let manifest = ManifestStore::create(
      &root,
      std::slice::from_ref(&device),
      started_time(),
      &VadConfig::default(),
    )
    .unwrap();
    let shared = TrackShared::new();
    supervise_worker(
      || -> Result<()> {
        panic!("synthetic worker panic");
      },
      &shared,
      &manifest,
    );
    assert_eq!(shared.state(), TrackState::Error);
    assert!(!shared.is_active());
    let problem = shared.problem().unwrap_or_default();
    assert!(
      problem.contains("track worker panicked"),
      "problem={problem}"
    );
    assert!(
      problem.contains("synthetic worker panic"),
      "problem={problem}"
    );
    fs::remove_dir_all(root).unwrap();
  }

  #[test]
  fn recorder_rejects_out_of_range_sample_spec() {
    let root = temp_dir("spec-bounds");
    let mut bad = device("weird", "Weird");
    bad.sample_spec = Some(SampleSpec {
      format: SampleFormat::S16Le,
      channels: 33,
      rate: 48000,
    });
    let error = match Recorder::start(&root, &[bad]) {
      Ok(_) => panic!("expected out-of-range spec error"),
      Err(error) => error,
    };
    assert!(error.to_string().contains("unsupported channel count"));
    assert_eq!(fs::read_dir(&root).unwrap().count(), 0);
    fs::remove_dir_all(root).unwrap();
  }
  #[test]
  fn dropping_worker_state_finalizes_open_chunk() {
    let root = temp_dir("drop-finalize");
    let device = device("mic-source", "Camera Mono");
    let vad = fast_config();
    let manifest =
      ManifestStore::create(&root, std::slice::from_ref(&device), started_time(), &vad).unwrap();
    let track_id = manifest.snapshot().tracks[0].id.clone();
    let shared = TrackShared::new();
    let limits = ChunkLimits {
      max_duration_ms: 300_000,
      max_bytes: 256 * 1024 * 1024,
      progress_interval: Duration::from_secs(2),
    };
    {
      let mut state = TrackWorkerState::new_with_limits(
        0,
        &track_id,
        manifest.dir().join(&track_id),
        spec_16k_mono(),
        &manifest,
        &shared,
        &vad,
        limits,
        Box::new(NonZeroDetector),
        None,
      )
      .unwrap();
      state.push_frame(s16_frame(8192, 320)).unwrap();
      assert!(shared.is_active());
      // state drops here without finish_active, simulating an unwind.
    }
    let snapshot = manifest.snapshot();
    let chunk = &snapshot.tracks[0].chunks[0];
    assert!(chunk.finalized);
    assert_eq!(chunk.data_bytes, 640);
    assert_eq!(chunk.duration_ms, Some(20));
    let path = manifest.dir().join(&chunk.file);
    assert_eq!(fs::read(&path).unwrap().len(), 44 + 640);
    assert_eq!(shared.state(), TrackState::Idle);
    fs::remove_dir_all(root).unwrap();
  }
  #[test]
  fn missing_model_disables_live_split_with_warning() {
    let options = RecorderOptions {
      live_split: true,
      speaker_model_path: Some(PathBuf::from("/nonexistent/speaker-model.onnx")),
      ..RecorderOptions::default()
    };
    let (embedder, warning) = init_live_embedder(&options);
    assert!(embedder.is_none());
    let warning = warning.expect("warning expected");
    assert!(warning.contains("disabled"), "warning={warning}");
    let options = RecorderOptions {
      live_split: false,
      ..RecorderOptions::default()
    };
    let (embedder, warning) = init_live_embedder(&options);
    assert!(embedder.is_none());
    assert!(warning.is_none());
  }

  #[test]
  fn diarizer_queue_capacity_is_bounded_by_bytes() {
    let spec = spec_16k_mono();
    assert_eq!(diarizer_queue_capacity(&spec, 20), 1024);
    let big = SampleSpec {
      format: SampleFormat::Float32Le,
      channels: 32,
      rate: 384_000,
    };
    assert_eq!(diarizer_queue_capacity(&big, 20), 16);
  }

  struct ConstantEmbedder;
  impl SpeakerEmbedder for ConstantEmbedder {
    fn dim(&self) -> usize {
      3
    }

    fn embed(&self, _samples_16k: &[f32]) -> Result<Vec<f32>> {
      Ok(vec![1.0, 0.0, 0.0])
    }
  }

  /// Collects the turns the diarizer publishes for one track, so a test can read the
  /// provenance a transcript worker would receive.
  #[derive(Default)]
  struct PublishedTurns(Mutex<Vec<FinalizedTurn>>);

  impl TurnSink for PublishedTurns {
    fn publish(&self, turn: &FinalizedTurn) {
      self.0.lock().unwrap().push(turn.clone());
    }
  }

  /// The stop path, not a direct `end_session()` call: the track worker's final flush
  /// closes the diarizer's open turn as `session_end`, never as a VAD segment close.
  #[test]
  fn split_reason_sites_session_end_comes_from_the_track_worker_flush() {
    let root = temp_dir("session-end-reason");
    let device = device("mic-source", "Camera Mono");
    let vad = fast_config();
    let manifest = Arc::new(
      ManifestStore::create(&root, std::slice::from_ref(&device), started_time(), &vad).unwrap(),
    );
    let track_id = manifest.snapshot().tracks[0].id.clone();
    let shared = Arc::new(TrackShared::new());
    let sink = Arc::new(PublishedTurns::default());
    let (sender, handle) = spawn_diarizer(
      spec_16k_mono(),
      vad.frame_ms,
      Arc::new(ConstantEmbedder),
      manifest.clone(),
      0,
      track_id.clone(),
      shared.clone(),
      Some(sink.clone() as Arc<dyn TurnSink>),
      None,
    )
    .unwrap();
    let stop_flag = AtomicBool::new(true);
    let mut pcm = Vec::new();
    for _ in 0..20 {
      pcm.extend_from_slice(&s16_frame(8192, 320));
    }
    run_track_worker_with_diarizer_for_test(
      Cursor::new(pcm),
      &spec_16k_mono(),
      &manifest,
      &shared,
      &vad,
      &stop_flag,
      Some(sender),
    )
    .unwrap();
    handle.join().unwrap();
    let published = sink.0.lock().unwrap().clone();
    assert_eq!(published.len(), 1, "{published:?}");
    let turn = &published[0];
    assert_eq!(
      turn.split_reason,
      SplitReason::SessionEnd,
      "stopping stamps session_end on the published turn"
    );
    assert_eq!(turn.turn_seq, 1, "first intervention on this track");
    assert_eq!(turn.segment_seq, 1);
    assert_eq!(turn.gap_before_ms, 0, "no predecessor on this track");
    assert!(turn.file.contains("000001_S1_"), "{}", turn.file);
    let intervention = &manifest.snapshot().tracks[0].interventions[0];
    assert_eq!(intervention.file, turn.file);
    assert!(intervention.finalized, "the intervention still finalizes");
    assert!(shared.problem().is_none(), "{:?}", shared.problem());
    fs::remove_dir_all(root).unwrap();
  }

  #[test]
  fn raw_worker_feeds_diarizer_channel_and_writes_intervention() {
    let root = temp_dir("worker-diarizer");
    let device = device("mic-source", "Camera Mono");
    let vad = fast_config();
    let manifest = Arc::new(
      ManifestStore::create(&root, std::slice::from_ref(&device), started_time(), &vad).unwrap(),
    );
    let track_id = manifest.snapshot().tracks[0].id.clone();
    let shared = Arc::new(TrackShared::new());
    let embedder: Arc<dyn SpeakerEmbedder> = Arc::new(ConstantEmbedder);
    let (sender, handle) = spawn_diarizer(
      spec_16k_mono(),
      vad.frame_ms,
      embedder,
      manifest.clone(),
      0,
      track_id.clone(),
      shared.clone(),
      None,
      None,
    )
    .unwrap();
    let stop_flag = AtomicBool::new(true);
    let mut pcm = Vec::new();
    for _ in 0..20 {
      pcm.extend_from_slice(&s16_frame(8192, 320));
    }
    run_track_worker_with_diarizer_for_test(
      Cursor::new(pcm),
      &spec_16k_mono(),
      &manifest,
      &shared,
      &vad,
      &stop_flag,
      Some(sender),
    )
    .unwrap();
    handle.join().unwrap();
    let snapshot = manifest.snapshot();
    assert_eq!(snapshot.tracks[0].chunks.len(), 1);
    assert!(snapshot.tracks[0].chunks[0].finalized);
    assert_eq!(snapshot.tracks[0].interventions.len(), 1);
    let intervention = &snapshot.tracks[0].interventions[0];
    assert_eq!(intervention.speaker, "S1");
    assert!(intervention.finalized);
    assert!(intervention.confidence.is_none());
    let path = manifest.dir().join(&intervention.file);
    let bytes = fs::read(&path).unwrap();
    assert_eq!(&bytes[0..4], b"RIFF");
    assert_eq!(bytes.len(), 44 + intervention.data_bytes as usize);
    fs::remove_dir_all(root).unwrap();
  }

  struct FixedTranscriber(&'static str);
  impl Transcriber for FixedTranscriber {
    fn transcribe(&mut self, _samples: &[f32]) -> Result<Transcribed> {
      Ok(Transcribed {
        text: self.0.to_string(),
        language: Some("en".to_string()),
        language_probability: Some(0.9),
        in_scope_probability: Some(0.95),
      })
    }
  }

  #[test]
  fn transcript_decision_requires_live_split_and_a_pinned_model() {
    let root = temp_dir("transcript-decision");
    let options = RecorderOptions::default();
    let reason = transcript_decision(&options, false, &root, &ModelOverrides::default())
      .expect("no turns without live splitting");
    assert!(reason.contains("live speaker splitting is off"), "{reason}");

    let opted_out = RecorderOptions {
      transcription: false,
      ..RecorderOptions::default()
    };
    let reason = transcript_decision(&opted_out, true, &root, &ModelOverrides::default())
      .expect("explicit opt-out");
    assert!(reason.contains("disabled"), "{reason}");

    let missing = ModelOverrides {
      asr: Some(root.join("absent.gguf")),
      langid: None,
    };
    let reason = transcript_decision(&options, true, &root, &missing).expect("missing model");
    assert!(reason.contains("absent.gguf"), "{reason}");
    fs::remove_dir_all(root).unwrap();
  }

  #[test]
  fn missing_speaker_store_only_disables_names() {
    let root = temp_dir("store-missing");
    let mut notes = Vec::new();
    let options = RecorderOptions {
      speaker_store_dir: Some(root.join("speakers")),
      ..RecorderOptions::default()
    };
    assert!(load_speaker_store(&options, 3, &mut notes).is_none());
    assert!(
      notes.iter().any(|note| note.contains("speaker names off")),
      "{notes:?}"
    );
    fs::remove_dir_all(root).unwrap();
  }

  #[test]
  fn diarizer_turns_feed_the_transcript_worker() {
    let root = temp_dir("worker-transcript");
    let device = device("mic-source", "Camera Mono");
    let vad = fast_config();
    let manifest = Arc::new(
      ManifestStore::create(&root, std::slice::from_ref(&device), started_time(), &vad).unwrap(),
    );
    let track_id = manifest.snapshot().tracks[0].id.clone();
    let shared = Arc::new(TrackShared::new());
    let worker = TranscriptWorker::start(manifest.dir(), vec![track_id.clone()], || {
      Ok(Box::new(FixedTranscriber("hello transcript")) as Box<dyn Transcriber>)
    });
    let turn_sink = worker
      .queue()
      .map(|queue| Arc::new(queue) as Arc<dyn TurnSink>);
    let (sender, handle) = spawn_diarizer(
      spec_16k_mono(),
      vad.frame_ms,
      Arc::new(ConstantEmbedder),
      manifest.clone(),
      0,
      track_id.clone(),
      shared.clone(),
      turn_sink,
      None,
    )
    .unwrap();
    let stop_flag = AtomicBool::new(true);
    let mut pcm = Vec::new();
    for _ in 0..20 {
      pcm.extend_from_slice(&s16_frame(8192, 320));
    }
    run_track_worker_with_diarizer_for_test(
      Cursor::new(pcm),
      &spec_16k_mono(),
      &manifest,
      &shared,
      &vad,
      &stop_flag,
      Some(sender),
    )
    .unwrap();
    handle.join().unwrap();
    let summary = worker.shutdown();
    assert_eq!(summary.written, 1, "{summary:?}");
    assert_eq!(summary.dropped, 0);
    assert_eq!(summary.problem, None);
    assert_eq!(summary.path, transcript_path(manifest.dir()));

    let entries = transcript::read_transcript(&transcript_path(manifest.dir())).unwrap();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].track_id, track_id);
    assert_eq!(entries[0].speaker, "S1");
    assert_eq!(entries[0].text, "hello transcript");
    assert_eq!(entries[0].lang.as_deref(), Some("en"));
    assert_eq!(
      entries[0].file,
      manifest.snapshot().tracks[0].interventions[0].file
    );
    assert!(entries[0].duration_ms > 0);

    // Raw audio and interventions are untouched by the transcript path.
    assert_eq!(manifest.snapshot().tracks[0].chunks.len(), 1);
    assert!(manifest.snapshot().tracks[0].chunks[0].finalized);
    assert_eq!(manifest.snapshot().tracks[0].interventions.len(), 1);
    fs::remove_dir_all(root).unwrap();
  }

  #[allow(clippy::too_many_arguments)]
  fn run_track_worker_with_diarizer_for_test<R: Read>(
    reader: R,
    spec: &SampleSpec,
    manifest: &Arc<ManifestStore>,
    shared: &Arc<TrackShared>,
    vad_config: &VadConfig,
    stop_flag: &AtomicBool,
    diarizer: Option<SyncSender<DiarEvent>>,
  ) -> Result<()> {
    run_track_worker_full(
      reader,
      spec,
      0,
      &manifest.snapshot().tracks[0].id,
      manifest,
      shared,
      vad_config,
      stop_flag,
      ChunkLimits::default(),
      Box::new(NonZeroDetector),
      diarizer,
    )
  }
}
