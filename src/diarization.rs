use crate::pulse::SampleSpec;
use crate::recorder::TrackShared;
use crate::session::{InterventionManifest, ManifestStore};
use crate::speaker_map::SessionSpeakers;
use crate::speakers::{SpeakerCandidate, SpeakerMatch, SpeakerStore};
use crate::vad::{GateFrame, resample_frame_16k_mono};
use crate::wav::WavChunkWriter;
use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use sherpa_onnx::{SpeakerEmbeddingExtractor, SpeakerEmbeddingExtractorConfig};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

pub const DEFAULT_MODEL_PATH: &str = "models/nemo_en_titanet_small.onnx";
pub const MODEL_ENV: &str = "DNOTETAKER_SPEAKER_MODEL";

pub const PAUSE_SPLIT_MS: u64 = 200;
pub const MIN_TURN_MS: u64 = 300;
pub const MERGE_GAP_MS: u64 = 1000;
pub const PAD_MS: u64 = 40;
pub const MAX_ISLAND_MS: u64 = 10_000;
pub const MAX_INTERVENTION_MS: u64 = 300_000;
pub const MAX_INTERVENTION_BYTES: u64 = 256 * 1024 * 1024;
pub const THRESHOLD_ID: f32 = 0.60;
pub const THRESHOLD_NEW: f32 = 0.45;
pub const MIN_NEW_SPEAKER_MS: u64 = 1000;
pub const MAX_PROTOTYPES: usize = 16;
pub const MIN_NEW_SPEAKER_ISLANDS: usize = 2;
pub const SINGLE_ISLAND_MINT_MS: u64 = 3000;
pub const PENDING_MATCH_THRESHOLD: f32 = 0.45;
pub const SHORT_ASSIGN_FLOOR: f32 = 0.05;
/// Ranked enrolled-store candidates published with each turn for the speaker panel.
pub const MAX_IDENTITY_CANDIDATES: usize = 5;

pub fn default_model_path() -> PathBuf {
  std::env::var_os(MODEL_ENV)
    .map(PathBuf::from)
    .unwrap_or_else(|| PathBuf::from(DEFAULT_MODEL_PATH))
}

#[derive(Debug, Clone)]
pub struct DiarizationConfig {
  pub pause_split_ms: u64,
  pub min_turn_ms: u64,
  pub merge_gap_ms: u64,
  pub pad_ms: u64,
  pub max_island_ms: u64,
  pub max_intervention_ms: u64,
  pub max_intervention_bytes: u64,
  pub threshold_id: f32,
  pub threshold_new: f32,
  pub min_new_speaker_ms: u64,
  pub min_new_speaker_islands: usize,
  pub single_island_mint_ms: u64,
  pub pending_match_threshold: f32,
  pub short_assign_floor: f32,
  pub max_pending_speakers: usize,
  pub max_prototypes: usize,
  pub max_speakers: usize,
  pub max_island_bytes: usize,
}

impl Default for DiarizationConfig {
  fn default() -> Self {
    Self {
      pause_split_ms: PAUSE_SPLIT_MS,
      min_turn_ms: MIN_TURN_MS,
      merge_gap_ms: MERGE_GAP_MS,
      pad_ms: PAD_MS,
      max_island_ms: MAX_ISLAND_MS,
      max_intervention_ms: MAX_INTERVENTION_MS,
      max_intervention_bytes: MAX_INTERVENTION_BYTES,
      threshold_id: THRESHOLD_ID,
      threshold_new: THRESHOLD_NEW,
      min_new_speaker_ms: MIN_NEW_SPEAKER_MS,
      min_new_speaker_islands: MIN_NEW_SPEAKER_ISLANDS,
      single_island_mint_ms: SINGLE_ISLAND_MINT_MS,
      pending_match_threshold: PENDING_MATCH_THRESHOLD,
      short_assign_floor: SHORT_ASSIGN_FLOOR,
      max_pending_speakers: 8,
      max_prototypes: MAX_PROTOTYPES,
      max_speakers: 64,
      max_island_bytes: 16 * 1024 * 1024,
    }
  }
}

pub trait SpeakerEmbedder: Send + Sync {
  fn embed(&self, samples_16k: &[f32]) -> Result<Vec<f32>>;
  /// Embedding width this model produces. The enrolled speaker store is only matched
  /// when its vectors have exactly this width (`speakers::SpeakerStore::load`).
  fn dim(&self) -> usize;
}

pub struct SherpaSpeakerEmbedder {
  extractor: Mutex<SpeakerEmbeddingExtractor>,
}

impl SherpaSpeakerEmbedder {
  pub fn load(model_path: &Path, num_threads: i32) -> Result<Self> {
    if !model_path.is_file() {
      bail!("speaker model not found: {}", model_path.display());
    }
    let model = model_path
      .to_str()
      .ok_or_else(|| {
        anyhow!(
          "speaker model path is not valid UTF-8: {}",
          model_path.display()
        )
      })?
      .to_string();
    let config = SpeakerEmbeddingExtractorConfig {
      model: Some(model),
      num_threads,
      debug: false,
      provider: Some("cpu".to_string()),
    };
    let extractor = SpeakerEmbeddingExtractor::create(&config)
      .ok_or_else(|| anyhow!("failed to load speaker model {}", model_path.display()))?;
    Ok(Self {
      extractor: Mutex::new(extractor),
    })
  }
}

impl SpeakerEmbedder for SherpaSpeakerEmbedder {
  /// Embedding width of the loaded model (192 for nemo_en_titanet_small).
  fn dim(&self) -> usize {
    let guard = self
      .extractor
      .lock()
      .unwrap_or_else(|poisoned| poisoned.into_inner());
    guard.dim().max(0) as usize
  }

  fn embed(&self, samples_16k: &[f32]) -> Result<Vec<f32>> {
    if samples_16k.is_empty() {
      bail!("empty audio for speaker embedding");
    }
    let extractor = self
      .extractor
      .lock()
      .unwrap_or_else(|poisoned| poisoned.into_inner());
    let stream = extractor
      .create_stream()
      .ok_or_else(|| anyhow!("failed to create speaker embedding stream"))?;
    stream.accept_waveform(16_000, samples_16k);
    stream.input_finished();
    if !extractor.is_ready(&stream) {
      bail!("not enough audio for speaker embedding");
    }
    let embedding = extractor
      .compute(&stream)
      .ok_or_else(|| anyhow!("speaker embedding extraction failed"))?;
    normalize_embedding(embedding)
  }
}

fn normalize_embedding(mut embedding: Vec<f32>) -> Result<Vec<f32>> {
  let norm = embedding.iter().map(|v| v * v).sum::<f32>().sqrt();
  if !norm.is_finite() || norm <= 1e-9 {
    bail!("speaker embedding has invalid norm");
  }
  for value in &mut embedding {
    *value /= norm;
  }
  Ok(embedding)
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
  if a.len() != b.len() {
    return -1.0;
  }
  a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn frames_for_ms(ms: u64, frame_ms: u32) -> usize {
  (((ms + frame_ms as u64 / 2) / frame_ms as u64).max(1)) as usize
}

fn frames_to_ms(frame_index: u64, frame_samples: u64, rate: u32) -> u64 {
  frame_index
    .saturating_mul(frame_samples)
    .saturating_mul(1000)
    / rate as u64
}

fn bytes_to_ms(data_bytes: u64, spec: &SampleSpec) -> u64 {
  let frames = data_bytes / spec.block_align() as u64;
  frames.saturating_mul(1000) / spec.rate as u64
}

#[derive(Clone)]
struct FrameSamples {
  frame: GateFrame,
  samples: Vec<f32>,
}

struct SpeakerCluster {
  label: String,
  prototypes: Vec<Vec<f32>>,
  /// Running sum and count of every confidently assigned unit embedding, including
  /// matches after `prototypes` hits its cap. Identity queries use the normalized
  /// centroid, so the last-4 slice can never freeze on early evidence.
  centroid_sum: Vec<f64>,
  centroid_count: u64,
}

impl SpeakerCluster {
  fn new(label: String, prototypes: Vec<Vec<f32>>) -> Self {
    let dim = prototypes.first().map_or(0, Vec::len);
    let mut centroid_sum = vec![0.0f64; dim];
    let mut centroid_count = 0u64;
    for prototype in &prototypes {
      if prototype.len() != dim {
        continue;
      }
      for (sum, value) in centroid_sum.iter_mut().zip(prototype) {
        *sum += f64::from(*value);
      }
      centroid_count += 1;
    }
    Self {
      label,
      prototypes,
      centroid_sum,
      centroid_count,
    }
  }

  fn add_centroid_sample(&mut self, embedding: &[f32]) {
    if self.centroid_sum.len() != embedding.len() {
      return;
    }
    for (sum, value) in self.centroid_sum.iter_mut().zip(embedding) {
      *sum += f64::from(*value);
    }
    self.centroid_count += 1;
  }

  /// Unit-normalized mean of the cluster's confidently assigned embeddings.
  fn centroid(&self) -> Option<Vec<f32>> {
    if self.centroid_count == 0 || self.centroid_sum.is_empty() {
      return None;
    }
    let norm = self
      .centroid_sum
      .iter()
      .map(|value| value * value)
      .sum::<f64>()
      .sqrt();
    if !norm.is_finite() || norm <= 1e-9 {
      return None;
    }
    Some(
      self
        .centroid_sum
        .iter()
        .map(|value| (*value / norm) as f32)
        .collect(),
    )
  }
}

struct PendingSpeaker {
  prototypes: Vec<Vec<f32>>,
  duration_ms: u64,
  islands: usize,
}

#[derive(Debug, Clone)]
pub enum DiarEvent {
  Frame(GateFrame),
  SegmentClosed,
  /// The track's last forwarded frame: stop flag, stream error, or channel close.
  /// Distinct from `SegmentClosed`, which the VAD gate emits whenever one speech
  /// segment ends mid-session.
  SessionEnd,
}

/// Why a published intervention line ended. Carried on every `FinalizedTurn` and
/// mirrored into `transcript.jsonl`, so a turn split by rotation or a segment close is
/// never mistaken for a real speaker change. Serialized snake_case.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SplitReason {
  /// A differently labelled speech island opened a new turn.
  SpeakerChange,
  /// The same label returned after a gap longer than `merge_gap_ms`. Only reachable with
  /// a non-default `merge_gap_ms` below the VAD silence window: with the shipped
  /// defaults (`MERGE_GAP_MS` 1000 ms > `VadConfig::default().silence_ms` 700 ms) the
  /// gate closes the segment before a gap that large can be forwarded in-segment.
  Pause,
  /// Intervention rotation at `MAX_INTERVENTION_MS` / `MAX_INTERVENTION_BYTES`.
  Rotation,
  /// The VAD gate closed the speech segment.
  SegmentClose,
  /// The track stream ended (stop, stream error, or diarizer channel close).
  SessionEnd,
  /// Catch-all so this binary still reads a `split_reason` value written by a newer
  /// binary. Lossy if re-serialized; transcript lines are append-only and never rewritten.
  #[serde(other)]
  Unknown,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvaluatedTurn {
  pub speaker: String,
  pub start_ms: u64,
  pub duration_ms: u64,
  pub confidence: Option<f64>,
  pub uncertain: bool,
}

struct ActiveTurn {
  label: String,
  confidence: Option<f64>,
  uncertain: bool,
  writer: Option<WavChunkWriter>,
  manifest_index: Option<usize>,
  /// Intervention sequence this turn's WAV filename was built from (per track).
  turn_seq: u64,
  /// VAD segment this turn belongs to (per track, starts at 1).
  segment_seq: u64,
  /// Post-pad timeline gap to the previous finalized turn on this track (0 for the
  /// first turn and for contiguous files, including rotation).
  gap_before_ms: u64,
  start_ms: u64,
  /// Index one past the last frame written into this turn, so the next turn's
  /// `gap_before_ms` is exact in frame units and cannot pick up a rounding millisecond.
  end_frame_index: u64,
  data_bytes: u64,
  /// Manifest-relative intervention path, published with the finalized-turn event.
  file: String,
  /// On-disk path; `None` only in dry-run mode, which writes no WAV.
  path: Option<PathBuf>,
}

/// Publisher for finalized turns. `publish` must never block: the diarizer thread
/// produces turns for the whole session and parking on a slow ASR worker would stall
/// intervention writing. Overflow policy (drop + count + report) lives in the sink.
pub trait TurnSink: Send + Sync {
  fn publish(&self, turn: &FinalizedTurn);
}

/// One finalized intervention WAV, published to the transcript worker.
///
/// Carries the file path and metadata only, never PCM: the ASR worker reads the finished
/// WAV from disk, so the diarizer never blocks on inference and the queue stays
/// byte-cheap. `path` is `None` only for dry-run splitters, which write no WAV.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FinalizedTurn {
  pub file: String,
  pub path: Option<PathBuf>,
  pub track_index: usize,
  pub speaker: String,
  pub start_ms: u64,
  pub duration_ms: u64,
  pub data_bytes: u64,
  pub confidence: Option<f64>,
  pub uncertain: bool,
  pub matched_id: Option<String>,
  pub matched_name: Option<String>,
  pub matched_score: Option<f32>,
  /// Top enrolled-store candidates for this turn's local label (including rejected or
  /// ambiguous matches), persisted by the transcript worker for the speaker panel.
  #[serde(default)]
  pub candidates: Vec<SpeakerCandidate>,
  /// Provenance: which intervention file this is on its track, which VAD segment it
  /// belongs to, the post-pad gap to the previous finalized turn on the same track, and
  /// why this line ended. See `SplitReason`.
  pub turn_seq: u64,
  pub segment_seq: u64,
  pub gap_before_ms: u64,
  pub split_reason: SplitReason,
}

pub struct LiveSplitter {
  spec: SampleSpec,
  frame_ms: u32,
  frame_samples: u64,
  config: DiarizationConfig,
  embedder: Arc<dyn SpeakerEmbedder>,
  manifest: Option<Arc<ManifestStore>>,
  track_index: usize,
  track_id: String,
  track_dir: PathBuf,
  shared: Option<Arc<TrackShared>>,
  turn_sink: Option<Arc<dyn TurnSink>>,
  speaker_store: Option<Arc<SpeakerStore>>,
  completed_turns: Vec<EvaluatedTurn>,
  clusters: Vec<SpeakerCluster>,
  pending_speakers: Vec<PendingSpeaker>,
  current_turn: Option<ActiveTurn>,
  island: Vec<FrameSamples>,
  island_speech_frames: usize,
  island_bytes: usize,
  trailing_non_speech: Vec<FrameSamples>,
  gap_before_island: VecDeque<FrameSamples>,
  gap_buffer: VecDeque<FrameSamples>,
  next_turn_number: u64,
  next_segment_seq: u64,
  session_ended: bool,
  /// Frame index one past the last frame of the most recently finalized turn on this
  /// track (the saved intervention's end boundary), so `gap_before_ms` is post-pad and
  /// exact in frame units. Survives segment closes.
  last_finalized_end_frame: Option<u64>,
}

impl LiveSplitter {
  #[allow(clippy::too_many_arguments)]
  pub fn new(
    spec: SampleSpec,
    frame_ms: u32,
    embedder: Arc<dyn SpeakerEmbedder>,
    manifest: Arc<ManifestStore>,
    track_index: usize,
    track_id: String,
    shared: Arc<TrackShared>,
    config: DiarizationConfig,
  ) -> Self {
    let track_dir = manifest.dir().join(&track_id);
    let mut splitter = Self::with_parts(
      spec,
      frame_ms,
      embedder,
      Some(manifest),
      track_index,
      track_id,
      track_dir,
      Some(shared),
      config,
    );
    splitter.completed_turns = Vec::new();
    splitter
  }

  pub fn new_dry_run(
    spec: SampleSpec,
    frame_ms: u32,
    embedder: Arc<dyn SpeakerEmbedder>,
    config: DiarizationConfig,
  ) -> Self {
    let mut splitter = Self::with_parts(
      spec,
      frame_ms,
      embedder,
      None,
      0,
      String::new(),
      PathBuf::new(),
      None,
      config,
    );
    splitter.completed_turns = Vec::new();
    splitter
  }

  #[allow(clippy::too_many_arguments)]
  fn with_parts(
    spec: SampleSpec,
    frame_ms: u32,
    embedder: Arc<dyn SpeakerEmbedder>,
    manifest: Option<Arc<ManifestStore>>,
    track_index: usize,
    track_id: String,
    track_dir: PathBuf,
    shared: Option<Arc<TrackShared>>,
    config: DiarizationConfig,
  ) -> Self {
    let frame_samples = spec.frames_for_ms(frame_ms).max(1);
    Self {
      spec,
      frame_ms,
      frame_samples,
      config,
      embedder,
      manifest,
      track_index,
      track_id,
      track_dir,
      shared,
      turn_sink: None,
      speaker_store: None,
      completed_turns: Vec::new(),
      clusters: Vec::new(),
      pending_speakers: Vec::new(),
      current_turn: None,
      island: Vec::new(),
      island_speech_frames: 0,
      island_bytes: 0,
      trailing_non_speech: Vec::new(),
      gap_before_island: VecDeque::new(),
      gap_buffer: VecDeque::new(),
      next_turn_number: 1,
      next_segment_seq: 1,
      session_ended: false,
      last_finalized_end_frame: None,
    }
  }

  pub fn completed_turns(&self) -> &[EvaluatedTurn] {
    &self.completed_turns
  }

  /// Publishes every finalized turn to `sink`; the sink must be non-blocking.
  #[must_use]
  pub fn with_turn_sink(mut self, sink: Arc<dyn TurnSink>) -> Self {
    self.turn_sink = Some(sink);
    self
  }

  /// Enables enrolled-speaker naming of published turns (read-only store).
  #[must_use]
  pub fn with_speaker_store(mut self, store: Arc<SpeakerStore>) -> Self {
    self.speaker_store = Some(store);
    self
  }

  /// True when the TUI wrote a manual override for this track/label: automatic
  /// identification must stop attempting to match that label while the override exists.
  fn manual_override_active(&self, label: &str) -> bool {
    let Some(manifest) = self.manifest.as_ref() else {
      return false;
    };
    SessionSpeakers::load_for_session(manifest.dir())
      .map(|map| map.entry(&self.track_id, label).is_some())
      .unwrap_or(false)
  }

  /// Enrolled-profile match and ranked candidates for one local label from the
  /// cluster's rolling centroid. Runs on the diarizer thread, so the transcript worker
  /// never re-embeds or re-compares. A manual override skips the attempt entirely so
  /// manually mapped labels are not repeatedly matched against the enrolled store.
  fn identity_evidence(&self, label: &str) -> (Option<SpeakerMatch>, Vec<SpeakerCandidate>) {
    let Some(store) = self.speaker_store.as_ref() else {
      return (None, Vec::new());
    };
    if self.manual_override_active(label) {
      return (None, Vec::new());
    }
    let Some(cluster) = self.clusters.iter().find(|cluster| cluster.label == label) else {
      return (None, Vec::new());
    };
    let Some(centroid) = cluster.centroid() else {
      return (None, Vec::new());
    };
    store.match_and_candidates(std::slice::from_ref(&centroid), MAX_IDENTITY_CANDIDATES)
  }

  fn set_problem(&self, message: impl Into<String>) {
    if let Some(shared) = &self.shared {
      shared.set_problem(message);
    }
  }

  fn pause_split_frames(&self) -> usize {
    frames_for_ms(self.config.pause_split_ms, self.frame_ms)
  }

  fn min_turn_frames(&self) -> usize {
    frames_for_ms(self.config.min_turn_ms, self.frame_ms)
  }

  fn pad_frames(&self) -> usize {
    ((self.config.pad_ms + self.frame_ms as u64 / 2) / self.frame_ms as u64) as usize
  }

  fn max_island_frames(&self) -> usize {
    frames_for_ms(self.config.max_island_ms, self.frame_ms)
  }

  fn max_gap_frames(&self) -> usize {
    frames_for_ms(self.config.merge_gap_ms, self.frame_ms) + self.pad_frames() * 2 + 4
  }

  fn frame_to_samples16k(&self, frame: &GateFrame) -> Result<Vec<f32>> {
    let samples = resample_frame_16k_mono(self.spec, self.frame_ms, &frame.data)?;
    Ok(samples.into_iter().map(|s| s as f32 / 32_768.0).collect())
  }

  pub fn push_frame(&mut self, frame: GateFrame) -> Result<()> {
    let samples = self.frame_to_samples16k(&frame)?;
    let entry = FrameSamples { frame, samples };
    if entry.frame.is_speech {
      if self.island.is_empty() {
        self.gap_before_island = std::mem::take(&mut self.gap_buffer);
        self.island.clear();
        self.island_bytes = 0;
        self.island_speech_frames = 1;
      } else {
        if !self.trailing_non_speech.is_empty() {
          let trailing = std::mem::take(&mut self.trailing_non_speech);
          for buffered in trailing {
            self.island_bytes += buffered.frame.data.len();
            self.island.push(buffered);
          }
        }
        self.island_speech_frames += 1;
      }
      self.island_bytes += entry.frame.data.len();
      self.island.push(entry);
      if self.island.len() >= self.max_island_frames()
        || self.island_bytes >= self.config.max_island_bytes
      {
        self.flush_island_block()?;
      }
    } else if !self.island.is_empty() {
      self.trailing_non_speech.push(entry);
      if self.trailing_non_speech.len() >= self.pause_split_frames() {
        self.finish_island_from_pause()?;
      }
    } else {
      self.gap_buffer.push_back(entry);
      let max_gap = self.max_gap_frames();
      while self.gap_buffer.len() > max_gap {
        self.gap_buffer.pop_front();
      }
    }
    Ok(())
  }

  fn finish_island_from_pause(&mut self) -> Result<()> {
    let trailing = std::mem::take(&mut self.trailing_non_speech);
    let island = std::mem::take(&mut self.island);
    self.island_bytes = 0;
    let speech_frames = std::mem::take(&mut self.island_speech_frames);
    let gap_before = std::mem::take(&mut self.gap_before_island);
    let result = self.process_island(island, speech_frames, gap_before);
    self.gap_buffer = trailing.into();
    result
  }

  fn flush_island_block(&mut self) -> Result<()> {
    let island = std::mem::take(&mut self.island);
    self.island_bytes = 0;
    let speech_frames = std::mem::take(&mut self.island_speech_frames);
    let gap_before = std::mem::take(&mut self.gap_before_island);
    self.trailing_non_speech.clear();
    self.process_island(island, speech_frames, gap_before)
  }

  pub fn end_segment(&mut self) -> Result<()> {
    self.close_segment(SplitReason::SegmentClose)
  }

  /// Final flush of the whole track stream. Stamps `session_end` on whatever turn is
  /// still open, so a recording that ends mid-utterance is distinguishable from one the
  /// VAD gate closed. Idempotent: the diarizer thread reaches it from the `SessionEnd`
  /// event and again from the channel-close fallback, and a second call with no open
  /// turn stamps nothing.
  pub fn end_session(&mut self) -> Result<()> {
    if self.session_ended {
      return Ok(());
    }
    self.session_ended = true;
    self.close_segment(SplitReason::SessionEnd)
  }

  fn close_segment(&mut self, reason: SplitReason) -> Result<()> {
    if !self.island.is_empty() {
      let trailing = std::mem::take(&mut self.trailing_non_speech);
      let island = std::mem::take(&mut self.island);
      self.island_bytes = 0;
      let speech_frames = std::mem::take(&mut self.island_speech_frames);
      let gap_before = std::mem::take(&mut self.gap_before_island);
      let result = self.process_island(island, speech_frames, gap_before);
      self.gap_buffer = trailing.into();
      result?;
    }
    let pad = self.pad_frames();
    let trailing_pad: Vec<GateFrame> = self
      .gap_buffer
      .iter()
      .take(pad)
      .map(|entry| entry.frame.clone())
      .collect();
    self.finalize_current_turn(trailing_pad, reason)?;
    self.gap_buffer.clear();
    self.trailing_non_speech.clear();
    self.gap_before_island.clear();
    self.island.clear();
    self.island_speech_frames = 0;
    // Counted even when the segment produced no turn: a jump in `segment_seq` therefore
    // means a closed segment, not necessarily a published line.
    self.next_segment_seq += 1;
    Ok(())
  }

  fn fallback_assignment(
    &self,
    best_index: Option<usize>,
    best_score: f32,
  ) -> (String, Option<f64>, bool) {
    if let Some(index) = best_index
      && best_score >= self.config.short_assign_floor
    {
      return (
        self.clusters[index].label.clone(),
        Some(best_score as f64),
        true,
      );
    }
    ("U".to_string(), None, true)
  }

  /// Promotion progress on a 0..=1000 scale: how close a candidate is to
  /// satisfying *both* minting gates. Minting requires `min_new_speaker_islands`
  /// *and* `min_new_speaker_ms`, so progress is the smaller of the two ratios:
  /// a candidate that only oversatisfies one gate is no closer to promotion.
  fn pending_progress(islands: usize, duration_ms: u64, min_islands: usize, min_ms: u64) -> u64 {
    let islands = ((islands as u64).saturating_mul(1000) / min_islands.max(1) as u64).min(1000);
    let speech = (duration_ms.saturating_mul(1000) / min_ms.max(1)).min(1000);
    islands.min(speech)
  }

  /// True when the existing roster already covers `candidate` at `threshold_id`.
  /// Clusters gain prototypes over time, so a candidate that was unmatched when
  /// it was created can become redundant later; promoting it would mint a
  /// duplicate label for a speaker that is already tracked.
  fn roster_covers(clusters: &[SpeakerCluster], candidate: &[Vec<f32>], threshold: f32) -> bool {
    clusters.iter().any(|cluster| {
      cluster.prototypes.iter().any(|prototype| {
        candidate
          .iter()
          .any(|item| cosine(prototype, item) >= threshold)
      })
    })
  }

  /// Consume pending candidates whose evidence the roster already covers (see
  /// `roster_covers`) or that confidently match (`>= threshold_id`) the cluster
  /// being minted, folding their prototypes into the new cluster while prototype
  /// slots remain. The prototypes that proved the match fold first so a consumed
  /// candidate stays represented. A matching candidate whose evidence cannot fit
  /// is kept pending instead of deleted outright; the next mint prunes it against
  /// the roster, so it still cannot mint a duplicate. Uncertain-band candidates
  /// may be distinct speakers and stay pending.
  fn consume_pending_for_mint(&mut self, prototypes: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let threshold = self.config.threshold_id;
    let max_prototypes = self.config.max_prototypes;
    let mut extra: Vec<Vec<f32>> = Vec::new();
    self.pending_speakers.retain(|pending| {
      if Self::roster_covers(&self.clusters, &pending.prototypes, threshold) {
        return false;
      }
      let mut anchors: Vec<&Vec<f32>> = Vec::new();
      let mut rest: Vec<&Vec<f32>> = Vec::new();
      for candidate in &pending.prototypes {
        if prototypes
          .iter()
          .any(|prototype| cosine(prototype, candidate) >= threshold)
        {
          anchors.push(candidate);
        } else {
          rest.push(candidate);
        }
      }
      if anchors.is_empty() {
        return true;
      }
      let slots = max_prototypes.saturating_sub(prototypes.len() + extra.len());
      let folded = slots.min(anchors.len() + rest.len());
      extra.extend(anchors.into_iter().chain(rest).take(folded).cloned());
      // Consumed once its evidence landed; kept when no slot was available.
      folded == 0
    });
    extra
  }

  fn push_pending(&mut self, pending: PendingSpeaker) {
    if self.config.max_pending_speakers == 0 {
      return;
    }
    if self.pending_speakers.len() < self.config.max_pending_speakers {
      self.pending_speakers.push(pending);
      return;
    }
    // A full pool keeps the candidates closest to promotion: replace only its
    // weakest member, and only when the incoming candidate is strictly closer to
    // promotion than it. A tie (or a weaker newcomer) keeps the pooled candidate
    // instead of churning: its next matching island re-enters the pool, and the
    // audio itself always lives in the raw chunks.
    let min_islands = self.config.min_new_speaker_islands;
    let min_ms = self.config.min_new_speaker_ms;
    let incoming =
      Self::pending_progress(pending.islands, pending.duration_ms, min_islands, min_ms);
    let weakest = self
      .pending_speakers
      .iter()
      .enumerate()
      .map(|(index, item)| {
        (
          index,
          Self::pending_progress(item.islands, item.duration_ms, min_islands, min_ms),
        )
      })
      .min_by_key(|(_, progress)| *progress);
    if let Some((index, weakest)) = weakest
      && incoming > weakest
    {
      self.pending_speakers[index] = pending;
    }
  }

  fn mint_cluster(&mut self, mut prototypes: Vec<Vec<f32>>) -> Option<String> {
    if self.clusters.len() >= self.config.max_speakers {
      return None;
    }
    if prototypes.is_empty() {
      return None;
    }
    let extra = self.consume_pending_for_mint(&prototypes);
    prototypes.extend(extra);
    if prototypes.len() > self.config.max_prototypes {
      prototypes.truncate(self.config.max_prototypes);
    }
    let label = format!("S{}", self.clusters.len() + 1);
    self
      .clusters
      .push(SpeakerCluster::new(label.clone(), prototypes));
    Some(label)
  }

  fn assign_speaker(
    &mut self,
    embedding: Vec<f32>,
    speech_duration_ms: u64,
  ) -> (String, Option<f64>, bool) {
    let embedding = match normalize_embedding(embedding) {
      Ok(embedding) => embedding,
      Err(_) => return ("U".to_string(), None, true),
    };
    let mut best_score = -2.0f32;
    let mut best_index = None;
    if !self.clusters.is_empty() && self.clusters[0].prototypes[0].len() != embedding.len() {
      return ("U".to_string(), None, true);
    }
    for (index, cluster) in self.clusters.iter().enumerate() {
      for prototype in &cluster.prototypes {
        let score = cosine(&embedding, prototype);
        if score > best_score {
          best_score = score;
          best_index = Some(index);
        }
      }
    }
    if self.clusters.is_empty() {
      let label = self.mint_cluster(vec![embedding]);
      return match label {
        Some(label) => (label, None, false),
        None => ("U".to_string(), None, true),
      };
    }
    if let Some(index) = best_index
      && best_score >= self.config.threshold_id
    {
      let label = self.clusters[index].label.clone();
      // Identity evidence rolls forward even after the prototype cap is reached.
      self.clusters[index].add_centroid_sample(&embedding);
      if self.clusters[index].prototypes.len() < self.config.max_prototypes && best_score < 0.95 {
        self.clusters[index].prototypes.push(embedding);
      }
      return (label, Some(best_score as f64), false);
    }
    if let Some(index) = best_index
      && best_score >= self.config.threshold_new
    {
      let label = self.clusters[index].label.clone();
      return (label, Some(best_score as f64), true);
    }

    // Unmatched island: require either a very long single island or repeated
    // mutually-similar unknown islands before minting a new speaker cluster.
    // `mint_cluster` consumes matching pending candidates to avoid duplicates.
    if self.config.single_island_mint_ms > 0
      && speech_duration_ms >= self.config.single_island_mint_ms
    {
      if let Some(label) = self.mint_cluster(vec![embedding]) {
        return (label, None, false);
      }
      return self.fallback_assignment(best_index, best_score);
    }

    let mut pending_match = None;
    let mut pending_best = -2.0f32;
    for (index, pending) in self.pending_speakers.iter().enumerate() {
      for prototype in &pending.prototypes {
        let score = cosine(&embedding, prototype);
        if score > pending_best {
          pending_best = score;
          pending_match = Some(index);
        }
      }
    }
    if let Some(index) = pending_match
      && pending_best >= self.config.pending_match_threshold
    {
      let pending = &mut self.pending_speakers[index];
      pending.duration_ms = pending.duration_ms.saturating_add(speech_duration_ms);
      pending.islands = pending.islands.saturating_add(1);
      if pending.prototypes.len() < self.config.max_prototypes {
        pending.prototypes.push(embedding);
      }
      let ready = pending.islands >= self.config.min_new_speaker_islands
        && pending.duration_ms >= self.config.min_new_speaker_ms;
      if ready {
        // The candidate predates cluster drift: drop it once the roster covers
        // it instead of minting a duplicate label for a tracked speaker.
        if Self::roster_covers(
          &self.clusters,
          &self.pending_speakers[index].prototypes,
          self.config.threshold_id,
        ) {
          self.pending_speakers.remove(index);
          return self.fallback_assignment(best_index, best_score);
        }
        let pending = self.pending_speakers.remove(index);
        if let Some(label) = self.mint_cluster(pending.prototypes) {
          return (label, None, false);
        }
      }
      return self.fallback_assignment(best_index, best_score);
    }

    let pending = PendingSpeaker {
      prototypes: vec![embedding],
      duration_ms: speech_duration_ms,
      islands: 1,
    };
    let ready = pending.islands >= self.config.min_new_speaker_islands
      && pending.duration_ms >= self.config.min_new_speaker_ms;
    if ready {
      if let Some(label) = self.mint_cluster(pending.prototypes) {
        return (label, None, false);
      }
      return self.fallback_assignment(best_index, best_score);
    }
    self.push_pending(pending);
    self.fallback_assignment(best_index, best_score)
  }

  fn process_island(
    &mut self,
    island: Vec<FrameSamples>,
    speech_frames: usize,
    gap_before: VecDeque<FrameSamples>,
  ) -> Result<()> {
    if island.is_empty() {
      return Ok(());
    }
    if speech_frames < self.min_turn_frames() {
      return Ok(());
    }

    let samples: Vec<f32> = island
      .iter()
      .flat_map(|frame| frame.samples.iter().copied())
      .collect();
    let speech_duration_ms = speech_frames as u64 * self.frame_ms as u64;
    let (label, confidence, uncertain) = match self.embedder.embed(&samples) {
      Ok(embedding) => self.assign_speaker(embedding, speech_duration_ms),
      Err(error) => {
        self.set_problem(format!("live splitting embedding failed: {error:#}"));
        ("U".to_string(), None, true)
      }
    };

    let gap_duration_ms = gap_before.len() as u64 * self.frame_ms as u64;
    let can_merge = self
      .current_turn
      .as_ref()
      .is_some_and(|turn| turn.label == label)
      && gap_duration_ms <= self.config.merge_gap_ms;
    if can_merge {
      let mut frames: Vec<GateFrame> = gap_before
        .into_iter()
        .map(|entry| entry.frame)
        .chain(island.into_iter().map(|entry| entry.frame))
        .collect();
      while !frames.is_empty() {
        self.write_turn_frames(&mut frames)?;
      }
      return Ok(());
    }

    let gap: Vec<FrameSamples> = gap_before.into_iter().collect();
    // Reaching this with the same label means the gap exceeded `merge_gap_ms`, i.e. a
    // pause rather than a speaker change; either way the open line ends here.
    let reason = if self
      .current_turn
      .as_ref()
      .is_some_and(|turn| turn.label == label)
    {
      SplitReason::Pause
    } else {
      SplitReason::SpeakerChange
    };
    let pad = self.pad_frames();
    let trailing_n = pad.min(gap.len());
    let remaining = gap.len() - trailing_n;
    let leading_n = pad.min(remaining);
    let leading_start = gap.len() - leading_n;
    let trailing_pad: Vec<GateFrame> = gap[..trailing_n]
      .iter()
      .map(|entry| entry.frame.clone())
      .collect();
    let leading_pad: Vec<GateFrame> = gap[leading_start..]
      .iter()
      .map(|entry| entry.frame.clone())
      .collect();

    self.finalize_current_turn(trailing_pad, reason)?;
    let mut frames: Vec<GateFrame> = leading_pad
      .into_iter()
      .chain(island.into_iter().map(|entry| entry.frame))
      .collect();
    self.start_turn(label, confidence, uncertain, &mut frames)?;
    Ok(())
  }

  fn start_turn(
    &mut self,
    label: String,
    confidence: Option<f64>,
    uncertain: bool,
    frames: &mut Vec<GateFrame>,
  ) -> Result<()> {
    if frames.is_empty() {
      return Ok(());
    }
    let first_index = frames[0].index;
    let start_ms = frames_to_ms(first_index, self.frame_samples, self.spec.rate);
    let gap_before_ms = self.last_finalized_end_frame.map_or(0, |end_frame| {
      frames_to_ms(
        first_index.saturating_sub(end_frame),
        self.frame_samples,
        self.spec.rate,
      )
    });
    let turn_seq = self.next_turn_number;
    let dry_run = self.manifest.is_none();
    let filename = format!(
      "{:06}_{}_{:09}ms.wav",
      self.next_turn_number, label, start_ms
    );
    let (writer, manifest_index, file, path) = if dry_run {
      (None, None, filename.clone(), None)
    } else {
      let relative = format!("{}/interventions/{}", self.track_id, filename);
      let directory = self.track_dir.join("interventions");
      std::fs::create_dir_all(&directory)
        .with_context(|| format!("create interventions directory {}", directory.display()))?;
      let path = directory.join(&filename);
      let writer = WavChunkWriter::create(&path, self.spec)?;
      let manifest = self
        .manifest
        .as_ref()
        .expect("manifest present in non-dry mode");
      let manifest_index = match manifest.add_intervention(
        self.track_index,
        InterventionManifest {
          file: relative.clone(),
          speaker: label.clone(),
          start_ms,
          duration_ms: None,
          data_bytes: 0,
          finalized: false,
          confidence,
          uncertain,
        },
      ) {
        Ok(index) => Some(index),
        Err(error) => {
          self.set_problem(format!("manifest update failed: {error:#}"));
          None
        }
      };
      (Some(writer), manifest_index, relative, Some(path))
    };
    self.next_turn_number += 1;
    if let Some(shared) = &self.shared {
      shared.intervention_opened();
    }
    self.current_turn = Some(ActiveTurn {
      label,
      confidence,
      uncertain,
      writer,
      manifest_index,
      turn_seq,
      segment_seq: self.next_segment_seq,
      gap_before_ms,
      start_ms,
      end_frame_index: first_index,
      data_bytes: 0,
      file,
      path,
    });
    self.write_turn_frames(frames)
  }

  fn write_turn_frames(&mut self, frames: &mut Vec<GateFrame>) -> Result<()> {
    while let Some(frame) = frames.first() {
      let should_rotate = match self.current_turn.as_ref() {
        Some(turn) => {
          let next_bytes = turn.data_bytes + frame.data.len() as u64;
          bytes_to_ms(next_bytes, &self.spec) > self.config.max_intervention_ms
            || next_bytes > self.config.max_intervention_bytes
        }
        None => bail!("intervention write without active turn"),
      };
      if should_rotate {
        let old = self.current_turn.take().expect("turn exists");
        let label = old.label.clone();
        let confidence = old.confidence;
        let uncertain = old.uncertain;
        self.finish_turn_writer(old, SplitReason::Rotation)?;
        let mut first = vec![frames.remove(0)];
        self.start_turn(label, confidence, uncertain, &mut first)?;
        continue;
      }
      let frame = frames.remove(0);
      self.write_frame_to_turn(frame)?;
    }
    Ok(())
  }

  fn write_frame_to_turn(&mut self, frame: GateFrame) -> Result<()> {
    let turn = self
      .current_turn
      .as_mut()
      .ok_or_else(|| anyhow!("intervention frame without active turn"))?;
    if let Some(writer) = turn.writer.as_mut() {
      writer.write_pcm(&frame.data)?;
    }
    turn.data_bytes += frame.data.len() as u64;
    turn.end_frame_index = frame.index.saturating_add(1);
    Ok(())
  }

  fn finish_turn_writer(&mut self, turn: ActiveTurn, reason: SplitReason) -> Result<()> {
    let label = turn.label.clone();
    let data_bytes = match turn.writer {
      Some(writer) => writer.finish()?,
      None => turn.data_bytes,
    };
    let duration_ms = bytes_to_ms(data_bytes, &self.spec);
    // The reference for the next turn's `gap_before_ms`: the saved intervention's end
    // boundary in frame units, so it is post-pad and contiguous files stay exactly 0
    // even when the byte-derived duration rounds down by a millisecond.
    self.last_finalized_end_frame = Some(turn.end_frame_index);
    if let Some(manifest) = &self.manifest
      && let Some(index) = turn.manifest_index
      && let Err(error) =
        manifest.finish_intervention(self.track_index, index, duration_ms, data_bytes)
    {
      self.set_problem(format!("manifest update failed: {error:#}"));
    }
    if self.manifest.is_none() {
      self.completed_turns.push(EvaluatedTurn {
        speaker: label.clone(),
        start_ms: turn.start_ms,
        duration_ms,
        confidence: turn.confidence,
        uncertain: turn.uncertain,
      });
    }
    // Published on both the production (manifest-backed) path and the dry-run test
    // path: a transcript worker attached to a real session must receive turns even
    // though only the dry-run path keeps `completed_turns`.
    if let Some(sink) = &self.turn_sink {
      let (identity, candidates) = self.identity_evidence(&label);
      let event = FinalizedTurn {
        file: turn.file.clone(),
        path: turn.path.clone(),
        track_index: self.track_index,
        speaker: label.clone(),
        start_ms: turn.start_ms,
        duration_ms,
        data_bytes,
        confidence: turn.confidence,
        uncertain: turn.uncertain,
        matched_id: identity.as_ref().map(|matched| matched.profile_id.clone()),
        matched_name: identity.as_ref().and_then(|matched| matched.name.clone()),
        matched_score: identity.as_ref().map(|matched| matched.score),
        candidates,
        turn_seq: turn.turn_seq,
        segment_seq: turn.segment_seq,
        gap_before_ms: turn.gap_before_ms,
        split_reason: reason,
      };
      sink.publish(&event);
    }
    if let Some(shared) = &self.shared {
      shared.intervention_finished();
    }
    Ok(())
  }

  fn finalize_current_turn(
    &mut self,
    trailing_pad: Vec<GateFrame>,
    reason: SplitReason,
  ) -> Result<()> {
    if self.current_turn.is_none() {
      return Ok(());
    }
    if !trailing_pad.is_empty() {
      let mut frames = trailing_pad;
      self.write_turn_frames(&mut frames)?;
    }
    if let Some(turn) = self.current_turn.take() {
      self.finish_turn_writer(turn, reason)?;
    }
    Ok(())
  }
}

impl Drop for LiveSplitter {
  fn drop(&mut self) {
    if !std::thread::panicking() {
      let _ = self.end_segment();
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::pulse::{Device, DeviceKind, SampleFormat, SampleSpec};
  use crate::session::ManifestStore;
  use crate::vad::VadConfig;
  use chrono::{Local, TimeZone};
  use std::fs;
  use std::sync::atomic::{AtomicU64, Ordering};
  use std::sync::mpsc::SyncSender;

  static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

  fn temp_root(tag: &str) -> PathBuf {
    let n = NEXT_TEMP.fetch_add(1, Ordering::SeqCst);
    let path = std::env::temp_dir().join(format!(
      "dnotetaker-diar-{}-{}-{}",
      std::process::id(),
      tag,
      n
    ));
    let _ = fs::remove_dir_all(&path);
    fs::create_dir_all(&path).unwrap();
    path
  }

  fn test_config() -> DiarizationConfig {
    DiarizationConfig {
      min_new_speaker_ms: 300,
      min_new_speaker_islands: 1,
      single_island_mint_ms: 0,
      ..DiarizationConfig::default()
    }
  }

  fn spec() -> SampleSpec {
    SampleSpec {
      format: SampleFormat::S16Le,
      channels: 1,
      rate: 16_000,
    }
  }

  fn manifest_for(root: &Path) -> (Arc<ManifestStore>, String) {
    let device = Device {
      name: "mic".to_string(),
      description: "Mic".to_string(),
      kind: DeviceKind::Input,
      sample_spec: Some(spec()),
      raw_sample_spec: "s16le 1ch 16000Hz".to_string(),
      is_virtual_sink: false,
    };
    let started = Local
      .with_ymd_and_hms(2026, 12, 31, 14, 5, 9)
      .single()
      .unwrap();
    let store = ManifestStore::create(root, &[device], started, &VadConfig::default()).unwrap();
    let track_id = store.snapshot().tracks[0].id.clone();
    (Arc::new(store), track_id)
  }

  struct BucketEmbedder;
  impl SpeakerEmbedder for BucketEmbedder {
    fn dim(&self) -> usize {
      3
    }
    fn embed(&self, samples_16k: &[f32]) -> Result<Vec<f32>> {
      let mean = samples_16k.iter().sum::<f32>() / samples_16k.len() as f32;
      let bucket = if mean > 0.4 {
        0
      } else if mean > 0.2 {
        1
      } else {
        2
      };
      let mut v = vec![0.0; 3];
      v[bucket] = 1.0;
      Ok(v)
    }
  }

  struct FailingEmbedder;
  impl SpeakerEmbedder for FailingEmbedder {
    fn dim(&self) -> usize {
      3
    }
    fn embed(&self, _samples_16k: &[f32]) -> Result<Vec<f32>> {
      bail!("synthetic embedder failure")
    }
  }

  struct SequenceEmbedder {
    vectors: Mutex<Vec<Vec<f32>>>,
  }
  impl SpeakerEmbedder for SequenceEmbedder {
    fn dim(&self) -> usize {
      3
    }
    fn embed(&self, _samples_16k: &[f32]) -> Result<Vec<f32>> {
      let mut vectors = self.vectors.lock().unwrap();
      if vectors.is_empty() {
        bail!("no more vectors");
      }
      Ok(vectors.remove(0))
    }
  }

  fn frame(index: u64, amplitude: f32, is_speech: bool) -> GateFrame {
    let sample = (amplitude.clamp(-1.0, 1.0) * 32_767.0) as i16;
    let mut data = Vec::with_capacity(640);
    for _ in 0..320 {
      data.extend_from_slice(&sample.to_le_bytes());
    }
    GateFrame {
      index,
      data,
      is_speech,
    }
  }

  #[test]
  fn splits_three_speakers_merges_same_speaker_gap_and_writes_manifest() {
    let root = temp_root("three");
    let (manifest, track_id) = manifest_for(&root);
    let shared = Arc::new(TrackShared::new());
    let config = test_config();
    let mut splitter = LiveSplitter::new(
      spec(),
      20,
      Arc::new(BucketEmbedder),
      manifest.clone(),
      0,
      track_id.clone(),
      shared.clone(),
      config,
    );
    let mut index = 0u64;
    for _ in 0..10 {
      splitter.push_frame(frame(index, 0.0, false)).unwrap();
      index += 1;
    }
    for _ in 0..20 {
      splitter.push_frame(frame(index, 0.6, true)).unwrap();
      index += 1;
    }
    for _ in 0..10 {
      splitter.push_frame(frame(index, 0.0, false)).unwrap();
      index += 1;
    }
    for _ in 0..20 {
      splitter.push_frame(frame(index, 0.3, true)).unwrap();
      index += 1;
    }
    for _ in 0..15 {
      splitter.push_frame(frame(index, 0.0, false)).unwrap();
      index += 1;
    }
    for _ in 0..15 {
      splitter.push_frame(frame(index, 0.1, true)).unwrap();
      index += 1;
    }
    for _ in 0..13 {
      splitter.push_frame(frame(index, 0.0, false)).unwrap();
      index += 1;
    }
    for _ in 0..15 {
      splitter.push_frame(frame(index, 0.1, true)).unwrap();
      index += 1;
    }
    for _ in 0..5 {
      splitter.push_frame(frame(index, 0.0, false)).unwrap();
      index += 1;
    }
    splitter.end_segment().unwrap();

    let snapshot = manifest.snapshot();
    let interventions = &snapshot.tracks[0].interventions;
    assert_eq!(
      interventions.len(),
      3,
      "expected S1/S2/S3 turns: {interventions:?}"
    );
    assert_eq!(interventions[0].speaker, "S1");
    assert_eq!(interventions[1].speaker, "S2");
    assert_eq!(interventions[2].speaker, "S3");
    assert!(interventions.iter().all(|item| item.finalized));
    assert!(shared.problem().is_none());
    assert_eq!(shared.interventions_opened(), 3);
    assert_eq!(shared.interventions_finished(), 3);
    for item in interventions {
      let data = fs::read(manifest.dir().join(&item.file)).unwrap();
      assert_eq!(&data[0..4], b"RIFF");
      assert_eq!(data.len(), 44 + item.data_bytes as usize);
    }
    // S3 merged two speech islands across a 260 ms gap.
    assert!(interventions[2].duration_ms.unwrap() >= 600);
    fs::remove_dir_all(root).unwrap();
  }

  #[test]
  fn short_speech_island_is_ignored() {
    let root = temp_root("short");
    let (manifest, track_id) = manifest_for(&root);
    let shared = Arc::new(TrackShared::new());
    let mut splitter = LiveSplitter::new(
      spec(),
      20,
      Arc::new(BucketEmbedder),
      manifest.clone(),
      0,
      track_id,
      shared,
      test_config(),
    );
    for index in 0..10 {
      splitter.push_frame(frame(index, 0.6, true)).unwrap();
    }
    for index in 10..50 {
      splitter.push_frame(frame(index, 0.0, false)).unwrap();
    }
    splitter.end_segment().unwrap();
    assert!(manifest.snapshot().tracks[0].interventions.is_empty());
    assert!(
      !manifest.dir().join("01-mic/interventions").exists()
        || fs::read_dir(manifest.dir().join("01-mic/interventions"))
          .unwrap()
          .next()
          .is_none()
    );
    fs::remove_dir_all(root).unwrap();
  }

  #[test]
  fn speaker_clusters_persist_across_segments_and_create_new_files() {
    let root = temp_root("segments");
    let (manifest, track_id) = manifest_for(&root);
    let shared = Arc::new(TrackShared::new());
    let mut splitter = LiveSplitter::new(
      spec(),
      20,
      Arc::new(BucketEmbedder),
      manifest.clone(),
      0,
      track_id,
      shared,
      test_config(),
    );
    for _ in 0..20 {
      splitter.push_frame(frame(0, 0.6, true)).unwrap();
    }
    splitter.end_segment().unwrap();
    for _ in 0..20 {
      splitter.push_frame(frame(100, 0.6, true)).unwrap();
    }
    splitter.end_segment().unwrap();
    let snapshot = manifest.snapshot();
    let interventions = &snapshot.tracks[0].interventions;
    assert_eq!(interventions.len(), 2);
    assert_eq!(interventions[0].speaker, "S1");
    assert_eq!(interventions[1].speaker, "S1");
    assert_ne!(interventions[0].file, interventions[1].file);
    assert!(interventions[1].start_ms > interventions[0].start_ms);
    fs::remove_dir_all(root).unwrap();
  }

  #[test]
  fn assign_speaker_uses_match_new_and_uncertain_bands() {
    let root = temp_root("bands");
    let (manifest, track_id) = manifest_for(&root);
    let shared = Arc::new(TrackShared::new());
    let mut splitter = LiveSplitter::new(
      spec(),
      20,
      Arc::new(BucketEmbedder),
      manifest,
      0,
      track_id,
      shared,
      test_config(),
    );
    assert_eq!(splitter.assign_speaker(vec![1.0, 0.0, 0.0], 10_000).0, "S1");
    let (label, confidence, uncertain) = splitter.assign_speaker(vec![0.5, 0.866, 0.0], 10_000);
    assert_eq!(label, "S1");
    assert!(uncertain);
    assert!(confidence.unwrap() > 0.45 && confidence.unwrap() < 0.60);
    let (label, _, uncertain) = splitter.assign_speaker(vec![0.0, 1.0, 0.0], 10_000);
    assert_eq!(label, "S2");
    assert!(!uncertain);
    fs::remove_dir_all(root).unwrap();
  }

  #[test]
  fn intervention_rotation_splits_long_same_speaker_turn() {
    let root = temp_root("rotate");
    let (manifest, track_id) = manifest_for(&root);
    let shared = Arc::new(TrackShared::new());
    let config = DiarizationConfig {
      max_intervention_ms: 100,
      max_intervention_bytes: 1_000_000,
      ..test_config()
    };
    let mut splitter = LiveSplitter::new(
      spec(),
      20,
      Arc::new(BucketEmbedder),
      manifest.clone(),
      0,
      track_id,
      shared.clone(),
      config,
    );
    for index in 0..20 {
      splitter.push_frame(frame(index, 0.6, true)).unwrap();
    }
    splitter.end_segment().unwrap();
    let snapshot = manifest.snapshot();
    let interventions = &snapshot.tracks[0].interventions;
    assert_eq!(interventions.len(), 4);
    assert!(
      interventions
        .iter()
        .all(|i| i.speaker == "S1" && i.finalized)
    );
    assert_eq!(shared.interventions_finished(), 4);
    for item in interventions {
      assert!(item.duration_ms.unwrap() <= 100);
      assert!(manifest.dir().join(&item.file).is_file());
    }
    fs::remove_dir_all(root).unwrap();
  }

  #[test]
  fn embedding_failure_writes_unassigned_intervention_and_reports_problem() {
    let root = temp_root("fail");
    let (manifest, track_id) = manifest_for(&root);
    let shared = Arc::new(TrackShared::new());
    let mut splitter = LiveSplitter::new(
      spec(),
      20,
      Arc::new(FailingEmbedder),
      manifest.clone(),
      0,
      track_id,
      shared.clone(),
      test_config(),
    );
    for index in 0..20 {
      splitter.push_frame(frame(index, 0.6, true)).unwrap();
    }
    splitter.end_segment().unwrap();
    let snapshot = manifest.snapshot();
    let item = &snapshot.tracks[0].interventions[0];
    assert_eq!(item.speaker, "U");
    assert!(item.uncertain);
    assert!(
      shared
        .problem()
        .unwrap_or_default()
        .contains("embedding failed")
    );
    fs::remove_dir_all(root).unwrap();
  }

  #[test]
  fn silent_sequence_writes_nothing() {
    let root = temp_root("silence");
    let (manifest, track_id) = manifest_for(&root);
    let shared = Arc::new(TrackShared::new());
    let mut splitter = LiveSplitter::new(
      spec(),
      20,
      Arc::new(SequenceEmbedder {
        vectors: Mutex::new(vec![]),
      }),
      manifest.clone(),
      0,
      track_id,
      shared,
      test_config(),
    );
    for index in 0..100 {
      splitter.push_frame(frame(index, 0.0, false)).unwrap();
    }
    splitter.end_segment().unwrap();
    assert!(manifest.snapshot().tracks[0].interventions.is_empty());
    fs::remove_dir_all(root).unwrap();
  }
  #[test]
  fn dry_run_records_turns_without_writing_files() {
    let spec = spec();
    let config = test_config();
    let mut splitter = LiveSplitter::new_dry_run(spec, 20, Arc::new(BucketEmbedder), config);
    for index in 0..20 {
      splitter.push_frame(frame(index, 0.6, true)).unwrap();
    }
    for index in 20..35 {
      splitter.push_frame(frame(index, 0.0, false)).unwrap();
    }
    splitter.end_segment().unwrap();
    let turns = splitter.completed_turns();
    assert_eq!(turns.len(), 1);
    assert_eq!(turns[0].speaker, "S1");
    assert!(turns[0].duration_ms > 0);
    assert_eq!(turns[0].start_ms, 0);
  }
  #[test]
  fn short_unknown_island_does_not_mint_new_speaker() {
    let root = temp_root("min-new-speaker");
    let (manifest, track_id) = manifest_for(&root);
    let shared = Arc::new(TrackShared::new());
    let embedder = Arc::new(SequenceEmbedder {
      vectors: Mutex::new(vec![
        vec![1.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0],
        vec![0.0, 1.0, 0.0],
      ]),
    });
    let mut splitter = LiveSplitter::new(
      spec(),
      20,
      embedder,
      manifest.clone(),
      0,
      track_id,
      shared,
      DiarizationConfig::default(),
    );

    // If the first island is short, it still bootstraps S1.
    for index in 0..20 {
      splitter.push_frame(frame(index, 0.6, true)).unwrap();
    }
    splitter.end_segment().unwrap();
    // Short island (400 ms) that does not match S1 joins a pending candidate.
    for index in 100..120 {
      splitter.push_frame(frame(index, 0.3, true)).unwrap();
    }
    splitter.end_segment().unwrap();
    // A second similar pending island brings the total to >=1 s and mints S2.
    for index in 200..280 {
      splitter.push_frame(frame(index, 0.1, true)).unwrap();
    }
    splitter.end_segment().unwrap();

    let snapshot = manifest.snapshot();
    let speakers: Vec<&str> = snapshot.tracks[0]
      .interventions
      .iter()
      .map(|item| item.speaker.as_str())
      .collect();
    assert_eq!(speakers, vec!["S1", "U", "S2"]);
    // `U` and newly minted speakers never carry a confidence score.
    let confidences: Vec<Option<f64>> = snapshot.tracks[0]
      .interventions
      .iter()
      .map(|item| item.confidence)
      .collect();
    assert_eq!(confidences, vec![None, None, None]);
    fs::remove_dir_all(root).unwrap();
  }

  #[test]
  fn minting_consumes_matching_pending_candidate() {
    let root = temp_root("mint-consumes-pending");
    let (manifest, track_id) = manifest_for(&root);
    let shared = Arc::new(TrackShared::new());
    let embedder = Arc::new(SequenceEmbedder {
      vectors: Mutex::new(vec![
        vec![1.0, 0.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0, 0.0],
        vec![0.0, 0.6, 0.8, 0.0],
        vec![0.0, 0.9, -0.436, 0.0],
        vec![0.0, 0.9, -0.436, 0.0],
      ]),
    });
    let mut splitter = LiveSplitter::new(
      spec(),
      20,
      embedder,
      manifest.clone(),
      0,
      track_id,
      shared,
      DiarizationConfig::default(),
    );
    let mut index = 0u64;
    let islands = [20, 20, 160, 20, 20];
    for frames in islands {
      for _ in 0..frames {
        splitter.push_frame(frame(index, 0.6, true)).unwrap();
        index += 1;
      }
      splitter.end_segment().unwrap();
    }

    let speakers: Vec<String> = manifest.snapshot().tracks[0]
      .interventions
      .iter()
      .map(|item| item.speaker.clone())
      .collect();
    // The >=3 s island mints S2 while folding in the pending candidate's
    // prototype, so later drifted islands match S2 instead of minting S3.
    assert_eq!(speakers, vec!["S1", "U", "S2", "S2", "S2"]);
    fs::remove_dir_all(root).unwrap();
  }

  #[test]
  fn pending_eviction_keeps_developed_candidate() {
    let root = temp_root("pending-eviction");
    let (manifest, track_id) = manifest_for(&root);
    let shared = Arc::new(TrackShared::new());
    let embedder = Arc::new(SequenceEmbedder {
      vectors: Mutex::new(vec![
        vec![1.0, 0.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0, 0.0],
        vec![0.0, 0.0, 1.0, 0.0],
        vec![0.0, 0.0, 0.0, 1.0],
        vec![0.0, 1.0, 0.0, 0.0],
      ]),
    });
    let config = DiarizationConfig {
      max_pending_speakers: 2,
      single_island_mint_ms: 0,
      ..DiarizationConfig::default()
    };
    let mut splitter = LiveSplitter::new(
      spec(),
      20,
      embedder,
      manifest.clone(),
      0,
      track_id,
      shared,
      config,
    );
    let mut index = 0u64;
    let islands = [20, 20, 20, 45, 20, 20];
    for frames in islands {
      for _ in 0..frames {
        splitter.push_frame(frame(index, 0.6, true)).unwrap();
        index += 1;
      }
      splitter.end_segment().unwrap();
    }

    let speakers: Vec<String> = manifest.snapshot().tracks[0]
      .interventions
      .iter()
      .map(|item| item.speaker.clone())
      .collect();
    // The 2-island/800 ms candidate survives eviction when the new 1-island
    // candidate arrives, so a further matching island promotes it to S2.
    assert_eq!(speakers, vec!["S1", "U", "U", "U", "U", "S2"]);
    fs::remove_dir_all(root).unwrap();
  }

  #[test]
  fn full_pending_pool_keeps_candidate_closer_to_promotion() {
    let root = temp_root("pending-eviction-progress");
    let (manifest, track_id) = manifest_for(&root);
    let shared = Arc::new(TrackShared::new());
    let embedder = Arc::new(SequenceEmbedder {
      vectors: Mutex::new(vec![
        vec![1.0, 0.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0, 0.0],
        vec![0.0, 0.0, 1.0, 0.0],
        vec![0.0, 0.0, 0.0, 1.0],
        vec![0.0, 1.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0, 0.0],
      ]),
    });
    let config = DiarizationConfig {
      max_pending_speakers: 2,
      single_island_mint_ms: 0,
      ..DiarizationConfig::default()
    };
    let mut splitter = LiveSplitter::new(
      spec(),
      20,
      embedder,
      manifest.clone(),
      0,
      track_id,
      shared,
      config,
    );
    let mut index = 0u64;
    // Island lengths: 400 / 400 / 960 / 400 / 400 / 400 ms.
    let islands = [20, 20, 48, 20, 20, 20];
    for frames in islands {
      for _ in 0..frames {
        splitter.push_frame(frame(index, 0.6, true)).unwrap();
        index += 1;
      }
      splitter.end_segment().unwrap();
    }

    let speakers: Vec<String> = manifest.snapshot().tracks[0]
      .interventions
      .iter()
      .map(|item| item.speaker.clone())
      .collect();
    // The 960 ms single-island candidate is closer to promotion (one more island
    // and it is ready) than the 400 ms candidates, so the fourth island is not
    // admitted over it and the two matching 400 ms islands still promote to S2.
    assert_eq!(speakers, vec!["S1", "U", "U", "U", "U", "S2"]);
    assert_eq!(splitter.pending_speakers.len(), 1);
    fs::remove_dir_all(root).unwrap();
  }

  #[test]
  fn pending_candidate_survives_mint_when_no_prototype_slot_fits() {
    let root = temp_root("mint-fold-capacity");
    let (manifest, track_id) = manifest_for(&root);
    let shared = Arc::new(TrackShared::new());
    let embedder = Arc::new(SequenceEmbedder {
      vectors: Mutex::new(vec![
        vec![1.0, 0.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0, 0.0],
        vec![0.0, 0.4, 0.9165, 0.0],
        vec![0.0, 0.9, 0.436, 0.0],
        vec![0.0, 0.4, 0.9165, 0.0],
      ]),
    });
    let config = DiarizationConfig {
      max_prototypes: 2,
      ..DiarizationConfig::default()
    };
    let mut splitter = LiveSplitter::new(
      spec(),
      20,
      embedder,
      manifest.clone(),
      0,
      track_id,
      shared,
      config,
    );
    let mut index = 0u64;
    // Island lengths: 400 / 400 / 300 / 700 / 400 ms.
    let islands = [20, 20, 15, 35, 20];
    for frames in islands {
      for _ in 0..frames {
        splitter.push_frame(frame(index, 0.6, true)).unwrap();
        index += 1;
      }
      splitter.end_segment().unwrap();
    }

    let snapshot = manifest.snapshot();
    let speakers: Vec<String> = snapshot.tracks[0]
      .interventions
      .iter()
      .map(|item| item.speaker.clone())
      .collect();
    // S2 is minted from the promoted candidate, filling both prototype slots, so
    // the other matching candidate cannot be folded: its evidence stays in the
    // pool instead of being destroyed. Its next island matches S2 (0.76 cosine)
    // and is labelled S2 rather than minting a duplicate S3.
    assert_eq!(speakers, vec!["S1", "U", "U", "S2", "S2"]);
    assert_eq!(splitter.pending_speakers.len(), 1);
    assert_eq!(
      snapshot.tracks[0]
        .interventions
        .iter()
        .filter(|item| item.speaker == "S3")
        .count(),
      0
    );
    fs::remove_dir_all(root).unwrap();
  }

  #[test]
  fn drifted_pending_candidate_is_pruned_instead_of_minting_a_duplicate() {
    let root = temp_root("pending-roster-prune");
    let (manifest, track_id) = manifest_for(&root);
    let shared = Arc::new(TrackShared::new());
    let embedder = Arc::new(SequenceEmbedder {
      vectors: Mutex::new(vec![
        vec![1.0, 0.0, 0.0, 0.0],
        vec![0.44, 0.898, 0.0, 0.0],
        vec![0.9, 0.436, 0.0, 0.0],
        vec![0.2, 0.5, 0.8426, 0.0],
      ]),
    });
    let mut splitter = LiveSplitter::new(
      spec(),
      20,
      embedder,
      manifest.clone(),
      0,
      track_id,
      shared,
      DiarizationConfig::default(),
    );
    let mut index = 0u64;
    // Island lengths: 400 / 400 / 400 / 800 ms.
    let islands = [20, 20, 20, 40];
    for frames in islands {
      for _ in 0..frames {
        splitter.push_frame(frame(index, 0.6, true)).unwrap();
        index += 1;
      }
      splitter.end_segment().unwrap();
    }

    let snapshot = manifest.snapshot();
    let speakers: Vec<String> = snapshot.tracks[0]
      .interventions
      .iter()
      .map(|item| item.speaker.clone())
      .collect();
    // S1 grew a prototype 0.9-similar to the second island, which now covers the
    // pending candidate (0.79), so the ready candidate is pruned and the island
    // falls back to uncertain S1 instead of minting a duplicate S2.
    assert_eq!(speakers, vec!["S1", "S1", "S1", "S1"]);
    assert_eq!(splitter.clusters.len(), 1);
    assert!(splitter.pending_speakers.is_empty());
    let uncertain: Vec<bool> = snapshot.tracks[0]
      .interventions
      .iter()
      .map(|item| item.uncertain)
      .collect();
    assert_eq!(uncertain, vec![false, true, false, true]);
    fs::remove_dir_all(root).unwrap();
  }

  struct ChannelSink {
    tx: Mutex<SyncSender<FinalizedTurn>>,
  }
  impl TurnSink for ChannelSink {
    fn publish(&self, turn: &FinalizedTurn) {
      let _ = self.tx.lock().unwrap().try_send(turn.clone());
    }
  }

  fn channel_sink(tx: SyncSender<FinalizedTurn>) -> Arc<dyn TurnSink> {
    Arc::new(ChannelSink { tx: Mutex::new(tx) })
  }

  #[test]
  fn finalized_turn_event_is_emitted_on_manifest_path() {
    let root = temp_root("turn-event");
    let (manifest, track_id) = manifest_for(&root);
    let shared = Arc::new(TrackShared::new());
    let (tx, rx) = std::sync::mpsc::sync_channel(8);
    let mut splitter = LiveSplitter::new(
      spec(),
      20,
      Arc::new(BucketEmbedder),
      manifest.clone(),
      0,
      track_id.clone(),
      shared.clone(),
      test_config(),
    )
    .with_turn_sink(channel_sink(tx));
    for index in 0..20 {
      splitter.push_frame(frame(index, 0.6, true)).unwrap();
    }
    splitter.end_segment().unwrap();

    let events: Vec<FinalizedTurn> = rx.try_iter().collect();
    assert_eq!(events.len(), 1, "one finalized turn: {events:?}");
    let event = &events[0];
    assert_eq!(event.track_index, 0);
    assert_eq!(event.speaker, "S1");
    assert_eq!(event.duration_ms, bytes_to_ms(event.data_bytes, &spec()));
    assert!(event.data_bytes > 0);
    assert!(!event.uncertain);
    assert_eq!(
      event.file,
      format!("{track_id}/interventions/000001_S1_000000000ms.wav")
    );
    let path = event.path.clone().expect("manifest path has a real WAV");
    assert!(
      path.is_file(),
      "published path must exist: {}",
      path.display()
    );
    assert_eq!(
      path.file_name().unwrap().to_str().unwrap(),
      "000001_S1_000000000ms.wav"
    );
    assert_eq!(
      manifest.snapshot().tracks[0].interventions[0].file,
      event.file,
      "event file matches the manifest entry"
    );
    assert_eq!(
      manifest.snapshot().tracks[0].interventions[0].data_bytes,
      event.data_bytes
    );
    assert!(event.matched_id.is_none(), "no store attached, no identity");
    assert!(shared.problem().is_none(), "{:?}", shared.problem());
    fs::remove_dir_all(root).unwrap();
  }

  #[test]
  fn finalized_turn_event_is_emitted_in_dry_run_path() {
    let (tx, rx) = std::sync::mpsc::sync_channel(8);
    let mut splitter =
      LiveSplitter::new_dry_run(spec(), 20, Arc::new(BucketEmbedder), test_config())
        .with_turn_sink(channel_sink(tx));
    for index in 0..20 {
      splitter.push_frame(frame(index, 0.6, true)).unwrap();
    }
    splitter.end_segment().unwrap();

    let events: Vec<FinalizedTurn> = rx.try_iter().collect();
    assert_eq!(
      events.len(),
      1,
      "dry-run path also publishes turns: {events:?}"
    );
    assert_eq!(events[0].speaker, "S1");
    assert!(events[0].path.is_none(), "dry-run writes no WAV");
    assert_eq!(events[0].file, "000001_S1_000000000ms.wav");
    assert_eq!(splitter.completed_turns().len(), 1);
  }

  #[test]
  fn finalized_turn_event_carries_matched_store_identity() {
    let store_dir = temp_root("identity-store");
    let json = serde_json::json!({
      "version": 1,
      "next_id": 2,
      "last_mint_ts": 0,
      "speakers": { "spk_0001": { "name": "Ada Q", "status": "confirmed", "prototypes": 1 } }
    });
    fs::write(
      store_dir.join(crate::speakers::STORE_JSON),
      json.to_string(),
    )
    .unwrap();
    let ids = crate::speakers::write_npy_ids(&["spk_0001"], 8, false);
    let vectors = crate::speakers::write_npy_f4(&[vec![1.0, 0.0, 0.0]], 3, false);
    crate::speakers::write_npz(
      &store_dir.join(crate::speakers::PROTOTYPES_NPZ),
      &ids,
      &vectors,
    )
    .unwrap();
    let store = Arc::new(crate::speakers::SpeakerStore::load(&store_dir, 3).expect("test store"));

    let root = temp_root("identity-turn");
    let (manifest, track_id) = manifest_for(&root);
    let shared = Arc::new(TrackShared::new());
    let (tx, rx) = std::sync::mpsc::sync_channel(8);
    let mut splitter = LiveSplitter::new(
      spec(),
      20,
      Arc::new(BucketEmbedder),
      manifest,
      0,
      track_id,
      shared.clone(),
      test_config(),
    )
    .with_turn_sink(channel_sink(tx))
    .with_speaker_store(store);
    // BucketEmbedder maps a 0.6 amplitude island to the one-hot vector [1, 0, 0],
    // which is exactly the stored prototype of spk_0001.
    for index in 0..20 {
      splitter.push_frame(frame(index, 0.6, true)).unwrap();
    }
    splitter.end_segment().unwrap();

    let events: Vec<FinalizedTurn> = rx.try_iter().collect();
    assert_eq!(events.len(), 1);
    let event = &events[0];
    assert_eq!(
      event.speaker, "S1",
      "the local label stays visible beside the name"
    );
    assert_eq!(event.matched_id.as_deref(), Some("spk_0001"));
    assert_eq!(event.matched_name.as_deref(), Some("Ada Q"));
    assert!(
      event.matched_score.is_some_and(|score| score > 0.99),
      "stored prototype must match itself: {:?}",
      event.matched_score
    );
    assert_eq!(event.candidates.len(), 1);
    assert_eq!(event.candidates[0].profile_id, "spk_0001");
    assert!(event.candidates[0].score > 0.99);
    assert!(shared.problem().is_none(), "{:?}", shared.problem());
    fs::remove_dir_all(root).unwrap();
    fs::remove_dir_all(store_dir).unwrap();
  }

  /// Raising the confident-match threshold from 0.55 to 0.60 keeps an adjacent voice
  /// out of the incumbent cluster's prototype set: B is uncertain S1 (not added), so D
  /// falls below the new-speaker band against A and mints S2 instead of matching B.
  #[test]
  fn similar_voices_do_not_collapse_into_one_cluster() {
    let root = temp_root("threshold-separation");
    let (manifest, track_id) = manifest_for(&root);
    let shared = Arc::new(TrackShared::new());
    let b_norm = 0.814_615_6_f32;
    let d_norm = 0.898_f32;
    let embedder = Arc::new(SequenceEmbedder {
      vectors: Mutex::new(vec![
        vec![1.0, 0.0, 0.0, 0.0],
        vec![0.58, b_norm, 0.0, 0.0],
        vec![0.44, d_norm, 0.0, 0.0],
        vec![0.44, d_norm, 0.0, 0.0],
      ]),
    });
    let mut splitter = LiveSplitter::new(
      spec(),
      20,
      embedder,
      manifest.clone(),
      0,
      track_id,
      shared,
      test_config(),
    );
    let mut index = 0u64;
    for _ in 0..4 {
      push_run(&mut splitter, &mut index, 20, 0.6, true);
      splitter.end_segment().unwrap();
    }
    let speakers: Vec<String> = manifest.snapshot().tracks[0]
      .interventions
      .iter()
      .map(|item| item.speaker.clone())
      .collect();
    assert_eq!(
      speakers,
      vec!["S1", "S1", "S2", "S2"],
      "0.58 similarity must not add B to S1 and D must mint its own cluster"
    );
    fs::remove_dir_all(root).unwrap();
  }

  /// Identity queries the rolling centroid, so a confident match arriving after the
  /// prototype cap still moves the cluster toward the enrolled profile.
  #[test]
  fn identity_survives_prototype_cap_with_rolling_centroid() {
    let store_dir = temp_root("identity-rolling-store");
    let json = serde_json::json!({
      "version": 1,
      "next_id": 2,
      "last_mint_ts": 0,
      "speakers": { "spk_0001": { "name": "Ada Q", "status": "confirmed", "prototypes": 1 } }
    });
    fs::write(
      store_dir.join(crate::speakers::STORE_JSON),
      json.to_string(),
    )
    .unwrap();
    let ids = crate::speakers::write_npy_ids(&["spk_0001"], 8, false);
    let p_norm = 0.866_025_4_f32;
    let vectors = crate::speakers::write_npy_f4(&[vec![0.5, p_norm, 0.0, 0.0]], 4, false);
    crate::speakers::write_npz(
      &store_dir.join(crate::speakers::PROTOTYPES_NPZ),
      &ids,
      &vectors,
    )
    .unwrap();
    let store = Arc::new(crate::speakers::SpeakerStore::load(&store_dir, 4).expect("test store"));

    let root = temp_root("identity-rolling-turn");
    let (manifest, track_id) = manifest_for(&root);
    let shared = Arc::new(TrackShared::new());
    let (tx, rx) = std::sync::mpsc::sync_channel(8);
    let e2_norm = 0.714_142_8_f32;
    let embedder = Arc::new(SequenceEmbedder {
      vectors: Mutex::new(vec![vec![1.0, 0.0, 0.0, 0.0], vec![0.7, e2_norm, 0.0, 0.0]]),
    });
    let config = DiarizationConfig {
      max_prototypes: 1,
      ..DiarizationConfig::default()
    };
    let mut splitter =
      LiveSplitter::new(spec(), 20, embedder, manifest, 0, track_id, shared, config)
        .with_turn_sink(channel_sink(tx))
        .with_speaker_store(store);
    let mut index = 0u64;
    push_run(&mut splitter, &mut index, 20, 0.6, true);
    splitter.end_segment().unwrap();
    push_run(&mut splitter, &mut index, 20, 0.6, true);
    splitter.end_segment().unwrap();
    let events: Vec<FinalizedTurn> = rx.try_iter().collect();
    assert_eq!(events.len(), 2, "{events:?}");
    assert!(
      events[0].matched_id.is_none(),
      "the first prototype alone is below the match threshold: {events:?}"
    );
    assert_eq!(events[1].speaker, "S1");
    assert_eq!(
      events[1].matched_id.as_deref(),
      Some("spk_0001"),
      "the second confident embedding rolls the centroid into the enrolled profile: {events:?}"
    );
    assert_eq!(events[1].matched_name.as_deref(), Some("Ada Q"));
    assert!(
      events[1].matched_score.is_some_and(|score| score > 0.75),
      "{events:?}"
    );
    fs::remove_dir_all(root).unwrap();
    fs::remove_dir_all(store_dir).unwrap();
  }

  #[test]
  fn manual_override_stops_identity_matching_for_that_label() {
    let store_dir = temp_root("identity-manual-store");
    let json = serde_json::json!({
      "version": 1,
      "next_id": 2,
      "last_mint_ts": 0,
      "speakers": { "spk_0001": { "name": "Ada Q", "status": "confirmed", "prototypes": 1 } }
    });
    fs::write(
      store_dir.join(crate::speakers::STORE_JSON),
      json.to_string(),
    )
    .unwrap();
    let ids = crate::speakers::write_npy_ids(&["spk_0001"], 8, false);
    let vectors = crate::speakers::write_npy_f4(&[vec![1.0, 0.0, 0.0]], 3, false);
    crate::speakers::write_npz(
      &store_dir.join(crate::speakers::PROTOTYPES_NPZ),
      &ids,
      &vectors,
    )
    .unwrap();
    let store = Arc::new(crate::speakers::SpeakerStore::load(&store_dir, 3).expect("test store"));

    let root = temp_root("identity-manual-turn");
    let (manifest, track_id) = manifest_for(&root);
    let manual_path = crate::speaker_map::session_speakers_path(manifest.dir());
    crate::speaker_map::set_manual_identity(&manual_path, &track_id, "S1", None, Some("Efren"))
      .unwrap();
    let shared = Arc::new(TrackShared::new());
    let (tx, rx) = std::sync::mpsc::sync_channel(8);
    let mut splitter = LiveSplitter::new(
      spec(),
      20,
      Arc::new(BucketEmbedder),
      manifest,
      0,
      track_id.clone(),
      shared.clone(),
      test_config(),
    )
    .with_turn_sink(channel_sink(tx))
    .with_speaker_store(store);
    let mut index = 0u64;
    push_run(&mut splitter, &mut index, 20, 0.6, true);
    splitter.end_segment().unwrap();
    let events: Vec<FinalizedTurn> = rx.try_iter().collect();
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].speaker, "S1");
    assert_eq!(events[0].matched_id, None, "manual override stops matching");
    assert!(events[0].candidates.is_empty());
    assert!(shared.problem().is_none(), "{:?}", shared.problem());

    crate::speaker_map::clear_manual_identity(&manual_path, &track_id, "S1").unwrap();
    push_run(&mut splitter, &mut index, 20, 0.6, true);
    splitter.end_segment().unwrap();
    let events: Vec<FinalizedTurn> = rx.try_iter().collect();
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].speaker, "S1");
    assert_eq!(events[0].matched_id.as_deref(), Some("spk_0001"));
    assert_eq!(events[0].matched_name.as_deref(), Some("Ada Q"));
    assert!(!events[0].candidates.is_empty());
    fs::remove_dir_all(root).unwrap();
    fs::remove_dir_all(store_dir).unwrap();
  }

  #[test]
  fn unmatched_cluster_publishes_no_identity() {
    let store_dir = temp_root("identity-miss");
    let json = serde_json::json!({
      "version": 1,
      "next_id": 2,
      "last_mint_ts": 0,
      "speakers": { "spk_0001": { "name": "Ada Q", "status": "confirmed", "prototypes": 1 } }
    });
    fs::write(
      store_dir.join(crate::speakers::STORE_JSON),
      json.to_string(),
    )
    .unwrap();
    let ids = crate::speakers::write_npy_ids(&["spk_0001"], 8, false);
    let vectors = crate::speakers::write_npy_f4(&[vec![0.0, 0.0, 1.0]], 3, false);
    crate::speakers::write_npz(
      &store_dir.join(crate::speakers::PROTOTYPES_NPZ),
      &ids,
      &vectors,
    )
    .unwrap();
    let store = Arc::new(crate::speakers::SpeakerStore::load(&store_dir, 3).expect("test store"));

    let root = temp_root("identity-miss-turn");
    let (manifest, track_id) = manifest_for(&root);
    let shared = Arc::new(TrackShared::new());
    let (tx, rx) = std::sync::mpsc::sync_channel(8);
    let mut splitter = LiveSplitter::new(
      spec(),
      20,
      Arc::new(BucketEmbedder),
      manifest,
      0,
      track_id,
      shared.clone(),
      test_config(),
    )
    .with_turn_sink(channel_sink(tx))
    .with_speaker_store(store);
    for index in 0..20 {
      splitter.push_frame(frame(index, 0.6, true)).unwrap();
    }
    splitter.end_segment().unwrap();
    let events: Vec<FinalizedTurn> = rx.try_iter().collect();
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].speaker, "S1");
    assert!(
      events[0].matched_id.is_none(),
      "orthogonal voice stays a local label"
    );
    assert!(events[0].matched_score.is_none());
    assert!(
      events[0]
        .candidates
        .iter()
        .any(|candidate| candidate.profile_id == "spk_0001"),
      "candidates are published even when the policy rejects the match"
    );
    fs::remove_dir_all(root).unwrap();
    fs::remove_dir_all(store_dir).unwrap();
  }

  #[test]
  fn lossy_turn_sink_does_not_lose_the_intervention() {
    let root = temp_root("turn-overflow");
    let (manifest, track_id) = manifest_for(&root);
    let shared = Arc::new(TrackShared::new());
    // Capacity 0: the sink drops everything, exactly like a stuck ASR worker whose
    // queue is full. Drop accounting belongs to the sink, not to the diarizer.
    let (tx, _rx) = std::sync::mpsc::sync_channel(0);
    let mut splitter = LiveSplitter::new(
      spec(),
      20,
      Arc::new(BucketEmbedder),
      manifest.clone(),
      0,
      track_id,
      shared.clone(),
      test_config(),
    )
    .with_turn_sink(channel_sink(tx));
    for index in 0..20 {
      splitter.push_frame(frame(index, 0.6, true)).unwrap();
    }
    splitter.end_segment().unwrap();

    assert!(
      shared.problem().is_none(),
      "a lossy sink alone is not a track problem: {:?}",
      shared.problem()
    );
    let snapshot = manifest.snapshot();
    let item = &snapshot.tracks[0].interventions[0];
    assert_eq!(item.speaker, "S1");
    assert!(item.finalized, "the intervention still finalizes normally");
    assert!(item.data_bytes > 0);
    fs::remove_dir_all(root).unwrap();
  }

  /// Pushes `count` frames with the given amplitude onto `splitter`, continuing the
  /// caller's frame index.
  fn push_run(
    splitter: &mut LiveSplitter,
    index: &mut u64,
    count: u64,
    amplitude: f32,
    is_speech: bool,
  ) {
    for _ in 0..count {
      splitter
        .push_frame(frame(*index, amplitude, is_speech))
        .unwrap();
      *index += 1;
    }
  }

  /// One VAD segment with three different voices: every published turn carries the
  /// intervention sequence its WAV filename was built from, the shared segment number,
  /// the post-pad gap to the previous finalized turn on the same track, and why it ended.
  #[test]
  fn provenance_fields_on_published_turns() {
    let root = temp_root("provenance-fields");
    let (manifest, track_id) = manifest_for(&root);
    let shared = Arc::new(TrackShared::new());
    let (tx, rx) = std::sync::mpsc::sync_channel(16);
    let mut splitter = LiveSplitter::new(
      spec(),
      20,
      Arc::new(BucketEmbedder),
      manifest.clone(),
      0,
      track_id,
      shared.clone(),
      test_config(),
    )
    .with_turn_sink(channel_sink(tx));
    // 200 ms silence, then 400 / 400 / 300 ms islands of three different voices, each
    // followed by 200 ms of silence, then the segment close.
    let mut index = 0u64;
    push_run(&mut splitter, &mut index, 10, 0.0, false);
    push_run(&mut splitter, &mut index, 20, 0.6, true);
    push_run(&mut splitter, &mut index, 10, 0.0, false);
    push_run(&mut splitter, &mut index, 20, 0.3, true);
    push_run(&mut splitter, &mut index, 10, 0.0, false);
    push_run(&mut splitter, &mut index, 15, 0.1, true);
    push_run(&mut splitter, &mut index, 10, 0.0, false);
    splitter.end_segment().unwrap();

    let events: Vec<FinalizedTurn> = rx.try_iter().collect();
    assert_eq!(events.len(), 3, "expected three turns: {events:?}");
    assert_eq!(
      events.iter().map(|turn| turn.turn_seq).collect::<Vec<_>>(),
      vec![1, 2, 3],
      "turn_seq is the per-track intervention sequence"
    );
    assert!(
      events.iter().all(|turn| turn.segment_seq == 1),
      "one VAD segment: {events:?}"
    );
    assert_eq!(
      events
        .iter()
        .map(|turn| turn.gap_before_ms)
        .collect::<Vec<_>>(),
      vec![0, 120, 120],
      "the first turn has no predecessor; the others are measured between saved files: \
       turn 1 spans frames 8..=33 (160 ms start + 480 ms of audio) and turn 2 opens at \
       frame 38 (760 ms), so the post-pad gap is 120 ms"
    );
    assert_eq!(
      events
        .iter()
        .map(|turn| turn.split_reason)
        .collect::<Vec<_>>(),
      vec![
        SplitReason::SpeakerChange,
        SplitReason::SpeakerChange,
        SplitReason::SegmentClose
      ],
      "two label changes inside the segment, the last line ends with the segment"
    );
    for (position, turn) in events.iter().enumerate() {
      let name = turn
        .file
        .rsplit('/')
        .next()
        .unwrap_or(&turn.file)
        .to_string();
      assert!(
        name.starts_with(&format!("{:06}_", turn.turn_seq)),
        "turn_seq must match the WAV sequence: {name}"
      );
      assert!(
        name.contains(&format!("{:09}ms.wav", turn.start_ms)),
        "the published name carries its own start: {name}"
      );
      assert_eq!(
        turn.duration_ms,
        bytes_to_ms(turn.data_bytes, &spec()),
        "turn {position} duration stays byte-derived"
      );
    }
    let snapshot = manifest.snapshot();
    let interventions = &snapshot.tracks[0].interventions;
    assert_eq!(interventions.len(), 3);
    for (position, item) in interventions.iter().enumerate() {
      assert_eq!(item.file, events[position].file, "manifest and event agree");
      assert!(item.finalized);
    }
    assert!(shared.problem().is_none(), "{:?}", shared.problem());
    fs::remove_dir_all(root).unwrap();
  }

  /// A `split_reason` value written by a future binary must not stop this one from
  /// reading the transcript line it sits on.
  #[test]
  fn provenance_fields_split_reason_reads_future_values_as_unknown() {
    assert_eq!(
      serde_json::to_string(&SplitReason::SessionEnd).unwrap(),
      "\"session_end\""
    );
    assert_eq!(
      serde_json::to_string(&SplitReason::SpeakerChange).unwrap(),
      "\"speaker_change\""
    );
    let parsed: SplitReason = serde_json::from_str("\"word_boundary\"").unwrap();
    assert_eq!(parsed, SplitReason::Unknown);
  }

  /// Intervention rotation cuts a line without any speaker change: the closed half is
  /// stamped `rotation`, and the continuation starts exactly where the cut ended.
  #[test]
  fn split_reason_sites_rotation_stamps_rotation_not_speaker_change() {
    let root = temp_root("split-rotation");
    let (manifest, track_id) = manifest_for(&root);
    let shared = Arc::new(TrackShared::new());
    let (tx, rx) = std::sync::mpsc::sync_channel(16);
    let config = DiarizationConfig {
      max_intervention_ms: 500,
      ..test_config()
    };
    let mut splitter = LiveSplitter::new(
      spec(),
      20,
      Arc::new(BucketEmbedder),
      manifest.clone(),
      0,
      track_id,
      shared.clone(),
      config,
    )
    .with_turn_sink(channel_sink(tx));
    let mut index = 0u64;
    push_run(&mut splitter, &mut index, 5, 0.0, false);
    push_run(&mut splitter, &mut index, 30, 0.6, true);
    push_run(&mut splitter, &mut index, 10, 0.0, false);
    splitter.end_segment().unwrap();

    let events: Vec<FinalizedTurn> = rx.try_iter().collect();
    assert_eq!(events.len(), 2, "expected a rotation cut: {events:?}");
    assert_eq!(
      events[0].speaker, events[1].speaker,
      "same voice throughout"
    );
    assert_eq!(events[0].split_reason, SplitReason::Rotation);
    assert_eq!(events[1].split_reason, SplitReason::SegmentClose);
    assert_eq!(
      events[1].gap_before_ms, 0,
      "a rotated continuation is contiguous"
    );
    assert_eq!(
      events[1].start_ms,
      events[0].start_ms + events[0].duration_ms,
      "rotation must neither lose nor duplicate timeline"
    );
    assert_eq!(
      events.iter().map(|turn| turn.turn_seq).collect::<Vec<_>>(),
      vec![1, 2]
    );
    assert!(shared.problem().is_none(), "{:?}", shared.problem());
    fs::remove_dir_all(root).unwrap();
  }

  /// `pause` needs an in-segment gap longer than `merge_gap_ms`, which the shipped VAD
  /// silence window (700 ms) never forwards because `MERGE_GAP_MS` is 1000 ms: only a
  /// non-default `merge_gap_ms` below that window reaches this site, and the same voice
  /// returning after a pause is not a speaker change.
  #[test]
  fn split_reason_sites_pause_needs_a_merge_gap_below_the_vad_window() {
    let root = temp_root("split-pause");
    let (manifest, track_id) = manifest_for(&root);
    let shared = Arc::new(TrackShared::new());
    let (tx, rx) = std::sync::mpsc::sync_channel(16);
    let config = DiarizationConfig {
      merge_gap_ms: 250,
      ..test_config()
    };
    let mut splitter = LiveSplitter::new(
      spec(),
      20,
      Arc::new(BucketEmbedder),
      manifest.clone(),
      0,
      track_id,
      shared.clone(),
      config,
    )
    .with_turn_sink(channel_sink(tx));
    let mut index = 0u64;
    push_run(&mut splitter, &mut index, 5, 0.0, false);
    push_run(&mut splitter, &mut index, 20, 0.6, true);
    // 300 ms of silence: past `pause_split_ms` (200 ms) it splits the island, and past
    // the custom `merge_gap_ms` (250 ms) it can no longer merge.
    push_run(&mut splitter, &mut index, 15, 0.0, false);
    push_run(&mut splitter, &mut index, 20, 0.6, true);
    push_run(&mut splitter, &mut index, 10, 0.0, false);
    splitter.end_segment().unwrap();

    let events: Vec<FinalizedTurn> = rx.try_iter().collect();
    assert_eq!(events.len(), 2, "expected one pause cut: {events:?}");
    assert_eq!(events[0].speaker, events[1].speaker);
    assert_eq!(
      events[0].split_reason,
      SplitReason::Pause,
      "same label after a gap over merge_gap_ms"
    );
    assert_eq!(events[1].split_reason, SplitReason::SegmentClose);
    assert!(
      events[1].gap_before_ms > 0,
      "a pause leaves a real gap between saved files: {events:?}"
    );
    assert!(shared.problem().is_none(), "{:?}", shared.problem());
    fs::remove_dir_all(root).unwrap();
  }

  /// `segment_seq` counts closed segments, including one that published no turn, so a
  /// jump in the numbering means a closed segment rather than a published line.
  #[test]
  fn provenance_fields_segment_seq_counts_empty_segments() {
    let root = temp_root("segment-seq");
    let (manifest, track_id) = manifest_for(&root);
    let shared = Arc::new(TrackShared::new());
    let (tx, rx) = std::sync::mpsc::sync_channel(16);
    let mut splitter = LiveSplitter::new(
      spec(),
      20,
      Arc::new(BucketEmbedder),
      manifest.clone(),
      0,
      track_id,
      shared.clone(),
      test_config(),
    )
    .with_turn_sink(channel_sink(tx));
    let mut index = 0u64;
    push_run(&mut splitter, &mut index, 20, 0.6, true);
    splitter.end_segment().unwrap();
    // A segment holding only silence: closed and counted, publishes nothing.
    splitter.end_segment().unwrap();
    push_run(&mut splitter, &mut index, 20, 0.3, true);
    splitter.end_segment().unwrap();

    let events: Vec<FinalizedTurn> = rx.try_iter().collect();
    assert_eq!(events.len(), 2, "{events:?}");
    assert_eq!(
      events
        .iter()
        .map(|turn| (turn.segment_seq, turn.turn_seq))
        .collect::<Vec<_>>(),
      vec![(1, 1), (3, 2)],
      "segment 2 published no turn, so its number is skipped"
    );
    assert_eq!(events[0].split_reason, SplitReason::SegmentClose);
    assert_eq!(events[1].split_reason, SplitReason::SegmentClose);
    assert_eq!(
      events[1].gap_before_ms, 0,
      "the two turn frames are contiguous across the closed segments, so the gap stays 0"
    );
    assert!(shared.problem().is_none(), "{:?}", shared.problem());
    fs::remove_dir_all(root).unwrap();
  }

  /// The fan-out one VAD segment -> N interventions -> N transcript lines has to stay
  /// whole: four different voices inside a single segment produce four intervention
  /// files and four published turns, each with provenance that matches the file it names.
  #[test]
  fn fan_out_one_segment_four_speakers_publishes_four_turns() {
    let root = temp_root("fan-out");
    let (manifest, track_id) = manifest_for(&root);
    let shared = Arc::new(TrackShared::new());
    let (tx, rx) = std::sync::mpsc::sync_channel(16);
    let embedder = Arc::new(SequenceEmbedder {
      vectors: Mutex::new(vec![
        vec![1.0, 0.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0, 0.0],
        vec![0.0, 0.0, 1.0, 0.0],
        vec![0.0, 0.0, 0.0, 1.0],
      ]),
    });
    let mut splitter = LiveSplitter::new(
      spec(),
      20,
      embedder,
      manifest.clone(),
      0,
      track_id,
      shared.clone(),
      test_config(),
    )
    .with_turn_sink(channel_sink(tx));
    // Four 400 ms islands of four different voices, 200 ms of silence between them, all
    // inside one segment that ends without trailing silence.
    let mut index = 0u64;
    for run in 0..4 {
      if run > 0 {
        push_run(&mut splitter, &mut index, 10, 0.0, false);
      }
      push_run(&mut splitter, &mut index, 20, 0.5, true);
    }
    splitter.end_segment().unwrap();

    let events: Vec<FinalizedTurn> = rx.try_iter().collect();
    assert_eq!(events.len(), 4, "four voices -> four turns: {events:?}");
    assert_eq!(
      events
        .iter()
        .map(|turn| turn.speaker.as_str())
        .collect::<Vec<_>>(),
      vec!["S1", "S2", "S3", "S4"]
    );
    assert_eq!(
      events.iter().map(|turn| turn.turn_seq).collect::<Vec<_>>(),
      vec![1, 2, 3, 4]
    );
    assert!(
      events.iter().all(|turn| turn.segment_seq == 1),
      "one segment shared by all four: {events:?}"
    );
    assert_eq!(
      events
        .iter()
        .map(|turn| turn.split_reason)
        .collect::<Vec<_>>(),
      vec![
        SplitReason::SpeakerChange,
        SplitReason::SpeakerChange,
        SplitReason::SpeakerChange,
        SplitReason::SegmentClose
      ],
      "three label changes and the segment close end the lines"
    );
    assert_eq!(
      events.iter().map(|turn| turn.start_ms).collect::<Vec<_>>(),
      vec![0, 560, 1160, 1760],
      "each turn starts at its leading pad frame"
    );
    assert_eq!(
      events
        .iter()
        .map(|turn| turn.gap_before_ms)
        .collect::<Vec<_>>(),
      vec![0, 120, 120, 120],
      "a 200 ms inter-turn gap keeps 40 ms of pad on each side"
    );
    assert!(
      events
        .windows(2)
        .all(|pair| pair[0].start_ms < pair[1].start_ms),
      "distinct starts: {events:?}"
    );
    let snapshot = manifest.snapshot();
    let interventions = &snapshot.tracks[0].interventions;
    assert_eq!(interventions.len(), 4, "four files on disk");
    for (position, item) in interventions.iter().enumerate() {
      let event = &events[position];
      assert_eq!(item.file, event.file);
      assert_eq!(item.speaker, event.speaker);
      assert!(item.finalized);
      let name = item.file.rsplit('/').next().unwrap_or_default();
      assert!(
        name.starts_with(&format!("{:06}_", event.turn_seq)),
        "turn_seq must be the WAV sequence: {name}"
      );
      assert!(
        fs::metadata(manifest.dir().join(&item.file)).is_ok(),
        "missing intervention {}",
        item.file
      );
    }
    assert_eq!(shared.interventions_opened(), 4);
    assert_eq!(shared.interventions_finished(), 4);
    assert!(shared.problem().is_none(), "{:?}", shared.problem());
    fs::remove_dir_all(root).unwrap();
  }

  /// A frame whose payload is unique to its index, so saved-intervention frames can be
  /// traced back to the source frames they were cut from.
  fn unique_bytes(index: u64) -> Vec<u8> {
    let amplitude = (((index % 997) as f32) / 997.0) * 0.8 - 0.4;
    let sample = (amplitude.clamp(-1.0, 1.0) * 32_767.0) as i16;
    let mut data = Vec::with_capacity(640);
    for _ in 0..320 {
      data.extend_from_slice(&sample.to_le_bytes());
    }
    data
  }

  fn unique_frame(index: u64, is_speech: bool) -> GateFrame {
    GateFrame {
      index,
      data: unique_bytes(index),
      is_speech,
    }
  }

  fn push_unique(splitter: &mut LiveSplitter, index: &mut u64, count: u64, is_speech: bool) {
    for _ in 0..count {
      splitter
        .push_frame(unique_frame(*index, is_speech))
        .unwrap();
      *index += 1;
    }
  }

  /// PCM frames of a written intervention, in order (canonical 44-byte WAV header).
  fn wav_frames(path: &Path) -> Vec<Vec<u8>> {
    let bytes = fs::read(path).unwrap();
    assert_eq!(&bytes[0..4], b"RIFF", "{}", path.display());
    let frame_bytes = 640usize;
    let pcm = &bytes[44..];
    assert_eq!(
      pcm.len() % frame_bytes,
      0,
      "partial frame in {}",
      path.display()
    );
    pcm
      .chunks(frame_bytes)
      .map(|chunk| chunk.to_vec())
      .collect()
  }

  /// A non-integral frame duration (11025 Hz x 20 ms = 221 samples = 20.045 ms) makes the
  /// byte-derived duration round down, so `start_ms + duration_ms` can sit 1 ms before the
  /// next frame's `start_ms`. A rotated continuation is still contiguous and must report
  /// `gap_before_ms = 0`, not the rounding artifact.
  #[test]
  fn provenance_fields_contiguous_gap_stays_zero_at_a_non_integral_frame_rate() {
    let root = temp_root("gap-rounding");
    let spec = SampleSpec {
      format: SampleFormat::S16Le,
      channels: 1,
      rate: 11_025,
    };
    let device = Device {
      name: "mic".to_string(),
      description: "Mic".to_string(),
      kind: DeviceKind::Input,
      sample_spec: Some(spec),
      raw_sample_spec: "s16le 1ch 11025Hz".to_string(),
      is_virtual_sink: false,
    };
    let started = Local
      .with_ymd_and_hms(2026, 12, 31, 14, 5, 9)
      .single()
      .unwrap();
    let manifest =
      Arc::new(ManifestStore::create(&root, &[device], started, &VadConfig::default()).unwrap());
    let track_id = manifest.snapshot().tracks[0].id.clone();
    let shared = Arc::new(TrackShared::new());
    let (tx, rx) = std::sync::mpsc::sync_channel(64);
    let config = DiarizationConfig {
      max_intervention_ms: 70,
      ..test_config()
    };
    let mut splitter = LiveSplitter::new(
      spec,
      20,
      Arc::new(BucketEmbedder),
      manifest.clone(),
      0,
      track_id,
      shared.clone(),
      config,
    )
    .with_turn_sink(channel_sink(tx));
    let frame_bytes = spec.frame_bytes_for_ms(20);
    let mut index = 0u64;
    for (count, is_speech) in [(24u64, false), (20u64, true)] {
      for _ in 0..count {
        splitter
          .push_frame(GateFrame {
            index,
            data: vec![0x40u8; frame_bytes],
            is_speech,
          })
          .unwrap();
        index += 1;
      }
    }
    splitter.end_segment().unwrap();

    let events: Vec<FinalizedTurn> = rx.try_iter().collect();
    assert!(events.len() > 1, "expected a rotation: {events:?}");
    let first = &events[0];
    let second = &events[1];
    assert_eq!(first.start_ms, 440, "{first:?}");
    assert_eq!(first.duration_ms, 60, "{first:?}");
    assert_eq!(
      second.start_ms,
      first.start_ms + first.duration_ms + 1,
      "the test must exercise the 1 ms double-floor gap: {second:?}"
    );
    assert_eq!(
      second.gap_before_ms, 0,
      "a rotated continuation is contiguous in frame units: {second:?}"
    );
    assert_eq!(first.split_reason, SplitReason::Rotation);
    assert!(
      events.iter().skip(1).all(|turn| turn.gap_before_ms == 0),
      "every continuation stays contiguous: {events:?}"
    );
    assert!(shared.problem().is_none(), "{:?}", shared.problem());
    fs::remove_dir_all(root).unwrap();
  }

  /// The inter-turn gap is split between the closing clip and the opening clip; the audio
  /// in between belongs to neither, and no gap frame may be written into both files.
  #[test]
  fn boundary_pad_never_writes_a_gap_frame_into_two_interventions() {
    let root = temp_root("pad-no-dup");
    let (manifest, track_id) = manifest_for(&root);
    let shared = Arc::new(TrackShared::new());
    let embedder = Arc::new(SequenceEmbedder {
      vectors: Mutex::new(vec![vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0]]),
    });
    let mut splitter = LiveSplitter::new(
      spec(),
      20,
      embedder,
      manifest.clone(),
      0,
      track_id,
      shared.clone(),
      test_config(),
    );
    let pad_frames = PAD_MS / 20;
    let mut index = 0u64;
    push_unique(&mut splitter, &mut index, 20, true);
    // A 400 ms gap: far wider than 2 * PAD_MS, so the middle of it is dropped by design.
    push_unique(&mut splitter, &mut index, 20, false);
    push_unique(&mut splitter, &mut index, 20, true);
    splitter.end_segment().unwrap();

    let interventions = &manifest.snapshot().tracks[0].interventions;
    assert_eq!(interventions.len(), 2, "{interventions:?}");
    let first = wav_frames(&manifest.dir().join(&interventions[0].file));
    let second = wav_frames(&manifest.dir().join(&interventions[1].file));
    let mut expected_first: Vec<Vec<u8>> = (0..20u64).map(unique_bytes).collect();
    expected_first.extend((20..20 + pad_frames).map(unique_bytes));
    let mut expected_second: Vec<Vec<u8>> = (40 - pad_frames..40u64).map(unique_bytes).collect();
    expected_second.extend((40..60u64).map(unique_bytes));
    assert_eq!(
      first, expected_first,
      "the closing clip keeps exactly its own audio plus the trailing pad"
    );
    assert_eq!(
      second, expected_second,
      "the opening clip starts at the leading pad, never inside the previous clip"
    );
    let duplicates: Vec<&Vec<u8>> = first
      .iter()
      .filter(|frame| second.contains(frame))
      .collect();
    assert!(
      duplicates.is_empty(),
      "a gap frame was written into two interventions"
    );
    assert_eq!(
      interventions[0].duration_ms.unwrap() + interventions[1].duration_ms.unwrap(),
      (40 + 2 * pad_frames) * 20,
      "only the two pads of the gap survive"
    );
    assert!(shared.problem().is_none(), "{:?}", shared.problem());
    fs::remove_dir_all(root).unwrap();
  }

  /// When the gap is shorter than the pad, every gap frame goes to exactly one clip: the
  /// closing clip absorbs what it can and the opening clip gets the remainder (here none),
  /// so the two clips together never hold more audio than the timeline contained.
  #[test]
  fn boundary_pad_grows_both_clips_by_the_expected_amount() {
    let root = temp_root("pad-amount");
    let (manifest, track_id) = manifest_for(&root);
    let shared = Arc::new(TrackShared::new());
    let embedder = Arc::new(SequenceEmbedder {
      vectors: Mutex::new(vec![vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0]]),
    });
    let config = DiarizationConfig {
      pad_ms: 400,
      ..test_config()
    };
    let mut splitter = LiveSplitter::new(
      spec(),
      20,
      embedder,
      manifest.clone(),
      0,
      track_id,
      shared.clone(),
      config,
    );
    let mut index = 0u64;
    push_unique(&mut splitter, &mut index, 20, true);
    // A 200 ms gap: the pause window, and shorter than the 400 ms pad.
    push_unique(&mut splitter, &mut index, 10, false);
    push_unique(&mut splitter, &mut index, 20, true);
    splitter.end_segment().unwrap();

    let interventions = &manifest.snapshot().tracks[0].interventions;
    assert_eq!(interventions.len(), 2, "{interventions:?}");
    assert_eq!(
      interventions[0].duration_ms.unwrap(),
      600,
      "the closing clip absorbs the whole 200 ms gap"
    );
    assert_eq!(
      interventions[1].duration_ms.unwrap(),
      400,
      "nothing is left of the gap for the opening clip"
    );
    let first = wav_frames(&manifest.dir().join(&interventions[0].file));
    let second = wav_frames(&manifest.dir().join(&interventions[1].file));
    assert_eq!(first.len() + second.len(), 50, "every frame counted once");
    let duplicates: Vec<&Vec<u8>> = first
      .iter()
      .filter(|frame| second.contains(frame))
      .collect();
    assert!(
      duplicates.is_empty(),
      "the whole-gap pad must not duplicate frames"
    );
    let unique: std::collections::HashSet<Vec<u8>> = first.into_iter().chain(second).collect();
    assert_eq!(
      unique.len(),
      50,
      "no frame may appear twice across the boundary"
    );
    assert!(shared.problem().is_none(), "{:?}", shared.problem());
    fs::remove_dir_all(root).unwrap();
  }

  /// Tripwire for the pad constant: the shipped value is the one the committed guardrail
  /// sweep selected. Change it only together with a re-run of the sweep documented in
  /// `tools/diarization/README.md` section 4 (metrics under `notes/tuning-outputs/`).
  #[test]
  fn boundary_pad_matches_the_sweep_guardrail_choice() {
    assert_eq!(
      PAD_MS, 40,
      "the 2027-01-01 pad sweep of 40 and 160 ms kept 40 ms (boundary F1 0.5295 vs 0.5227, \
       DER 0.0323 vs 0.0299, under-500 ms share 0.0131 vs 0.0037 for 40 vs 160 ms); re-run \
       python3 tools/diarization/pad_sweep.py --metrics-dir notes/tuning-outputs --pads 40,160 \
       before changing this"
    );
    const {
      assert!(
        PAD_MS < MIN_TURN_MS,
        "padding must stay smaller than the minimum turn"
      );
    };
  }
}
