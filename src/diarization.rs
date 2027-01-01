use crate::pulse::SampleSpec;
use crate::recorder::TrackShared;
use crate::session::{InterventionManifest, ManifestStore};
use crate::speakers::{SpeakerMatch, SpeakerStore};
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
pub const THRESHOLD_ID: f32 = 0.55;
pub const THRESHOLD_NEW: f32 = 0.45;
pub const MIN_NEW_SPEAKER_MS: u64 = 1000;
pub const MAX_PROTOTYPES: usize = 16;
pub const MIN_NEW_SPEAKER_ISLANDS: usize = 2;
pub const SINGLE_ISLAND_MINT_MS: u64 = 3000;
pub const PENDING_MATCH_THRESHOLD: f32 = 0.45;
pub const SHORT_ASSIGN_FLOOR: f32 = 0.05;
/// How many cluster prototypes are compared against the enrolled speaker store when a
/// turn is published. Keeps the store comparison at O(4 x store vectors) per turn.
pub const MAX_IDENTITY_PROTOTYPES: usize = 4;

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
  start_ms: u64,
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

  /// Best enrolled-profile match for one local label, from that cluster's most recent
  /// prototypes (at most [`MAX_IDENTITY_PROTOTYPES`]). Runs on the diarizer thread, so
  /// the transcript worker never re-embeds or re-compares.
  fn matched_identity(&self, label: &str) -> Option<SpeakerMatch> {
    let store = self.speaker_store.as_ref()?;
    let cluster = self
      .clusters
      .iter()
      .find(|cluster| cluster.label == label)?;
    let keep = cluster.prototypes.len().min(MAX_IDENTITY_PROTOTYPES);
    if keep == 0 {
      return None;
    }
    let prototypes = cluster.prototypes[cluster.prototypes.len() - keep..].to_vec();
    store.best_match(&prototypes)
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
    self.finalize_current_turn(trailing_pad)?;
    self.gap_buffer.clear();
    self.trailing_non_speech.clear();
    self.gap_before_island.clear();
    self.island.clear();
    self.island_speech_frames = 0;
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
    self.clusters.push(SpeakerCluster {
      label: label.clone(),
      prototypes,
    });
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

    self.finalize_current_turn(trailing_pad)?;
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
      start_ms,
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
        self.finish_turn_writer(old)?;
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
    Ok(())
  }

  fn finish_turn_writer(&mut self, turn: ActiveTurn) -> Result<()> {
    let label = turn.label.clone();
    let data_bytes = match turn.writer {
      Some(writer) => writer.finish()?,
      None => turn.data_bytes,
    };
    let duration_ms = bytes_to_ms(data_bytes, &self.spec);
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
      let identity = self.matched_identity(&label);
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
      };
      sink.publish(&event);
    }
    if let Some(shared) = &self.shared {
      shared.intervention_finished();
    }
    Ok(())
  }

  fn finalize_current_turn(&mut self, trailing_pad: Vec<GateFrame>) -> Result<()> {
    if self.current_turn.is_none() {
      return Ok(());
    }
    if !trailing_pad.is_empty() {
      let mut frames = trailing_pad;
      self.write_turn_frames(&mut frames)?;
    }
    if let Some(turn) = self.current_turn.take() {
      self.finish_turn_writer(turn)?;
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
    assert!(shared.problem().is_none(), "{:?}", shared.problem());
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
}
