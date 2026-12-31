use crate::pulse::{Device, SampleSpec};
use crate::session::{ChunkManifest, ManifestStore};
use crate::vad::{GateDecision, VadConfig, VadGate, rms_dbfs};
use crate::wav::{MAX_CHUNK_BYTES, MAX_CHUNK_DURATION_MS, WavChunkWriter};
use anyhow::{Context, Result, anyhow, bail};
use chrono::{DateTime, Local};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const PAREC_LATENCY_MSEC: u32 = 20;
const READ_BUFFER_BYTES: usize = 8192;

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
  bytes_saved: AtomicU64,
  problem: Mutex<Option<String>>,
}

impl TrackShared {
  fn new() -> Self {
    Self {
      state: AtomicU8::new(TrackState::Starting as u8),
      active: AtomicBool::new(false),
      frames_seen: AtomicU64::new(0),
      chunks_opened: AtomicU64::new(0),
      chunks_finished: AtomicU64::new(0),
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

  pub fn problem(&self) -> Option<String> {
    self
      .problem
      .lock()
      .unwrap_or_else(|poisoned| poisoned.into_inner())
      .clone()
  }

  fn set_problem(&self, message: impl Into<String>) {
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

pub struct Recorder {
  manifest: Arc<ManifestStore>,
  tracks: Vec<TrackInfo>,
  workers: Vec<Worker>,
  started: Instant,
  stop_flag: Arc<AtomicBool>,
  stopped: bool,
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

    let mut workers: Vec<Worker> = Vec::with_capacity(devices.len());
    let mut tracks: Vec<TrackInfo> = Vec::with_capacity(devices.len());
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

      let manifest_for_worker = manifest.clone();
      let stop_for_worker = stop_flag.clone();
      let shared_for_worker = shared.clone();
      let spec_for_worker = spec;
      let vad_for_worker = vad_config.clone();
      let id_for_worker = track_id.clone();
      let spawn_result = thread::Builder::new()
        .name(format!("track-{track_index}"))
        .spawn(move || {
          let result = run_track_worker(
            stdout,
            &spec_for_worker,
            track_index,
            &id_for_worker,
            &manifest_for_worker,
            &shared_for_worker,
            &vad_for_worker,
            &stop_for_worker,
          );
          if let Err(error) = result {
            shared_for_worker.fail(format!("{error:#}"));
          } else if shared_for_worker.state() != TrackState::Error {
            shared_for_worker.set_active(false);
            shared_for_worker.set_state(TrackState::Stopped);
          }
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
      started: Instant::now(),
      stop_flag,
      stopped: false,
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

  pub fn tracks(&self) -> &[TrackInfo] {
    &self.tracks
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
  frames_pushed: u64,
  next_chunk_number: u64,
  active_chunk: Option<ActiveChunk>,
  limits: ChunkLimits,
  last_progress_update: Instant,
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
  ) -> Self {
    let frame_samples = ((spec.rate as u64 * vad_config.frame_ms as u64) + 500) / 1000;
    Self {
      track_index,
      track_id,
      track_dir,
      spec,
      frame_samples: frame_samples.max(1),
      manifest,
      shared,
      gate: VadGate::new(vad_config.clone()),
      frames_pushed: 0,
      next_chunk_number: 1,
      active_chunk: None,
      limits,
      last_progress_update: Instant::now(),
    }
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

  fn finish_active(&mut self) -> Result<()> {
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
    let frame_index = self.frames_pushed;
    self.frames_pushed += 1;
    self.shared.frames_seen.fetch_add(1, Ordering::Relaxed);
    let level = rms_dbfs(self.spec.format, &frame);
    match self.gate.push(frame, level) {
      GateDecision::Dropped => {
        self.shared.set_active(false);
      }
      GateDecision::Start {
        first_frame_index,
        frames,
      } => {
        if let Some(chunk) = self.active_chunk.take() {
          self.finish_chunk(chunk)?;
        }
        self.shared.set_active(true);
        let chunk = self.open_chunk(first_frame_index)?;
        self.active_chunk = Some(chunk);
        for (offset, buffered) in frames.into_iter().enumerate() {
          let index = first_frame_index + offset as u64;
          self.rotate_if_needed(index, buffered.len())?;
          self.write_frame_to_active(&buffered)?;
        }
      }
      GateDecision::Continue { frame } => {
        self.rotate_if_needed(frame_index, frame.len())?;
        self.write_frame_to_active(&frame)?;
      }
      GateDecision::ContinueAndClose { frame } => {
        self.rotate_if_needed(frame_index, frame.len())?;
        self.write_frame_to_active(&frame)?;
        if let Some(chunk) = self.active_chunk.take() {
          self.finish_chunk(chunk)?;
        }
        self.shared.set_active(false);
      }
    }
    Ok(())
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
) -> Result<()> {
  run_track_worker_with_limits(
    reader,
    spec,
    track_index,
    track_id,
    manifest,
    shared,
    vad_config,
    stop_flag,
    ChunkLimits::default(),
  )
}

#[allow(clippy::too_many_arguments)]
fn run_track_worker_with_limits<R: Read>(
  mut reader: R,
  spec: &SampleSpec,
  track_index: usize,
  track_id: &str,
  manifest: &ManifestStore,
  shared: &TrackShared,
  vad_config: &VadConfig,
  stop_flag: &AtomicBool,
  limits: ChunkLimits,
) -> Result<()> {
  vad_config.validate()?;
  let block_align = spec.block_align() as usize;
  let frame_samples = (((spec.rate as u64 * vad_config.frame_ms as u64) + 500) / 1000).max(1);
  let frame_bytes = frame_samples as usize * block_align;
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
  );
  let mut pending: Vec<u8> = Vec::with_capacity(frame_bytes + READ_BUFFER_BYTES);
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
  use crate::pulse::{DeviceKind, SampleFormat};
  use crate::session::ManifestStore;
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

  fn test_vad() -> VadConfig {
    VadConfig {
      frame_ms: 20,
      pre_roll_ms: 100,
      post_roll_ms: 100,
      trigger_dbfs: -50.0,
      release_dbfs: -55.0,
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
  fn worker_skips_silence_and_writes_pre_and_post_roll_chunks() {
    let root = temp_dir("gating");
    let device = device("mic-source", "Camera Mono");
    let manifest = ManifestStore::create(
      &root,
      std::slice::from_ref(&device),
      started_time(),
      &test_vad(),
    )
    .unwrap();
    let track_id = manifest.snapshot().tracks[0].id.clone();
    let shared = TrackShared::new();
    let stop_flag = AtomicBool::new(true);

    let spec = SampleSpec {
      format: SampleFormat::S16Le,
      channels: 1,
      rate: 16000,
    };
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

    run_track_worker(
      Cursor::new(pcm),
      &spec,
      0,
      &track_id,
      &manifest,
      &shared,
      &test_vad(),
      &stop_flag,
    )
    .unwrap();

    assert!(!shared.is_active());
    assert_eq!(shared.chunks_opened(), 2);
    assert_eq!(shared.chunks_finished(), 2);
    assert_eq!(shared.bytes_saved(), 85 * 640 + 30 * 640);
    assert!(shared.problem().is_none());

    let snapshot = manifest.snapshot();
    let chunks = &snapshot.tracks[0].chunks;
    assert_eq!(chunks.len(), 2);
    assert_eq!(chunks[0].start_ms, 1900);
    assert_eq!(chunks[0].duration_ms, Some(1700));
    assert_eq!(chunks[0].data_bytes, 85 * 640);
    assert!(chunks[0].finalized);
    assert_eq!(chunks[1].start_ms, 7400);
    assert_eq!(chunks[1].duration_ms, Some(600));
    assert_eq!(chunks[1].data_bytes, 30 * 640);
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
    let spec = SampleSpec {
      format: SampleFormat::S16Le,
      channels: 1,
      rate: 16000,
    };
    let mut pcm = Vec::new();
    for _ in 0..50 {
      pcm.extend_from_slice(&s16_frame(0, 320));
    }
    run_track_worker(
      Cursor::new(pcm),
      &spec,
      0,
      &track_id,
      &manifest,
      &shared,
      &VadConfig::default(),
      &stop_flag,
    )
    .unwrap();
    assert_eq!(shared.chunks_opened(), 0);
    assert_eq!(shared.bytes_saved(), 0);
    assert!(manifest.snapshot().tracks[0].chunks.is_empty());
    let track_dir = manifest.dir().join(&track_id);
    assert_eq!(fs::read_dir(track_dir).unwrap().count(), 0);
    fs::remove_dir_all(root).unwrap();
  }

  #[test]
  fn worker_rotates_chunk_at_max_duration() {
    let root = temp_dir("rotation");
    let device = device("mic-source", "Camera Mono");
    let vad = VadConfig {
      frame_ms: 20,
      pre_roll_ms: 20,
      post_roll_ms: 20,
      trigger_dbfs: -50.0,
      release_dbfs: -55.0,
    };
    let manifest =
      ManifestStore::create(&root, std::slice::from_ref(&device), started_time(), &vad).unwrap();
    let track_id = manifest.snapshot().tracks[0].id.clone();
    let shared = TrackShared::new();
    let stop_flag = AtomicBool::new(true);
    let spec = SampleSpec {
      format: SampleFormat::S16Le,
      channels: 1,
      rate: 16000,
    };
    let frame = s16_frame(4096, 320);
    let total_frames = 15_005usize;
    let mut pcm = Vec::with_capacity(total_frames * frame.len());
    for _ in 0..total_frames {
      pcm.extend_from_slice(&frame);
    }
    run_track_worker(
      Cursor::new(pcm),
      &spec,
      0,
      &track_id,
      &manifest,
      &shared,
      &vad,
      &stop_flag,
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
  fn worker_reports_unexpected_eof_but_keeps_finalized_chunk() {
    let root = temp_dir("eof");
    let device = device("mic-source", "Camera Mono");
    let manifest = ManifestStore::create(
      &root,
      std::slice::from_ref(&device),
      started_time(),
      &test_vad(),
    )
    .unwrap();
    let track_id = manifest.snapshot().tracks[0].id.clone();
    let shared = TrackShared::new();
    let stop_flag = AtomicBool::new(false);
    let spec = SampleSpec {
      format: SampleFormat::S16Le,
      channels: 1,
      rate: 16000,
    };
    let mut pcm = Vec::new();
    for _ in 0..3 {
      pcm.extend_from_slice(&s16_frame(8192, 320));
    }
    let error = run_track_worker(
      Cursor::new(pcm),
      &spec,
      0,
      &track_id,
      &manifest,
      &shared,
      &test_vad(),
      &stop_flag,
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
  fn worker_uses_actual_bytes_for_partial_final_frame_duration() {
    let root = temp_dir("partial");
    let device = device("mic-source", "Camera Mono");
    let manifest = ManifestStore::create(
      &root,
      std::slice::from_ref(&device),
      started_time(),
      &test_vad(),
    )
    .unwrap();
    let track_id = manifest.snapshot().tracks[0].id.clone();
    let shared = TrackShared::new();
    let stop_flag = AtomicBool::new(true);
    let spec = SampleSpec {
      format: SampleFormat::S16Le,
      channels: 1,
      rate: 16000,
    };
    let mut pcm = Vec::new();
    for _ in 0..3 {
      pcm.extend_from_slice(&s16_frame(8192, 320));
    }
    pcm.extend_from_slice(&s16_frame(8192, 50));
    run_track_worker(
      Cursor::new(pcm),
      &spec,
      0,
      &track_id,
      &manifest,
      &shared,
      &test_vad(),
      &stop_flag,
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
    let vad = VadConfig {
      frame_ms: 20,
      pre_roll_ms: 20,
      post_roll_ms: 20,
      trigger_dbfs: -50.0,
      release_dbfs: -55.0,
    };
    let manifest =
      ManifestStore::create(&root, std::slice::from_ref(&device), started_time(), &vad).unwrap();
    let track_id = manifest.snapshot().tracks[0].id.clone();
    let shared = TrackShared::new();
    let stop_flag = AtomicBool::new(true);
    let spec = SampleSpec {
      format: SampleFormat::S16Le,
      channels: 1,
      rate: 16000,
    };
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
    run_track_worker_with_limits(
      Cursor::new(pcm),
      &spec,
      0,
      &track_id,
      &manifest,
      &shared,
      &vad,
      &stop_flag,
      limits,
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
    let vad = test_vad();
    let manifest =
      ManifestStore::create(&root, std::slice::from_ref(&device), started_time(), &vad).unwrap();
    let track_id = manifest.snapshot().tracks[0].id.clone();
    let shared = TrackShared::new();
    let spec = SampleSpec {
      format: SampleFormat::S16Le,
      channels: 1,
      rate: 16000,
    };
    let limits = ChunkLimits {
      max_duration_ms: 300_000,
      max_bytes: 256 * 1024 * 1024,
      progress_interval: Duration::ZERO,
    };
    let mut state = TrackWorkerState::new_with_limits(
      0,
      &track_id,
      manifest.dir().join(&track_id),
      spec,
      &manifest,
      &shared,
      &vad,
      limits,
    );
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
}
