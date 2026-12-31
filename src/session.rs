use crate::pulse::Device;
use crate::vad::VadConfig;
use anyhow::{Context, Result, bail};
use chrono::{DateTime, Local, SecondsFormat, Utc};
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

pub const MANIFEST_VERSION: u32 = 3;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VadManifest {
  pub frame_ms: u32,
  pub aggressiveness: u8,
  pub pre_roll_ms: u32,
  pub speech_start_ms: u32,
  pub silence_ms: u32,
  pub min_utterance_ms: u32,
  pub rms_floor: f64,
  pub trailing_trim_ms: u32,
}

impl From<&VadConfig> for VadManifest {
  fn from(config: &VadConfig) -> Self {
    Self {
      frame_ms: config.frame_ms,
      aggressiveness: config.aggressiveness,
      pre_roll_ms: config.pre_roll_ms,
      speech_start_ms: config.speech_start_ms,
      silence_ms: config.silence_ms,
      min_utterance_ms: config.min_utterance_ms,
      rms_floor: config.rms_floor,
      trailing_trim_ms: config.trailing_trim_ms,
    }
  }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChunkManifest {
  pub file: String,
  pub start_ms: u64,
  pub duration_ms: Option<u64>,
  pub data_bytes: u64,
  pub finalized: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct InterventionManifest {
  pub file: String,
  pub speaker: String,
  pub start_ms: u64,
  pub duration_ms: Option<u64>,
  pub data_bytes: u64,
  pub finalized: bool,
  pub confidence: Option<f64>,
  #[serde(default)]
  pub uncertain: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TrackManifest {
  pub id: String,
  pub kind: String,
  pub source_name: String,
  pub description: String,
  pub sample_rate: u32,
  pub channels: u16,
  pub sample_format: String,
  pub chunks: Vec<ChunkManifest>,
  #[serde(default)]
  pub interventions: Vec<InterventionManifest>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SessionManifest {
  pub version: u32,
  pub app: String,
  pub started_at: String,
  pub started_utc: String,
  pub session_dir: String,
  pub vad: VadManifest,
  pub tracks: Vec<TrackManifest>,
}

pub struct ManifestStore {
  dir: PathBuf,
  manifest_path: PathBuf,
  inner: Mutex<SessionManifest>,
}

impl ManifestStore {
  pub fn create(
    notes_root: &Path,
    devices: &[Device],
    started: DateTime<Local>,
    vad_config: &VadConfig,
  ) -> Result<Self> {
    vad_config.validate()?;
    if devices.is_empty() {
      bail!("cannot create a session without audio sources");
    }
    for device in devices {
      device.sample_spec()?;
    }
    fs::create_dir_all(notes_root)
      .with_context(|| format!("create notes directory {}", notes_root.display()))?;
    let dir = create_unique_session_dir(notes_root, &started)?;

    let build_result = (|| -> Result<Vec<TrackManifest>> {
      let mut tracks = Vec::with_capacity(devices.len());
      for (index, device) in devices.iter().enumerate() {
        let spec = device.sample_spec()?;
        let label = if device.description.is_empty() {
          &device.name
        } else {
          &device.description
        };
        let id = track_id(index, label);
        let track_dir = dir.join(&id);
        fs::create_dir(&track_dir)
          .with_context(|| format!("create track directory {}", track_dir.display()))?;
        tracks.push(TrackManifest {
          id,
          kind: device.kind.as_str().to_string(),
          source_name: device.name.clone(),
          description: device.description.clone(),
          sample_rate: spec.rate,
          channels: spec.channels,
          sample_format: spec.format.as_str().to_string(),
          chunks: Vec::new(),
          interventions: Vec::new(),
        });
      }
      Ok(tracks)
    })();

    let tracks = match build_result {
      Ok(tracks) => tracks,
      Err(error) => {
        let _ = fs::remove_dir_all(&dir);
        return Err(error);
      }
    };

    let manifest = SessionManifest {
      version: MANIFEST_VERSION,
      app: format!("d-notetaker {}", env!("CARGO_PKG_VERSION")),
      started_at: started.to_rfc3339_opts(SecondsFormat::Millis, false),
      started_utc: started
        .with_timezone(&Utc)
        .to_rfc3339_opts(SecondsFormat::Millis, true),
      session_dir: dir.display().to_string(),
      vad: VadManifest::from(vad_config),
      tracks,
    };
    let manifest_path = dir.join("manifest.json");
    if let Err(error) = write_manifest_atomic(&manifest_path, &manifest) {
      let _ = fs::remove_dir_all(&dir);
      return Err(error);
    }

    Ok(Self {
      dir,
      manifest_path,
      inner: Mutex::new(manifest),
    })
  }

  pub fn dir(&self) -> &Path {
    &self.dir
  }

  pub fn manifest_path(&self) -> &Path {
    &self.manifest_path
  }

  fn lock_manifest(&self) -> std::sync::MutexGuard<'_, SessionManifest> {
    self
      .inner
      .lock()
      .unwrap_or_else(|poisoned| poisoned.into_inner())
  }

  pub fn add_chunk(&self, track_index: usize, chunk: ChunkManifest) -> Result<usize> {
    let mut manifest = self.lock_manifest();
    let track = manifest
      .tracks
      .get_mut(track_index)
      .ok_or_else(|| anyhow::anyhow!("track index {track_index} out of range"))?;
    let chunk_index = track.chunks.len();
    track.chunks.push(chunk);
    write_manifest_atomic(&self.manifest_path, &manifest)?;
    Ok(chunk_index)
  }

  pub fn update_chunk(
    &self,
    track_index: usize,
    chunk_index: usize,
    duration_ms: Option<u64>,
    data_bytes: u64,
    finalized: bool,
  ) -> Result<()> {
    let mut manifest = self.lock_manifest();
    let track = manifest
      .tracks
      .get_mut(track_index)
      .ok_or_else(|| anyhow::anyhow!("track index {track_index} out of range"))?;
    let chunk = track
      .chunks
      .get_mut(chunk_index)
      .ok_or_else(|| anyhow::anyhow!("chunk index {chunk_index} out of range"))?;
    if let Some(duration_ms) = duration_ms {
      chunk.duration_ms = Some(duration_ms);
    }
    chunk.data_bytes = data_bytes;
    chunk.finalized = finalized;
    write_manifest_atomic(&self.manifest_path, &manifest)?;
    Ok(())
  }

  pub fn finish_chunk(
    &self,
    track_index: usize,
    chunk_index: usize,
    duration_ms: u64,
    data_bytes: u64,
  ) -> Result<()> {
    self.update_chunk(
      track_index,
      chunk_index,
      Some(duration_ms),
      data_bytes,
      true,
    )
  }

  pub fn add_intervention(
    &self,
    track_index: usize,
    intervention: InterventionManifest,
  ) -> Result<usize> {
    let mut manifest = self.lock_manifest();
    let track = manifest
      .tracks
      .get_mut(track_index)
      .ok_or_else(|| anyhow::anyhow!("track index {track_index} out of range"))?;
    let intervention_index = track.interventions.len();
    track.interventions.push(intervention);
    if let Err(error) = write_manifest_atomic(&self.manifest_path, &manifest) {
      manifest.tracks[track_index].interventions.pop();
      return Err(error);
    }
    Ok(intervention_index)
  }

  pub fn update_intervention(
    &self,
    track_index: usize,
    intervention_index: usize,
    duration_ms: Option<u64>,
    data_bytes: u64,
    finalized: bool,
  ) -> Result<()> {
    let mut manifest = self.lock_manifest();
    let track = manifest
      .tracks
      .get_mut(track_index)
      .ok_or_else(|| anyhow::anyhow!("track index {track_index} out of range"))?;
    let intervention = track
      .interventions
      .get_mut(intervention_index)
      .ok_or_else(|| anyhow::anyhow!("intervention index {intervention_index} out of range"))?;
    if let Some(duration_ms) = duration_ms {
      intervention.duration_ms = Some(duration_ms);
    }
    intervention.data_bytes = data_bytes;
    intervention.finalized = finalized;
    write_manifest_atomic(&self.manifest_path, &manifest)?;
    Ok(())
  }

  pub fn finish_intervention(
    &self,
    track_index: usize,
    intervention_index: usize,
    duration_ms: u64,
    data_bytes: u64,
  ) -> Result<()> {
    self.update_intervention(
      track_index,
      intervention_index,
      Some(duration_ms),
      data_bytes,
      true,
    )
  }

  pub fn flush(&self) -> Result<()> {
    let manifest = self.lock_manifest();
    write_manifest_atomic(&self.manifest_path, &manifest)
  }

  pub fn snapshot(&self) -> SessionManifest {
    self.lock_manifest().clone()
  }
}

pub fn slugify(description: &str) -> String {
  let mut slug = String::new();
  let mut last_was_dash = true;
  for ch in description.chars() {
    if ch.is_ascii_alphanumeric() {
      slug.push(ch.to_ascii_lowercase());
      last_was_dash = false;
    } else if !last_was_dash {
      slug.push('-');
      last_was_dash = true;
    }
  }
  let trimmed = slug.trim_matches('-');
  let mut result: String = trimmed.chars().take(40).collect();
  while result.ends_with('-') {
    result.pop();
  }
  if result.is_empty() {
    "track".to_string()
  } else {
    result
  }
}

pub fn track_id(index: usize, description: &str) -> String {
  format!("{:02}-{}", index + 1, slugify(description))
}

fn create_unique_session_dir(notes_root: &Path, started: &DateTime<Local>) -> Result<PathBuf> {
  let base = started.format("%Y-%m-%d_%H-%M-%S").to_string();
  for suffix in 1..=1000u32 {
    let name = if suffix == 1 {
      base.clone()
    } else {
      format!("{base}-{suffix}")
    };
    let candidate = notes_root.join(name);
    match fs::create_dir(&candidate) {
      Ok(()) => return Ok(candidate),
      Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
      Err(error) => {
        return Err(error)
          .with_context(|| format!("create session directory {}", candidate.display()));
      }
    }
  }
  bail!("could not allocate a unique session directory name for {base}");
}

fn write_manifest_atomic(path: &Path, manifest: &SessionManifest) -> Result<()> {
  let json = serde_json::to_vec_pretty(manifest).context("serialize session manifest")?;
  let tmp_path = path.with_file_name("manifest.json.tmp");
  {
    let mut file = File::create(&tmp_path)
      .with_context(|| format!("create temporary manifest {}", tmp_path.display()))?;
    file
      .write_all(&json)
      .and_then(|_| file.write_all(b"\n"))
      .with_context(|| format!("write temporary manifest {}", tmp_path.display()))?;
    file
      .sync_all()
      .with_context(|| format!("sync temporary manifest {}", tmp_path.display()))?;
  }
  fs::rename(&tmp_path, path).with_context(|| format!("replace manifest {}", path.display()))?;
  if let Some(parent) = path.parent()
    && let Ok(dir) = File::open(parent)
  {
    let _ = dir.sync_all();
  }
  Ok(())
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::pulse::{Device, DeviceKind, SampleFormat, SampleSpec};
  use chrono::TimeZone;
  use std::sync::atomic::{AtomicU64, Ordering};

  static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

  fn temp_dir(tag: &str) -> PathBuf {
    let n = NEXT_TEMP.fetch_add(1, Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!(
      "dnotetaker-session-{}-{}-{}",
      std::process::id(),
      tag,
      n
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
  }

  fn device(name: &str, description: &str, kind: DeviceKind) -> Device {
    Device {
      name: name.to_string(),
      description: description.to_string(),
      kind,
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

  #[test]
  fn slugify_and_track_ids_are_safe_and_bounded() {
    assert_eq!(slugify("Camera Mono (USB)"), "camera-mono-usb");
    assert_eq!(slugify("  ---  "), "track");
    assert_eq!(
      slugify("Radeon HD Audio Controller Digital Stereo (HDMI)"),
      "radeon-hd-audio-controller-digital-stere"
    );
    assert_eq!(track_id(0, "Camera Mono"), "01-camera-mono");
    assert_eq!(track_id(11, "Camera Mono"), "12-camera-mono");
  }

  #[test]
  fn manifest_store_creates_layout_and_persists_chunks() {
    let root = temp_dir("layout");
    let devices = vec![
      device("mic-source", "Camera Mono", DeviceKind::Input),
      device("sink.monitor", "HDMI Out", DeviceKind::Output),
    ];
    let store =
      ManifestStore::create(&root, &devices, started_time(), &VadConfig::default()).unwrap();
    assert_eq!(store.dir(), root.join("2026-12-31_14-05-09"));
    assert!(store.dir().join("01-camera-mono").is_dir());
    assert!(store.dir().join("02-hdmi-out").is_dir());
    assert!(store.manifest_path().is_file());
    assert!(!store.dir().join("manifest.json.tmp").exists());

    let manifest = store.snapshot();
    assert_eq!(manifest.version, MANIFEST_VERSION);
    assert_eq!(manifest.tracks.len(), 2);
    assert_eq!(manifest.tracks[0].kind, "input");
    assert_eq!(manifest.tracks[1].source_name, "sink.monitor");
    assert_eq!(manifest.vad.pre_roll_ms, 400);
    assert_eq!(manifest.vad.speech_start_ms, 100);
    assert_eq!(manifest.vad.silence_ms, 700);
    assert_eq!(manifest.vad.min_utterance_ms, 300);
    assert_eq!(manifest.vad.trailing_trim_ms, 200);
    assert_eq!(manifest.vad.rms_floor, 0.008);
    assert_eq!(manifest.vad.aggressiveness, 2);
    assert!(manifest.started_at.contains("2026-12-31T14:05:09"));
    assert!(manifest.started_utc.ends_with('Z'));

    let chunk_index = store
      .add_chunk(
        0,
        ChunkManifest {
          file: "01-camera-mono/000001_000000000ms.wav".to_string(),
          start_ms: 0,
          duration_ms: None,
          data_bytes: 0,
          finalized: false,
        },
      )
      .unwrap();
    assert_eq!(chunk_index, 0);
    store.finish_chunk(0, chunk_index, 1234, 7890).unwrap();

    let on_disk: SessionManifest =
      serde_json::from_slice(&fs::read(store.manifest_path()).unwrap()).unwrap();
    assert_eq!(on_disk, store.snapshot());
    let chunk = &on_disk.tracks[0].chunks[0];
    assert_eq!(chunk.duration_ms, Some(1234));
    assert_eq!(chunk.data_bytes, 7890);
    assert!(chunk.finalized);
    fs::remove_dir_all(root).unwrap();
  }

  #[test]
  fn second_session_in_same_second_gets_suffix() {
    let root = temp_dir("collision");
    let devices = [device("mic", "Mic", DeviceKind::Input)];
    let first =
      ManifestStore::create(&root, &devices, started_time(), &VadConfig::default()).unwrap();
    let second =
      ManifestStore::create(&root, &devices, started_time(), &VadConfig::default()).unwrap();
    assert!(first.dir().ends_with("2026-12-31_14-05-09"));
    assert!(second.dir().ends_with("2026-12-31_14-05-09-2"));
    assert!(first.dir().exists() && second.dir().exists());
    fs::remove_dir_all(root).unwrap();
  }

  #[test]
  fn unsupported_device_is_rejected_before_session_is_created() {
    let root = temp_dir("unsupported");
    let mut bad = device("weird", "Weird", DeviceKind::Input);
    bad.sample_spec = None;
    bad.raw_sample_spec = "u8 1ch 8000Hz".to_string();
    let error = match ManifestStore::create(&root, &[bad], started_time(), &VadConfig::default()) {
      Ok(_) => panic!("expected unsupported device error"),
      Err(error) => error,
    };
    assert!(error.to_string().contains("unsupported sample format"));
    assert_eq!(fs::read_dir(&root).unwrap().count(), 0);
    fs::remove_dir_all(root).unwrap();
  }
  #[test]
  fn manifest_write_failure_keeps_memory_and_heals_on_next_flush() {
    let root = temp_dir("manifest-failure");
    let device = device("mic", "Mic", DeviceKind::Input);
    let store =
      ManifestStore::create(&root, &[device], started_time(), &VadConfig::default()).unwrap();
    let tmp_path = store.dir().join("manifest.json.tmp");
    fs::create_dir(&tmp_path).unwrap();
    let error = store
      .add_chunk(
        0,
        ChunkManifest {
          file: "01-mic/000001_000000000ms.wav".to_string(),
          start_ms: 0,
          duration_ms: None,
          data_bytes: 0,
          finalized: false,
        },
      )
      .unwrap_err();
    assert!(error.to_string().contains("manifest.json.tmp"));
    assert_eq!(store.snapshot().tracks[0].chunks.len(), 1);
    fs::remove_dir(&tmp_path).unwrap();
    store.flush().unwrap();
    let on_disk: SessionManifest =
      serde_json::from_slice(&fs::read(store.manifest_path()).unwrap()).unwrap();
    assert_eq!(on_disk.tracks[0].chunks.len(), 1);
    store.update_chunk(0, 0, Some(20), 640, true).unwrap();
    let on_disk: SessionManifest =
      serde_json::from_slice(&fs::read(store.manifest_path()).unwrap()).unwrap();
    assert_eq!(on_disk.tracks[0].chunks[0].duration_ms, Some(20));
    assert!(on_disk.tracks[0].chunks[0].finalized);
    fs::remove_dir_all(root).unwrap();
  }
  #[test]
  fn manifest_store_persists_interventions() {
    let root = temp_dir("interventions");
    let device = device("mic-source", "Camera Mono", DeviceKind::Input);
    let store =
      ManifestStore::create(&root, &[device], started_time(), &VadConfig::default()).unwrap();
    let index = store
      .add_intervention(
        0,
        InterventionManifest {
          file: "01-camera-mono/interventions/000001_S1_000000000ms.wav".to_string(),
          speaker: "S1".to_string(),
          start_ms: 0,
          duration_ms: None,
          data_bytes: 0,
          finalized: false,
          confidence: Some(1.0),
          uncertain: false,
        },
      )
      .unwrap();
    assert_eq!(index, 0);
    store
      .update_intervention(0, index, Some(120), 3840, false)
      .unwrap();
    store.finish_intervention(0, index, 340, 10880).unwrap();
    let on_disk: SessionManifest =
      serde_json::from_slice(&fs::read(store.manifest_path()).unwrap()).unwrap();
    assert_eq!(on_disk.version, MANIFEST_VERSION);
    let intervention = &on_disk.tracks[0].interventions[0];
    assert_eq!(intervention.speaker, "S1");
    assert_eq!(intervention.start_ms, 0);
    assert_eq!(intervention.duration_ms, Some(340));
    assert_eq!(intervention.data_bytes, 10880);
    assert!(intervention.finalized);
    assert_eq!(intervention.confidence, Some(1.0));
    fs::remove_dir_all(root).unwrap();
  }
  #[test]
  fn failed_intervention_manifest_add_rolls_back_memory() {
    let root = temp_dir("intervention-failure");
    let device = device("mic", "Mic", DeviceKind::Input);
    let store =
      ManifestStore::create(&root, &[device], started_time(), &VadConfig::default()).unwrap();
    let tmp_path = store.dir().join("manifest.json.tmp");
    fs::create_dir(&tmp_path).unwrap();
    let error = store
      .add_intervention(
        0,
        InterventionManifest {
          file: "01-mic/interventions/000001_S1_000000000ms.wav".to_string(),
          speaker: "S1".to_string(),
          start_ms: 0,
          duration_ms: None,
          data_bytes: 0,
          finalized: false,
          confidence: None,
          uncertain: false,
        },
      )
      .unwrap_err();
    assert!(error.to_string().contains("manifest.json.tmp"));
    assert!(store.snapshot().tracks[0].interventions.is_empty());
    fs::remove_dir(&tmp_path).unwrap();
    store.flush().unwrap();
    let on_disk: SessionManifest =
      serde_json::from_slice(&fs::read(store.manifest_path()).unwrap()).unwrap();
    assert!(on_disk.tracks[0].interventions.is_empty());
    fs::remove_dir_all(root).unwrap();
  }
}
