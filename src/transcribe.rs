//! ASR engine for the live transcript: pinned GGUF model resolution and verification,
//! native PCM to 16 kHz mono conversion, and the parakeet-ultra transcriber behind a
//! testable seam. Transcription is always best effort: raw capture never waits on it.

use std::borrow::Cow;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail, ensure};
use sha2::{Digest, Sha256};
use transcribe_cpp::{
  Backend, LangIdOptions, LangIdResult, LangIdSession, LangIdSessionOptions, Model, ModelOptions,
  RunOptions, Session, SessionOptions,
};

use crate::pulse::{SampleFormat, SampleSpec};
use crate::vad::decode_sample;
use crate::wav::MAX_CHUNK_BYTES;

/// Parakeet consumes 16 kHz mono float PCM; the VAD path already downsamples to the
/// same rate for detection.
pub const ASR_SAMPLE_RATE: u32 = 16_000;
/// CPU budget (AGENTS.md): ASR inference gets 4 threads and language ID 2, always
/// fewer than the machine's cores so `parec` workers and diarization keep priority.
pub const ASR_N_THREADS: i32 = 4;
pub const LANGID_N_THREADS: i32 = 2;

/// Environment overrides for the pinned GGUF assets.
pub const ASR_MODEL_ENV: &str = "DNOTETAKER_ASR_MODEL";
pub const LANGID_MODEL_ENV: &str = "DNOTETAKER_LANGID_MODEL";

/// Hard input bound for one transcription call: 20 minutes of audio, far above the
/// diarizer's 10 s island cap, so a bad `data` length can never turn into an
/// unbounded conversion.
pub const MAX_ASR_INPUT_MS: u64 = 20 * 60 * 1_000;

/// Languages this deployment is meant to serve. Restricting the language-ID *decision*
/// to this set was measured on the real intervention corpus and changed nothing that
/// reaches the transcript (a turn the open set already called `en`/`es` never changes its
/// label, and the turns it would re-label are ones with no recognizable text), so the
/// reported label stays the model's honest open-set top-1 and this set only defines the
/// in-scope probability mass recorded beside it: a mass near 0.0 means the turn probably
/// belongs to neither language, near 1.0 that it clearly does.
pub const IN_SCOPE_LANGUAGES: &[&str] = &["en", "es"];

/// One pinned GGUF asset: where it may be found and what it must be.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GgufSpec {
  pub filename: &'static str,
  pub env_var: &'static str,
  /// Hugging Face repository whose local cache snapshot is the last fallback.
  pub hf_repo: &'static str,
  pub size_bytes: u64,
  pub sha256: &'static str,
}

/// Pinned parakeet-ultra (variant `tdt-0.6b-ultra`), the same GGUF STT-TTS used.
pub const PARAKEET_ULTRA: GgufSpec = GgufSpec {
  filename: "parakeet-ultra-Q8_0.gguf",
  env_var: ASR_MODEL_ENV,
  hf_repo: "handy-computer/parakeet-ultra-gguf",
  size_bytes: 740_363_168,
  sha256: "007a59761e9258779f189df396b50d12b83bb5b79e66df4b955c230d2f2a0a59",
};

/// Pinned voxlingua107 ECAPA language-ID GGUF.
pub const LANG_ID_VOXLINGUA107: GgufSpec = GgufSpec {
  filename: "lang-id-voxlingua107-ecapa-Q8_0.gguf",
  env_var: LANGID_MODEL_ENV,
  hf_repo: "handy-computer/lang-id-voxlingua107-ecapa-gguf",
  size_bytes: 26_693_632,
  sha256: "063e6cb0af3d53085fc7d68356dfde5ecee2ffa7bc79855f7e4ff930081bfe3a",
};

/// Explicit model paths, normally read once from the environment at startup so unit
/// tests stay hermetic (edition 2024 makes process env mutation unsafe).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModelOverrides {
  pub asr: Option<PathBuf>,
  pub langid: Option<PathBuf>,
}

impl ModelOverrides {
  pub fn from_env() -> Self {
    Self {
      asr: env_path(ASR_MODEL_ENV),
      langid: env_path(LANGID_MODEL_ENV),
    }
  }
}

fn env_path(name: &str) -> Option<PathBuf> {
  match std::env::var_os(name) {
    Some(value) if !value.is_empty() => Some(PathBuf::from(value)),
    _ => None,
  }
}

fn hf_cache_roots_from(get: impl Fn(&str) -> Option<std::ffi::OsString>) -> Vec<PathBuf> {
  let non_empty = |name: &str| get(name).filter(|value| !value.is_empty());
  let mut roots = Vec::new();
  if let Some(value) = non_empty("HF_HUB_CACHE") {
    roots.push(PathBuf::from(value));
  }
  if let Some(value) = non_empty("HUGGINGFACE_HUB_CACHE") {
    roots.push(PathBuf::from(value));
  }
  if let Some(value) = non_empty("HF_HOME") {
    roots.push(PathBuf::from(value).join("hub"));
  }
  if let Some(value) = non_empty("XDG_CACHE_HOME") {
    roots.push(PathBuf::from(value).join("huggingface/hub"));
  }
  if let Some(home) = non_empty("HOME") {
    roots.push(PathBuf::from(home).join(".cache/huggingface/hub"));
  }
  roots
}

pub(crate) fn hf_cache_roots() -> Vec<PathBuf> {
  hf_cache_roots_from(|name| std::env::var_os(name))
}

/// Hugging Face cache directory name for a repo: `models--<org>--<repo>`.
fn hf_repo_dir(repo: &str) -> String {
  format!("models--{}", repo.replace('/', "--"))
}

/// Newest snapshot of `filename` under `snapshots/<commit>/`, newest mtime first.
fn newest_snapshot_file(snapshots: &Path, filename: &str) -> Option<PathBuf> {
  let entries = fs::read_dir(snapshots).ok()?;
  let mut dirs: Vec<PathBuf> = entries
    .filter_map(|entry| entry.ok().map(|entry| entry.path()))
    .filter(|path| path.is_dir())
    .collect();
  dirs.sort_by_key(|path| {
    let mtime = fs::metadata(path)
      .and_then(|meta| meta.modified())
      .unwrap_or(SystemTime::UNIX_EPOCH);
    (mtime, path.clone())
  });
  dirs
    .iter()
    .rev()
    .map(|dir| dir.join(filename))
    .find(|candidate| candidate.is_file())
}

/// Resolution order: explicit override, `models_dir/<filename>`, then Hugging Face
/// cache snapshots. Never downloads: a missing model is an error the caller turns
/// into a warning that disables transcription.
pub fn resolve_model(
  spec: &GgufSpec,
  override_path: Option<&Path>,
  models_dir: &Path,
) -> Result<PathBuf> {
  resolve_model_with_roots(spec, override_path, models_dir, &hf_cache_roots())
}

pub(crate) fn resolve_model_with_roots(
  spec: &GgufSpec,
  override_path: Option<&Path>,
  models_dir: &Path,
  hf_roots: &[PathBuf],
) -> Result<PathBuf> {
  if let Some(path) = override_path {
    ensure!(
      path.is_file(),
      "{} points at {}, which is not a file",
      spec.env_var,
      path.display()
    );
    return Ok(path.to_path_buf());
  }
  let local = models_dir.join(spec.filename);
  if local.is_file() {
    return Ok(local);
  }
  for root in hf_roots {
    let snapshots = root.join(hf_repo_dir(spec.hf_repo)).join("snapshots");
    if let Some(found) = newest_snapshot_file(&snapshots, spec.filename) {
      return Ok(found);
    }
  }
  bail!(
    "no {} model found: place it in {}, pre-fetch it into the Hugging Face cache, \
     or set {} to its path",
    spec.filename,
    models_dir.display(),
    spec.env_var
  );
}

fn default_stamp_dir() -> Option<PathBuf> {
  if let Some(cache) = std::env::var_os("XDG_CACHE_HOME") {
    return Some(PathBuf::from(cache).join("d-notetaker/model-checks"));
  }
  std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache/d-notetaker/model-checks"))
}

/// Bytes read from each end for the stamp fingerprint. The fingerprint is not the security
/// boundary (the pinned sha256 is): it stops a *stale* stamp from vouching for a model
/// swapped in at the same path while keeping the same size and mtime.
const FINGERPRINT_EDGE_BYTES: u64 = 64 * 1024;

fn hex_digest(bytes: impl AsRef<[u8]>) -> String {
  bytes
    .as_ref()
    .iter()
    .map(|byte| format!("{byte:02x}"))
    .collect()
}

/// sha256 over the first and last [`FINGERPRINT_EDGE_BYTES`] of a file: cheap enough to do
/// on every start, enough to notice a whole-file replacement.
fn content_fingerprint(path: &Path) -> Result<String> {
  use std::io::Seek;
  let mut file = fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
  let len = file
    .metadata()
    .with_context(|| format!("stat {}", path.display()))?
    .len();
  let edge = FINGERPRINT_EDGE_BYTES.min(len) as usize;
  let mut hasher = Sha256::new();
  let mut buffer = vec![0u8; edge];
  file
    .read_exact(&mut buffer)
    .with_context(|| format!("read head of {}", path.display()))?;
  hasher.update(&buffer);
  if len > FINGERPRINT_EDGE_BYTES {
    let tail = FINGERPRINT_EDGE_BYTES.min(len - edge as u64) as usize;
    file
      .seek(std::io::SeekFrom::End(-(tail as i64)))
      .with_context(|| format!("seek tail of {}", path.display()))?;
    buffer.truncate(tail);
    file
      .read_exact(&mut buffer)
      .with_context(|| format!("read tail of {}", path.display()))?;
    hasher.update(&buffer);
  }
  Ok(hex_digest(hasher.finalize()))
}

/// Stamp file identity is path + size + mtime + content fingerprint, so replacing or
/// editing a model file invalidates the cached hash instead of trusting a stale stamp.
fn stamp_file(
  stamp_dir: Option<&Path>,
  path: &Path,
  size_bytes: u64,
  mtime: SystemTime,
  fingerprint: &str,
) -> Option<PathBuf> {
  let dir = stamp_dir?;
  let mtime_secs = mtime
    .duration_since(UNIX_EPOCH)
    .map(|since| since.as_secs())
    .unwrap_or(0);
  let stem = path
    .file_stem()
    .and_then(|stem| stem.to_str())
    .unwrap_or("model");
  let mut hasher = Sha256::new();
  hasher.update(path.to_string_lossy().as_bytes());
  let digest = hasher.finalize();
  let key: String = digest
    .iter()
    .take(8)
    .map(|byte| format!("{byte:02x}"))
    .collect();
  Some(dir.join(format!(
    "{stem}-{size_bytes}-{mtime_secs}-{fingerprint}-{key}.sha256"
  )))
}

pub fn sha256_file(path: &Path) -> Result<String> {
  let mut file = fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
  let mut hasher = Sha256::new();
  let mut buffer = vec![0u8; 1 << 20];
  loop {
    let read = file
      .read(&mut buffer)
      .with_context(|| format!("read {}", path.display()))?;
    if read == 0 {
      break;
    }
    hasher.update(&buffer[..read]);
  }
  Ok(hex_digest(hasher.finalize()))
}

/// Size is checked always (cheap); the sha256 is computed once per
/// path + size + mtime + head/tail content fingerprint and cached in a stamp file, so a
/// 740 MB hash never stalls `Recorder::start` while a swapped file still re-hashes.
pub fn verify_model(path: &Path, spec: &GgufSpec) -> Result<()> {
  verify_size_and_hash(
    path,
    spec.size_bytes,
    spec.sha256,
    default_stamp_dir().as_deref(),
  )
}

fn verify_size_and_hash(
  path: &Path,
  size_bytes: u64,
  expected_sha256: &str,
  stamp_dir: Option<&Path>,
) -> Result<()> {
  let meta = fs::metadata(path).with_context(|| format!("stat {}", path.display()))?;
  ensure!(
    meta.len() == size_bytes,
    "{} is {} bytes, expected {}",
    path.display(),
    meta.len(),
    size_bytes
  );
  let mtime = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
  // The head/tail fingerprint is part of the stamp key because mtime and size alone can be
  // preserved by a replacement file; a stale stamp must not vouch for one.
  let fingerprint = content_fingerprint(path)?;
  let stamp = stamp_file(stamp_dir, path, meta.len(), mtime, &fingerprint);
  if let Some(stamp) = &stamp
    && let Ok(text) = fs::read_to_string(stamp)
    && text.trim() == expected_sha256
  {
    return Ok(());
  }
  let actual = sha256_file(path)?;
  ensure!(
    actual == expected_sha256,
    "{} has sha256 {}, expected {} - refusing to transcribe with a mismatched model",
    path.display(),
    actual,
    expected_sha256
  );
  if let Some(stamp) = &stamp {
    if let Some(parent) = stamp.parent() {
      let _ = fs::create_dir_all(parent);
    }
    // Best effort: a stamp is a speed-up, never a correctness dependency.
    let _ = fs::write(stamp, format!("{expected_sha256}\n"));
  }
  Ok(())
}

/// PCM payload plus the native format it is stored in, read from a d-Notetaker WAV.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WavPcm {
  pub spec: SampleSpec,
  pub pcm: Vec<u8>,
}

fn format_from_wav(format_tag: u16, bits: u16) -> Result<SampleFormat> {
  match (format_tag, bits) {
    (1, 16) => Ok(SampleFormat::S16Le),
    (1, 24) => Ok(SampleFormat::S24Le),
    (1, 32) => Ok(SampleFormat::S32Le),
    (3, 32) => Ok(SampleFormat::Float32Le),
    _ => bail!("unsupported WAV encoding (format {format_tag}, {bits} bits)"),
  }
}

/// Minimal RIFF/PCM reader for the WAVs this tool writes (`src/wav.rs`). Tolerates a
/// truncated `data` chunk from a crash window and skips non-essential chunks.
pub fn read_wav(path: &Path) -> Result<WavPcm> {
  const MAX_DATA_BYTES: usize = MAX_CHUNK_BYTES as usize;
  let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
  ensure!(
    bytes.len() >= 44,
    "{} is too small to be a WAV file",
    path.display()
  );
  ensure!(
    &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE",
    "{} is not a RIFF/WAVE file",
    path.display()
  );
  let mut offset = 12usize;
  let mut format_tag = None::<u16>;
  let mut channels = None::<u16>;
  let mut rate = None::<u32>;
  let mut bits = None::<u16>;
  let mut data: Option<(usize, usize)> = None;
  while offset + 8 <= bytes.len() {
    let id = &bytes[offset..offset + 4];
    let size = u32::from_le_bytes([
      bytes[offset + 4],
      bytes[offset + 5],
      bytes[offset + 6],
      bytes[offset + 7],
    ]) as usize;
    let body = offset + 8;
    let available = bytes.len().saturating_sub(body);
    let len = size.min(available);
    match id {
      b"fmt " => {
        ensure!(len >= 16, "{} has a truncated fmt chunk", path.display());
        format_tag = Some(u16::from_le_bytes([bytes[body], bytes[body + 1]]));
        channels = Some(u16::from_le_bytes([bytes[body + 2], bytes[body + 3]]));
        rate = Some(u32::from_le_bytes([
          bytes[body + 4],
          bytes[body + 5],
          bytes[body + 6],
          bytes[body + 7],
        ]));
        bits = Some(u16::from_le_bytes([bytes[body + 14], bytes[body + 15]]));
      }
      b"data" => data = Some((body, len)),
      _ => {}
    }
    offset = body + size + (size % 2);
  }
  let (Some(format_tag), Some(channels), Some(rate), Some(bits)) =
    (format_tag, channels, rate, bits)
  else {
    bail!("{} has no fmt chunk", path.display());
  };
  let Some((start, len)) = data else {
    bail!("{} has no data chunk", path.display());
  };
  ensure!(
    len <= MAX_DATA_BYTES,
    "{} declares {} data bytes, over the {} MiB chunk cap",
    path.display(),
    len,
    MAX_CHUNK_BYTES / (1024 * 1024)
  );
  let format = format_from_wav(format_tag, bits)?;
  let spec = SampleSpec {
    format,
    channels,
    rate,
  };
  spec.validate().with_context(|| {
    format!(
      "{} declares an unsupported sample specification",
      path.display()
    )
  })?;
  let stride = spec.block_align() as usize;
  let usable = (len / stride) * stride;
  Ok(WavPcm {
    spec,
    pcm: bytes[start..start + usable].to_vec(),
  })
}

/// Downmix native PCM to mono at `spec.rate` as normalized f32 in [-1.0, 1.0].
fn downmix_f32(spec: &SampleSpec, pcm: &[u8]) -> Vec<f32> {
  let stride = spec.block_align() as usize;
  let bytes_per_sample = spec.format.bytes_per_sample() as usize;
  let channels = spec.channels as usize;
  let mut mono = Vec::with_capacity(pcm.len() / stride);
  for frame in pcm.chunks_exact(stride) {
    let mut sum = 0.0f64;
    for channel in 0..channels {
      let offset = channel * bytes_per_sample;
      sum += decode_sample(spec.format, &frame[offset..offset + bytes_per_sample]);
    }
    mono.push((sum / channels as f64).clamp(-1.0, 1.0) as f32);
  }
  mono
}

/// Box-filter resample of mono frames from `spec.rate` to `ASR_SAMPLE_RATE`, the
/// same averaging the VAD copy uses (`vad::resample_frame_16k_mono`).
pub fn to_16k_mono_f32(spec: &SampleSpec, pcm: &[u8]) -> Result<Vec<f32>> {
  spec.validate()?;
  let mono = downmix_f32(spec, pcm);
  let frames = mono.len();
  if frames == 0 {
    return Ok(Vec::new());
  }
  let duration_ms = (frames as u64 * 1_000) / spec.rate as u64;
  ensure!(
    duration_ms <= MAX_ASR_INPUT_MS,
    "{} ms of audio exceeds the {} ms ASR input cap",
    duration_ms,
    MAX_ASR_INPUT_MS
  );
  let source = spec.rate as u64;
  let target = ASR_SAMPLE_RATE as u64;
  let count = (frames as u64 * target).div_ceil(source);
  let mut output = Vec::with_capacity(count as usize);
  for index in 0..count {
    let start = (index * source) / target;
    let end = (((index + 1) * source) / target)
      .max(start + 1)
      .min(frames as u64);
    let sum: f32 = mono[start as usize..end as usize].iter().sum();
    output.push(sum / (end - start) as f32);
  }
  Ok(output)
}

/// One recognized turn: text plus the language the language-ID model reported.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Transcribed {
  pub text: String,
  pub language: Option<String>,
  pub language_probability: Option<f32>,
  /// Open-set probability mass [`IN_SCOPE_LANGUAGES`] holds, recorded beside the honest
  /// label instead of replacing it. `None` when no language ID ran.
  pub in_scope_probability: Option<f32>,
}

/// Seam that lets recorder/TUI tests run without the 740 MB model.
pub trait Transcriber: Send {
  fn transcribe(&mut self, samples_16k_mono_f32: &[f32]) -> Result<Transcribed>;
}

/// Reads a finalized intervention WAV, converts it, and runs one transcription.
pub fn transcribe_file(transcriber: &mut dyn Transcriber, path: &Path) -> Result<Transcribed> {
  let wav = read_wav(path)?;
  let samples = to_16k_mono_f32(&wav.spec, &wav.pcm)?;
  transcriber.transcribe(&samples)
}

/// Sums the open-set probability mass one language-ID result puts on
/// [`IN_SCOPE_LANGUAGES`]. Taken from an unrestricted run, so the scoping signal costs no
/// extra inference and never renormalizes (and so never inflates) the reported label.
pub fn in_scope_mass(result: &LangIdResult) -> f32 {
  result
    .candidates
    .iter()
    .filter(|candidate| IN_SCOPE_LANGUAGES.contains(&candidate.code.as_str()))
    .map(|candidate| candidate.p)
    .sum()
}

/// Centers `samples` inside silence until it is at least `min_len` samples long.
/// VoxLingua107 refuses clips under its `min_audio_ms` (`InputTooShort`) while a diarizer
/// island may be as short as the 300 ms minimum turn, so such turns would otherwise lose
/// their language. Only the language-ID copy is padded: saved audio, raw chunks and ASR
/// input stay untouched, and a clip already long enough is borrowed.
pub fn pad_centered(samples: &[f32], min_len: usize) -> Cow<'_, [f32]> {
  if samples.len() >= min_len {
    return Cow::Borrowed(samples);
  }
  let lead = (min_len - samples.len()) / 2;
  let mut padded = Vec::with_capacity(min_len);
  padded.resize(lead, 0.0);
  padded.extend_from_slice(samples);
  padded.resize(min_len, 0.0);
  Cow::Owned(padded)
}

/// Samples in a millisecond window at the ASR sample rate, clamped at zero for a
/// negative window. Shared by the language-ID floor pad and the link gate.
pub fn ms_to_samples(ms: i32) -> usize {
  ms.max(0) as usize * ASR_SAMPLE_RATE as usize / 1000
}

/// parakeet-ultra through the pinned `transcribe-cpp` runtime, CPU only. The
/// `Session` keeps its native model alive, so no separate `Model` field is held.
#[derive(Debug)]
pub struct ParakeetTranscriber {
  session: Session,
  langid: Option<LangIdSession>,
  /// Shortest clip the language-ID model accepts, in samples (`LangIdInfo::min_audio_ms`).
  langid_min_samples: usize,
}

impl ParakeetTranscriber {
  /// Loads the pinned ASR GGUF and, when available, the language-ID GGUF.
  /// `langid_path` failures degrade to model-predicted language, never a hard error.
  pub fn open(asr_path: &Path, langid_path: Option<&Path>) -> Result<Self> {
    let options = ModelOptions {
      backend: Backend::Cpu,
      ..Default::default()
    };
    let model = Model::load_with(asr_path, &options)
      .with_context(|| format!("load ASR model {}", asr_path.display()))?;
    let capabilities = model
      .capabilities()
      .with_context(|| format!("read capabilities of {}", asr_path.display()))?;
    ensure!(
      capabilities.native_sample_rate == ASR_SAMPLE_RATE as i32,
      "{} expects {} Hz input, expected {}",
      asr_path.display(),
      capabilities.native_sample_rate,
      ASR_SAMPLE_RATE
    );
    let session = model
      .session_with(&SessionOptions {
        n_threads: ASR_N_THREADS,
        ..Default::default()
      })
      .with_context(|| format!("open ASR session for {}", asr_path.display()))?;
    let langid = langid_path.and_then(|path| {
      Model::load_with(path, &options)
        .and_then(|langid_model| {
          let info = langid_model.langid_info()?;
          let session = langid_model.langid_session_with(&LangIdSessionOptions {
            n_threads: LANGID_N_THREADS,
          })?;
          Ok((session, ms_to_samples(info.min_audio_ms)))
        })
        .ok()
    });
    let (langid, langid_min_samples) = match langid {
      Some((session, min_samples)) => (Some(session), min_samples),
      None => (None, 0),
    };
    Ok(Self {
      session,
      langid,
      langid_min_samples,
    })
  }

  /// Resolve + verify + load. Any missing or mismatched pinned asset is an error the
  /// caller turns into a warning; nothing here downloads.
  pub fn open_resolved(models_dir: &Path, overrides: &ModelOverrides) -> Result<Self> {
    let asr_path = resolve_model(&PARAKEET_ULTRA, overrides.asr.as_deref(), models_dir)?;
    verify_model(&asr_path, &PARAKEET_ULTRA)?;
    let langid_path = resolve_model(
      &LANG_ID_VOXLINGUA107,
      overrides.langid.as_deref(),
      models_dir,
    )
    .ok()
    .filter(|path| verify_model(path, &LANG_ID_VOXLINGUA107).is_ok());
    Self::open(&asr_path, langid_path.as_deref())
  }
}

impl Transcriber for ParakeetTranscriber {
  fn transcribe(&mut self, samples_16k_mono_f32: &[f32]) -> Result<Transcribed> {
    if samples_16k_mono_f32.is_empty() {
      return Ok(Transcribed::default());
    }
    let transcript = self
      .session
      .run(samples_16k_mono_f32, &RunOptions::default())
      .context("parakeet transcription failed")?;
    let text = transcript.text.trim().to_string();
    let (language, probability, in_scope_probability) = match self.langid.as_mut() {
      Some(langid) => {
        let window = pad_centered(samples_16k_mono_f32, self.langid_min_samples);
        match langid.run(&window, &LangIdOptions::default()) {
          Ok(result) => match result.candidates.first() {
            Some(candidate) => (
              Some(candidate.code.clone()),
              Some(candidate.p),
              Some(in_scope_mass(&result)),
            ),
            None => (transcript.language.clone(), None, None),
          },
          Err(_) => (transcript.language.clone(), None, None),
        }
      }
      None => (transcript.language.clone(), None, None),
    };
    Ok(Transcribed {
      text,
      language,
      language_probability: probability,
      in_scope_probability,
    })
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::wav::WavChunkWriter;
  use std::path::PathBuf;
  use transcribe_cpp::LangIdCandidate;

  fn temp_dir(tag: &str) -> PathBuf {
    let unique = SystemTime::now()
      .duration_since(UNIX_EPOCH)
      .map(|since| since.as_nanos())
      .unwrap_or(0);
    let path = std::env::temp_dir().join(format!(
      "dnotetaker-transcribe-{tag}-{}-{unique}",
      std::process::id()
    ));
    fs::create_dir_all(&path).expect("create temp dir");
    path
  }

  fn write_file(path: &Path, bytes: &[u8]) {
    fs::write(path, bytes).expect("write file");
  }

  #[derive(Default)]
  struct FakeTranscriber {
    calls: Vec<usize>,
  }

  impl Transcriber for FakeTranscriber {
    fn transcribe(&mut self, samples: &[f32]) -> Result<Transcribed> {
      self.calls.push(samples.len());
      Ok(Transcribed {
        text: "fake text".to_string(),
        language: Some("en".to_string()),
        language_probability: Some(0.5),
        in_scope_probability: Some(0.6),
      })
    }
  }

  fn s16le_wave(rate: u32, channels: u16, amplitude: i16) -> (SampleSpec, Vec<u8>) {
    let spec = SampleSpec {
      format: SampleFormat::S16Le,
      channels,
      rate,
    };
    let frames = (rate as usize) - rate as usize / 4;
    let mut pcm = Vec::with_capacity(frames * channels as usize * 2);
    for _ in 0..frames {
      for _ in 0..channels {
        pcm.extend_from_slice(&amplitude.to_le_bytes());
      }
    }
    (spec, pcm)
  }

  fn candidate(code: &str, p: f32) -> LangIdCandidate {
    let mut candidate = LangIdCandidate::default();
    candidate.code = code.to_string();
    candidate.p = p;
    candidate
  }

  #[test]
  fn in_scope_mass_sums_only_the_in_scope_labels() {
    let mut result = LangIdResult::default();
    result.candidates = [
      candidate("hr", 0.4),
      candidate("en", 0.25),
      candidate("es", 0.2),
      candidate("pt", 0.15),
    ]
    .to_vec();
    assert!(
      (in_scope_mass(&result) - 0.45).abs() < 1e-6,
      "in-scope mass must be the en+es probability mass only"
    );
    assert_eq!(in_scope_mass(&LangIdResult::default()), 0.0);
  }

  #[test]
  fn language_id_input_is_padded_to_the_model_floor_and_long_clips_are_borrowed() {
    assert_eq!(ms_to_samples(500), 8_000);
    let samples = vec![1.0f32; 320];
    let padded = pad_centered(&samples, 8_000);
    assert_eq!(padded.len(), 8_000, "padding must reach the floor exactly");
    assert!(
      padded[..3_840].iter().all(|value| *value == 0.0),
      "lead padding must be silence"
    );
    assert!(
      padded[3_840..4_160].iter().all(|value| *value == 1.0),
      "the clip must survive the padding unchanged and centered"
    );
    assert!(
      padded[4_160..].iter().all(|value| *value == 0.0),
      "trailing padding must be silence"
    );
    assert!(
      matches!(pad_centered(&samples, 320), Cow::Borrowed(_)),
      "a clip already at the floor must not be copied"
    );
    assert!(
      matches!(pad_centered(&samples, 0), Cow::Borrowed(_)),
      "no floor means no copy"
    );
  }

  #[test]
  fn pinned_specs_are_well_formed() {
    for spec in [PARAKEET_ULTRA, LANG_ID_VOXLINGUA107] {
      assert_eq!(spec.sha256.len(), 64, "{}", spec.filename);
      assert!(spec.sha256.bytes().all(|b| b.is_ascii_hexdigit()));
      assert!(spec.size_bytes > 0);
      assert!(spec.filename.ends_with(".gguf"));
    }
    assert_eq!(ASR_N_THREADS, 4);
    assert_eq!(LANGID_N_THREADS, 2);
    assert_eq!(ASR_SAMPLE_RATE, 16_000);
  }

  #[test]
  fn resolve_prefers_override_then_models_dir() {
    let dir = temp_dir("resolve");
    let override_path = dir.join("custom-asr.gguf");
    write_file(&override_path, b"x");
    let models = dir.join("models");
    fs::create_dir_all(&models).expect("models dir");
    write_file(&models.join(PARAKEET_ULTRA.filename), b"y");
    let resolved =
      resolve_model(&PARAKEET_ULTRA, Some(&override_path), &models).expect("override wins");
    assert_eq!(resolved, override_path);

    let resolved = resolve_model(&PARAKEET_ULTRA, None, &models).expect("models dir wins");
    assert_eq!(resolved, models.join(PARAKEET_ULTRA.filename));
  }

  #[test]
  fn resolve_rejects_override_that_is_not_a_file() {
    let dir = temp_dir("resolve-missing");
    let missing = dir.join("absent.gguf");
    let error = resolve_model(&PARAKEET_ULTRA, Some(&missing), &dir)
      .expect_err("override must not silently fall back");
    assert!(error.to_string().contains(ASR_MODEL_ENV));
  }

  #[test]
  fn resolve_falls_back_to_hf_cache_snapshot() {
    let dir = temp_dir("resolve-hf");
    let snapshots = dir
      .join(hf_repo_dir(PARAKEET_ULTRA.hf_repo))
      .join("snapshots");
    let snapshot = snapshots.join("deadbeef");
    fs::create_dir_all(&snapshot).expect("snapshot dir");
    let candidate = snapshot.join(PARAKEET_ULTRA.filename);
    write_file(&candidate, b"z");
    assert_eq!(
      hf_repo_dir(PARAKEET_ULTRA.hf_repo),
      "models--handy-computer--parakeet-ultra-gguf"
    );
    // End to end: resolve_model itself must build that cache path, not just the
    // snapshot scan helper.
    let resolved = resolve_model_with_roots(
      &PARAKEET_ULTRA,
      None,
      &dir.join("models"),
      std::slice::from_ref(&dir),
    )
    .expect("resolved from HF cache root");
    assert_eq!(resolved, candidate);
    let no_roots = resolve_model_with_roots(&PARAKEET_ULTRA, None, &dir.join("models"), &[])
      .expect_err("no roots means no model");
    assert!(no_roots.to_string().contains(PARAKEET_ULTRA.filename));
  }

  #[test]
  fn hf_cache_roots_follow_huggingface_env_resolution() {
    use std::ffi::OsString;
    let env = |vars: &[(&str, &str)]| {
      let vars: Vec<(String, OsString)> = vars
        .iter()
        .map(|(key, value)| ((*key).to_string(), OsString::from(value)))
        .collect();
      hf_cache_roots_from(move |name| {
        vars
          .iter()
          .find(|(key, _)| key == name)
          .map(|(_, value)| value.clone())
      })
    };
    assert_eq!(
      env(&[
        ("HF_HUB_CACHE", "/a/hf-hub"),
        ("HUGGINGFACE_HUB_CACHE", "/b/legacy"),
        ("HF_HOME", "/c/home"),
        ("XDG_CACHE_HOME", "/d/xdg"),
        ("HOME", "/e/home"),
      ]),
      vec![
        PathBuf::from("/a/hf-hub"),
        PathBuf::from("/b/legacy"),
        PathBuf::from("/c/home/hub"),
        PathBuf::from("/d/xdg/huggingface/hub"),
        PathBuf::from("/e/home/.cache/huggingface/hub"),
      ]
    );
    assert_eq!(
      env(&[
        ("HF_HUB_CACHE", ""),
        ("HUGGINGFACE_HUB_CACHE", ""),
        ("HF_HOME", ""),
        ("XDG_CACHE_HOME", "/d/xdg"),
        ("HOME", "/e/home"),
      ]),
      vec![
        PathBuf::from("/d/xdg/huggingface/hub"),
        PathBuf::from("/e/home/.cache/huggingface/hub"),
      ]
    );
  }

  #[test]
  fn resolve_errors_when_nothing_is_installed() {
    let dir = temp_dir("resolve-none");
    let mut spec = PARAKEET_ULTRA;
    spec.hf_repo = "handy-computer/definitely-not-installed-xyz";
    let error = resolve_model(&spec, None, &dir).expect_err("no model installed");
    assert!(error.to_string().contains(spec.filename));
  }

  #[test]
  fn verify_rejects_wrong_size_before_hashing() {
    let dir = temp_dir("verify-size");
    let path = dir.join("model.gguf");
    write_file(&path, b"short");
    let error =
      verify_size_and_hash(&path, 999, PARAKEET_ULTRA.sha256, None).expect_err("size must match");
    assert!(error.to_string().contains("expected 999"));
  }

  #[test]
  fn verify_rejects_hash_mismatch_and_accepts_measured_hash() {
    let dir = temp_dir("verify-hash");
    let path = dir.join("model.gguf");
    write_file(&path, b"pinned content");
    let size = fs::metadata(&path).expect("meta").len();
    let measured = sha256_file(&path).expect("hash fixture");
    let error = verify_size_and_hash(
      &path,
      size,
      "0000000000000000000000000000000000000000000000000000000000000000",
      None,
    )
    .expect_err("hash must match");
    assert!(error.to_string().contains("refusing to transcribe"));
    verify_size_and_hash(&path, size, &measured, None).expect("measured hash accepted");
  }

  #[test]
  fn verify_writes_one_stamp_per_model_file() {
    let dir = temp_dir("verify-stamp");
    let stamps = dir.join("stamps");
    let path = dir.join("model.gguf");
    write_file(&path, b"first content");
    let size = fs::metadata(&path).expect("meta").len();
    let measured = sha256_file(&path).expect("hash fixture");
    verify_size_and_hash(&path, size, &measured, Some(&stamps)).expect("first verify");
    verify_size_and_hash(&path, size, &measured, Some(&stamps)).expect("cached verify");
    let entries: Vec<PathBuf> = fs::read_dir(&stamps)
      .expect("stamp dir")
      .filter_map(|entry| entry.ok().map(|entry| entry.path()))
      .collect();
    assert_eq!(entries.len(), 1, "one stamp per model file");
    assert_eq!(
      fs::read_to_string(&entries[0]).expect("stamp").trim(),
      measured
    );
  }

  #[test]
  fn stamp_key_changes_with_path_size_or_mtime() {
    let dir = temp_dir("stamp-key");
    let path = dir.join("model.gguf");
    let base = stamp_file(Some(&dir), &path, 10, SystemTime::UNIX_EPOCH, "fp").expect("stamp");
    let bigger = stamp_file(Some(&dir), &path, 11, SystemTime::UNIX_EPOCH, "fp").expect("stamp");
    let later = stamp_file(
      Some(&dir),
      &path,
      10,
      SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(10),
      "fp",
    )
    .expect("stamp");
    let other = stamp_file(
      Some(&dir),
      &dir.join("other.gguf"),
      10,
      SystemTime::UNIX_EPOCH,
      "fp",
    )
    .expect("stamp");
    let replaced =
      stamp_file(Some(&dir), &path, 10, SystemTime::UNIX_EPOCH, "other").expect("stamp");
    assert_eq!(
      base,
      stamp_file(Some(&dir), &path, 10, SystemTime::UNIX_EPOCH, "fp").expect("stamp")
    );
    assert_ne!(base, bigger);
    assert_ne!(base, later);
    assert_ne!(base, other);
    assert_ne!(
      base, replaced,
      "same path, size and mtime but different content must not reuse the stamp"
    );
    assert!(stamp_file(None, &path, 10, SystemTime::UNIX_EPOCH, "fp").is_none());
  }

  #[test]
  fn content_fingerprint_invalidates_a_same_size_replacement() {
    let dir = temp_dir("fingerprint");
    let path = dir.join("model.gguf");
    let stamp_dir = dir.join("stamps");
    let original: Vec<u8> = (0..4_000).map(|index| (index % 251) as u8).collect();
    fs::write(&path, &original).expect("write model");
    let expected = sha256_file(&path).expect("hash");
    verify_size_and_hash(&path, original.len() as u64, &expected, Some(&stamp_dir))
      .expect("first verify hashes the model and writes a stamp");
    let stamped = content_fingerprint(&path).expect("fingerprint");

    // Same path and same size: only the content fingerprint separates the two files, so the
    // stamp written for the original can never be looked up for the replacement.
    let mut swapped = original.clone();
    swapped[0] ^= 0xff;
    fs::write(&path, &swapped).expect("replace model");
    assert_eq!(
      fs::metadata(&path).expect("size").len(),
      original.len() as u64,
      "the replacement keeps the same size"
    );
    assert_ne!(
      content_fingerprint(&path).expect("fingerprint of the replacement"),
      stamped,
      "a swapped model must change the stamp key"
    );
    let error = verify_size_and_hash(&path, original.len() as u64, &expected, Some(&stamp_dir))
      .expect_err("the old stamp must not vouch for the replacement");
    assert!(
      format!("{error:#}").contains("has sha256"),
      "chain: {error:#}"
    );
    assert!(content_fingerprint(&dir.join("absent.gguf")).is_err());
  }

  #[test]
  fn read_wav_round_trips_what_the_writer_produced() {
    let dir = temp_dir("wav-roundtrip");
    let spec = SampleSpec {
      format: SampleFormat::S32Le,
      channels: 2,
      rate: 48_000,
    };
    let path = dir.join("chunk.wav");
    let mut writer = WavChunkWriter::create(&path, spec).expect("create writer");
    let mut pcm = Vec::new();
    for frame in 0..1000u32 {
      for channel in 0..2u16 {
        pcm.extend_from_slice(&(frame as i32 * (channel as i32 + 1)).to_le_bytes());
      }
    }
    writer.write_pcm(&pcm).expect("write pcm");
    writer.finish().expect("finish");
    let read = read_wav(&path).expect("read wav");
    assert_eq!(read.spec, spec);
    assert_eq!(read.pcm, pcm);
  }

  #[test]
  fn read_wav_rejects_non_wav_and_unsupported_encoding() {
    let dir = temp_dir("wav-reject");
    let junk = dir.join("junk.wav");
    write_file(&junk, &[0u8; 64]);
    assert!(read_wav(&junk).is_err());

    let bad = dir.join("bad.wav");
    let mut header = vec![0u8; 44];
    header[0..4].copy_from_slice(b"RIFF");
    header[8..12].copy_from_slice(b"WAVE");
    header[12..16].copy_from_slice(b"fmt ");
    header[16..20].copy_from_slice(&16u32.to_le_bytes());
    header[20..22].copy_from_slice(&1u16.to_le_bytes());
    header[22..24].copy_from_slice(&1u16.to_le_bytes());
    header[24..28].copy_from_slice(&8_000u32.to_le_bytes());
    header[28..32].copy_from_slice(&16_000u32.to_le_bytes());
    header[32..34].copy_from_slice(&2u16.to_le_bytes());
    header[34..36].copy_from_slice(&8u16.to_le_bytes());
    header[36..40].copy_from_slice(b"data");
    header[40..44].copy_from_slice(&8u32.to_le_bytes());
    header.extend_from_slice(&[0u8; 8]);
    write_file(&bad, &header);
    let error = read_wav(&bad).expect_err("8-bit PCM is not a supported format");
    assert!(error.to_string().contains("unsupported WAV encoding"));
  }

  #[test]
  fn to_16k_mono_downmixes_and_resamples_stereo_s16le() {
    let (spec, pcm) = s16le_wave(48_000, 2, 8_192);
    let mono = to_16k_mono_f32(&spec, &pcm).expect("convert");
    let source_frames = pcm.len() / spec.block_align() as usize;
    assert_eq!(source_frames, 36_000);
    assert_eq!(
      mono.len(),
      12_000,
      "36000 frames at 48 kHz -> 12000 at 16 kHz"
    );
    let expected = 8_192.0f32 / 32_768.0f32;
    assert!(
      mono
        .iter()
        .all(|value| (value - expected).abs() < 1.0 / 32_768.0),
      "flat tone stays flat"
    );
  }

  #[test]
  fn to_16k_mono_handles_float32le_native_format() {
    let spec = SampleSpec {
      format: SampleFormat::Float32Le,
      channels: 1,
      rate: 16_000,
    };
    let mut pcm = Vec::new();
    for _ in 0..16_000 {
      pcm.extend_from_slice(&0.25f32.to_le_bytes());
    }
    let mono = to_16k_mono_f32(&spec, &pcm).expect("convert");
    assert_eq!(mono.len(), 16_000);
    assert!(mono.iter().all(|value| (value - 0.25f32).abs() < 1e-6));
  }

  #[test]
  fn to_16k_mono_rejects_invalid_spec_and_empty_input() {
    let spec = SampleSpec {
      format: SampleFormat::S16Le,
      channels: 0,
      rate: 48_000,
    };
    assert!(to_16k_mono_f32(&spec, &[0u8; 4]).is_err());
    let valid = SampleSpec {
      format: SampleFormat::S16Le,
      channels: 1,
      rate: 48_000,
    };
    assert!(to_16k_mono_f32(&valid, &[]).expect("empty").is_empty());
    // Absurd input lengths are refused before any output allocation: 1 frame per
    // millisecond at the lowest accepted rate, one frame over the 20 minute cap.
    let spec_long = SampleSpec {
      format: SampleFormat::S16Le,
      channels: 1,
      rate: 1,
    };
    let pcm = vec![0u8; (MAX_ASR_INPUT_MS as usize + 1) * 2];
    let error = to_16k_mono_f32(&spec_long, &pcm).expect_err("duration cap enforced");
    assert!(error.to_string().contains("ASR input cap"));
  }

  #[test]
  fn fake_seam_receives_converted_audio_from_a_file() {
    let dir = temp_dir("fake-seam");
    let spec = SampleSpec {
      format: SampleFormat::S16Le,
      channels: 1,
      rate: 48_000,
    };
    let path = dir.join("turn.wav");
    let mut writer = WavChunkWriter::create(&path, spec).expect("create writer");
    let mut pcm = Vec::new();
    for _ in 0..4_800 {
      pcm.extend_from_slice(&1_000i16.to_le_bytes());
    }
    writer.write_pcm(&pcm).expect("write pcm");
    writer.finish().expect("finish");

    let mut fake = FakeTranscriber::default();
    let result = transcribe_file(&mut fake, &path).expect("transcribe");
    assert_eq!(result.text, "fake text");
    assert_eq!(fake.calls, vec![1_600]);
  }

  #[test]
  fn transcriber_is_send_for_the_worker_thread() {
    fn assert_send<T: Send>() {}
    assert_send::<ParakeetTranscriber>();
    assert_send::<Box<dyn Transcriber>>();
  }

  #[test]
  fn opening_a_missing_model_fails_without_downloading() {
    let dir = temp_dir("open-missing");
    let error = ParakeetTranscriber::open(&dir.join("absent.gguf"), None)
      .expect_err("missing GGUF must fail");
    assert!(error.to_string().contains("load ASR model"));
  }
}
