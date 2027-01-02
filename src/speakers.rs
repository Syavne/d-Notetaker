//! Read-only view of the migrated STT-TTS enrolled speaker store: `speakers.json`
//! (profile metadata) plus `prototypes.npz` (TitaNet embedding prototypes). d-Notetaker
//! never enrolls, renames, dedupes, or writes: it matches a track-local cluster against
//! these profiles and falls back to its own `S1..Sn`/`U` labels when nothing matches.
//!
//! Both sides are `models/nemo_en_titanet_small.onnx` embeddings (dim 192), which is the
//! only reason cross-tool matching is meaningful at all; the load-time dim guard is what
//! makes that assumption checked rather than hoped for.

use std::collections::BTreeMap;
use std::fs;
use std::io::{Cursor, Read};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use zip::ZipArchive;

use crate::transcribe::sha256_file;

/// Environment override for the copied store directory.
pub const SPEAKER_STORE_ENV: &str = "DNOTETAKER_SPEAKER_STORE";
/// Default store directory, relative to the launch working directory (like `notes/`).
pub const DEFAULT_STORE_DIR: &str = "speakers";
pub const STORE_JSON: &str = "speakers.json";
pub const PROTOTYPES_NPZ: &str = "prototypes.npz";
pub const IDS_ENTRY: &str = "ids.npy";
pub const VECTORS_ENTRY: &str = "vectors.npy";
/// Only this store layout is understood; anything newer is refused, not guessed.
pub const SUPPORTED_STORE_VERSION: u32 = 1;
/// Only enrolled-and-confirmed profiles may be shown as a person's name.
pub const CONFIRMED_STATUS: &str = "confirmed";
/// Minimum cosine between a local speaker cluster centroid and an enrolled profile for
/// the cluster to be labeled with that profile.
///
/// The cluster query is the normalized mean of its confidently assigned embeddings, not a
/// single utterance or a max over stored prototypes. Calibration against 2,814 matched
/// STT-TTS clips (26,613 s, after applying the session-summary speaker corrections) grouped
/// into 52 session-speaker cluster centroids gave zero wrong top-1 profiles at threshold
/// 0.60 with [`MATCH_MARGIN`] 0.10 and 98.1% coverage; the migrated-store centroid bands
/// remain worst self-match 0.9181 / best cross-profile non-match 0.6244. Synthetic
/// non-speech controls stay at 0.11-0.14.
pub const MATCH_THRESHOLD: f32 = 0.60;
/// Required gap between the best and runner-up profile scores. Rejects ambiguous
/// centroids that clear the absolute floor but sit between two enrolled voices; the
/// calibrated policy accepts 98.1% of STT-TTS cluster centroids with zero wrong labels.
pub const MATCH_MARGIN: f32 = 0.10;

/// One enrolled profile with its stored prototypes (rows of `dim` floats).
#[derive(Debug, Clone, PartialEq)]
pub struct SpeakerProfile {
  pub id: String,
  pub name: Option<String>,
  pub status: String,
  pub declared_prototypes: usize,
  pub prototypes: Vec<Vec<f32>>,
}

impl SpeakerProfile {
  /// Human-readable identity: the enrolled name when present, otherwise the profile id.
  pub fn label(&self) -> &str {
    self.name.as_deref().unwrap_or(&self.id)
  }
}

/// Best store match for one local cluster.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeakerMatch {
  pub profile_id: String,
  pub name: Option<String>,
  pub score: f32,
}

impl SpeakerMatch {
  pub fn label(&self) -> &str {
    self.name.as_deref().unwrap_or(&self.profile_id)
  }
}

/// One ranked store candidate persisted in the session auto evidence and offered in the
/// speaker panel editor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeakerCandidate {
  pub profile_id: String,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub name: Option<String>,
  pub score: f32,
}

impl SpeakerCandidate {
  pub fn label(&self) -> &str {
    self.name.as_deref().unwrap_or(&self.profile_id)
  }
}

/// Lightweight enrolled-profile descriptor exposed to the TUI identity editor without
/// cloning prototype vectors.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnrolledProfile {
  pub id: String,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub name: Option<String>,
}

impl EnrolledProfile {
  pub fn label(&self) -> &str {
    self.name.as_deref().unwrap_or(&self.id)
  }
}

#[derive(Debug, Deserialize)]
struct StoreJson {
  version: u32,
  speakers: BTreeMap<String, ProfileJson>,
}

#[derive(Debug, Deserialize)]
struct ProfileJson {
  #[serde(default)]
  name: Option<String>,
  #[serde(default)]
  status: Option<String>,
  #[serde(default)]
  prototypes: usize,
}

/// Parsed store snapshot, plus the hash of both store files so a stale or partially
/// copied snapshot against live STT-TTS enrollment is visible in the log.
#[derive(Debug)]
pub struct SpeakerStore {
  pub profiles: Vec<SpeakerProfile>,
  pub dim: usize,
  pub speakers_json_sha256: String,
  pub prototypes_npz_sha256: String,
  pub skipped_profiles: usize,
}

/// Store directory resolution: explicit override, else `./speakers`.
pub fn resolve_store_dir(override_path: Option<&Path>) -> PathBuf {
  override_path
    .map(Path::to_path_buf)
    .unwrap_or_else(|| PathBuf::from(DEFAULT_STORE_DIR))
}

pub fn store_dir_from_env() -> PathBuf {
  match std::env::var_os(SPEAKER_STORE_ENV) {
    Some(value) if !value.is_empty() => resolve_store_dir(Some(&PathBuf::from(value))),
    _ => resolve_store_dir(None),
  }
}

impl SpeakerStore {
  /// Loads and validates the store. Any structural problem is an error: the caller
  /// disables name matching with a warning instead of guessing at identities.
  pub fn load(dir: &Path, expected_dim: usize) -> Result<Self> {
    ensure!(
      expected_dim > 0,
      "the speaker embedding model reports a {expected_dim}-dimensional embedding; refusing \
       to match identities with it"
    );
    let json_path = dir.join(STORE_JSON);
    let npz_path = dir.join(PROTOTYPES_NPZ);
    let speakers_json_sha256 =
      sha256_file(&json_path).with_context(|| format!("hash {}", json_path.display()))?;
    let json_text =
      fs::read_to_string(&json_path).with_context(|| format!("read {}", json_path.display()))?;
    let store: StoreJson =
      serde_json::from_str(&json_text).with_context(|| format!("parse {}", json_path.display()))?;
    ensure!(
      store.version == SUPPORTED_STORE_VERSION,
      "{} declares version {}, only version {} is supported",
      json_path.display(),
      store.version,
      SUPPORTED_STORE_VERSION
    );

    let npz_bytes = fs::read(&npz_path).with_context(|| format!("read {}", npz_path.display()))?;
    let prototypes_npz_sha256 = sha256_hex(&npz_bytes);
    let (ids, vectors) = read_prototypes_npz(&npz_bytes, expected_dim)
      .with_context(|| format!("parse {}", npz_path.display()))?;
    for (id, vector) in ids.iter().zip(&vectors) {
      ensure!(
        vector.iter().all(|value| value.is_finite()),
        "{} has a non-finite prototype value for profile {id}; refusing to match with a corrupt store",
        npz_path.display()
      );
    }
    ensure!(
      ids.len() == vectors.len(),
      "{} has {} ids but {} vectors",
      npz_path.display(),
      ids.len(),
      vectors.len()
    );

    let mut by_id: BTreeMap<String, Vec<Vec<f32>>> = BTreeMap::new();
    for (id, vector) in ids.iter().zip(vectors) {
      ensure!(
        store.speakers.contains_key(id),
        "{} lists prototype vector for unknown profile {}",
        npz_path.display(),
        id
      );
      by_id.entry(id.clone()).or_default().push(vector);
    }

    let mut profiles = Vec::new();
    let mut skipped_profiles = 0usize;
    for (id, profile) in &store.speakers {
      let stored = by_id.remove(id).unwrap_or_default();
      if profile.status.as_deref() != Some(CONFIRMED_STATUS) {
        skipped_profiles += 1;
        continue;
      }
      if stored.is_empty() {
        skipped_profiles += 1;
        continue;
      }
      for vector in &stored {
        ensure!(
          vector.len() == expected_dim,
          "profile {id} has a {} dimensional vector, expected {expected_dim}",
          vector.len()
        );
      }
      ensure!(
        profile.prototypes == stored.len(),
        "{} declares {} prototypes for profile {id} but {} were loaded; the store copy is inconsistent",
        json_path.display(),
        profile.prototypes,
        stored.len()
      );
      profiles.push(SpeakerProfile {
        id: id.clone(),
        name: profile.name.clone().filter(|name| !name.trim().is_empty()),
        status: profile.status.clone().unwrap_or_default(),
        declared_prototypes: profile.prototypes,
        prototypes: stored,
      });
    }
    Ok(Self {
      profiles,
      dim: expected_dim,
      speakers_json_sha256,
      prototypes_npz_sha256,
      skipped_profiles,
    })
  }

  /// Max cosine between any query prototype and any profile prototype, per profile,
  /// best first. Profiles whose vectors have the wrong length are skipped.
  pub fn scores(&self, prototypes: &[Vec<f32>]) -> Vec<(&SpeakerProfile, f32)> {
    let mut scored: Vec<(&SpeakerProfile, f32)> = self
      .profiles
      .iter()
      .map(|profile| {
        let best = prototypes
          .iter()
          .filter(|query| query.len() == self.dim)
          .flat_map(|query| {
            profile
              .prototypes
              .iter()
              .filter(|stored| stored.len() == self.dim)
              .map(move |stored| cosine(query, stored))
          })
          .fold(None::<f32>, |acc, value| {
            Some(acc.map_or(value, |best| best.max(value)))
          })
          .unwrap_or(0.0);
        (profile, best)
      })
      .collect();
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    scored
  }

  /// Best match at the shipped [`MATCH_THRESHOLD`] and [`MATCH_MARGIN`].
  pub fn best_match(&self, prototypes: &[Vec<f32>]) -> Option<SpeakerMatch> {
    self.best_match_with_policy(prototypes, MATCH_THRESHOLD, MATCH_MARGIN)
  }

  /// Best match at an explicit threshold, without the runner-up margin rule, so the
  /// measurement gate can probe the absolute score band.
  pub fn best_match_with_threshold(
    &self,
    prototypes: &[Vec<f32>],
    threshold: f32,
  ) -> Option<SpeakerMatch> {
    if prototypes.is_empty() {
      return None;
    }
    let (profile, score) = self.scores(prototypes).into_iter().next()?;
    // A NaN score must never win: `score < threshold` is false for NaN.
    if !score.is_finite() || score < threshold {
      return None;
    }
    Some(SpeakerMatch {
      profile_id: profile.id.clone(),
      name: profile.name.clone(),
      score,
    })
  }

  fn policy_match(
    scored: &[(&SpeakerProfile, f32)],
    threshold: f32,
    margin: f32,
  ) -> Option<SpeakerMatch> {
    let (profile, score) = scored.first()?;
    let runner_up = scored.get(1).map_or(0.0, |(_, score)| *score);
    if !score.is_finite() || *score < threshold || *score - runner_up < margin {
      return None;
    }
    Some(SpeakerMatch {
      profile_id: profile.id.clone(),
      name: profile.name.clone(),
      score: *score,
    })
  }

  /// Best match at an explicit threshold and top-1/top-2 margin.
  pub fn best_match_with_policy(
    &self,
    prototypes: &[Vec<f32>],
    threshold: f32,
    margin: f32,
  ) -> Option<SpeakerMatch> {
    if prototypes.is_empty() {
      return None;
    }
    let scored = self.scores(prototypes);
    Self::policy_match(&scored, threshold, margin)
  }

  /// Top `limit` ranked candidates for a cluster centroid, including below-threshold or
  /// ambiguous matches so the speaker panel can offer them for manual selection.
  pub fn candidates(&self, prototypes: &[Vec<f32>], limit: usize) -> Vec<SpeakerCandidate> {
    if prototypes.is_empty() || limit == 0 {
      return Vec::new();
    }
    self
      .scores(prototypes)
      .into_iter()
      .filter(|(_, score)| score.is_finite())
      .take(limit)
      .map(|(profile, score)| SpeakerCandidate {
        profile_id: profile.id.clone(),
        name: profile.name.clone(),
        score,
      })
      .collect()
  }

  /// Policy-approved match and top `limit` candidates from one cosine pass over the
  /// store, so identity and panel evidence never recompute the same scores twice.
  pub fn match_and_candidates(
    &self,
    prototypes: &[Vec<f32>],
    limit: usize,
  ) -> (Option<SpeakerMatch>, Vec<SpeakerCandidate>) {
    if prototypes.is_empty() {
      return (None, Vec::new());
    }
    let scored = self.scores(prototypes);
    let matched = Self::policy_match(&scored, MATCH_THRESHOLD, MATCH_MARGIN);
    let candidates = scored
      .into_iter()
      .filter(|(_, score)| score.is_finite())
      .take(limit)
      .map(|(profile, score)| SpeakerCandidate {
        profile_id: profile.id.clone(),
        name: profile.name.clone(),
        score,
      })
      .collect();
    (matched, candidates)
  }

  /// Confirmed enrolled profiles as lightweight descriptors for the TUI picker.
  pub fn enrolled_profiles(&self) -> Vec<EnrolledProfile> {
    self
      .profiles
      .iter()
      .map(|profile| EnrolledProfile {
        id: profile.id.clone(),
        name: profile.name.clone(),
      })
      .collect()
  }
}

fn sha256_hex(bytes: &[u8]) -> String {
  use sha2::Digest;
  let mut hasher = sha2::Sha256::new();
  hasher.update(bytes);
  hasher
    .finalize()
    .iter()
    .map(|byte| format!("{byte:02x}"))
    .collect()
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
  if a.len() != b.len() || a.is_empty() {
    return 0.0;
  }
  let mut dot = 0.0f64;
  let mut norm_a = 0.0f64;
  let mut norm_b = 0.0f64;
  for (x, y) in a.iter().zip(b) {
    dot += f64::from(*x) * f64::from(*y);
    norm_a += f64::from(*x) * f64::from(*x);
    norm_b += f64::from(*y) * f64::from(*y);
  }
  if norm_a <= 0.0 || norm_b <= 0.0 {
    return 0.0;
  }
  (dot / (norm_a.sqrt() * norm_b.sqrt())) as f32
}

/// Reads the two `.npy` members of an NPZ archive. numpy writes NPZ members
/// uncompressed; a compressed member is refused rather than silently mis-read.
fn read_prototypes_npz(bytes: &[u8], expected_dim: usize) -> Result<(Vec<String>, Vec<Vec<f32>>)> {
  let mut archive = ZipArchive::new(Cursor::new(bytes.to_vec()))
    .with_context(|| "speaker store prototypes are not a readable NPZ archive".to_string())?;
  let ids_npy = read_npz_entry(&mut archive, IDS_ENTRY)?;
  let vectors_npy = read_npz_entry(&mut archive, VECTORS_ENTRY)?;

  let (ids_header, ids_data) = parse_npy_header(&ids_npy)?;
  let ids = decode_unicode_ids(&ids_header, ids_data)?;
  let (vectors_header, vectors_data) = parse_npy_header(&vectors_npy)?;
  let rows = decode_f32_matrix(&vectors_header, vectors_data, expected_dim)?;
  ensure!(
    ids_header.shape.len() == 1 && ids_header.shape[0] == rows.len(),
    "ids.npy shape {:?} does not match {} vector rows",
    ids_header.shape,
    rows.len()
  );
  Ok((ids, rows))
}

fn read_npz_entry<R: std::io::Read + std::io::Seek>(
  archive: &mut ZipArchive<R>,
  name: &str,
) -> Result<Vec<u8>> {
  let mut entry = archive
    .by_name(name)
    .with_context(|| format!("NPZ archive has no {name} member"))?;
  ensure!(
    entry.compression() == zip::CompressionMethod::Stored,
    "NPZ member {name} is compressed; numpy writes NPZ members uncompressed"
  );
  let mut buffer = Vec::new();
  entry
    .read_to_end(&mut buffer)
    .with_context(|| format!("read NPZ member {name}"))?;
  Ok(buffer)
}

#[derive(Debug, Clone, PartialEq)]
struct NpyHeader {
  descr: String,
  fortran_order: bool,
  shape: Vec<usize>,
}

/// Numpy `.npy` v1 (u16 header length) and v2/v3 (u32 header length) headers.
fn parse_npy_header(bytes: &[u8]) -> Result<(NpyHeader, &[u8])> {
  ensure!(
    bytes.len() >= 12 && &bytes[0..6] == b"\x93NUMPY",
    "not a numpy .npy array"
  );
  let major = bytes[6];
  let (header_len, body_start) = match major {
    1 => (
      usize::from(u16::from_le_bytes([bytes[8], bytes[9]])),
      10usize,
    ),
    2 | 3 => (
      u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
      12usize,
    ),
    other => bail!("unsupported .npy format version {}.{}", other, bytes[7]),
  };
  ensure!(
    bytes.len() >= body_start + header_len,
    ".npy header is truncated"
  );
  let header = std::str::from_utf8(&bytes[body_start..body_start + header_len])
    .context(".npy header is not UTF-8")?;
  let descr = quoted_value(header, "descr").context(".npy header has no descr")?;
  let fortran_order = header
    .find("'fortran_order':")
    .map(|at| {
      header[at..]
        .trim_start_matches(char::is_whitespace)
        .starts_with("True")
    })
    .unwrap_or(false);
  let shape_start = header
    .find("'shape':")
    .context(".npy header has no shape")?;
  let open = header[shape_start..]
    .find('(')
    .context(".npy shape is malformed")?;
  let close = open
    + header[shape_start..][open..]
      .find(')')
      .context(".npy shape is malformed")?;
  let inner = &header[shape_start + open + 1..shape_start + close];
  let shape: Vec<usize> = inner
    .split(',')
    .map(|part| part.trim())
    .filter(|part| !part.is_empty())
    .map(|part| {
      part
        .parse::<usize>()
        .with_context(|| format!(".npy shape '{inner}' is malformed"))
    })
    .collect::<Result<_>>()?;
  Ok((
    NpyHeader {
      descr,
      fortran_order,
      shape,
    },
    &bytes[body_start + header_len..],
  ))
}

fn quoted_value(header: &str, key: &str) -> Option<String> {
  let at = header.find(&format!("'{key}':"))? + key.len() + 3;
  let rest = header[at..].trim_start();
  let open = rest.chars().next()?;
  if open != '\'' && open != '"' {
    return None;
  }
  let end = rest[1..].find(open)? + 1;
  Some(rest[1..end].to_string())
}

fn decode_f32_matrix(
  header: &NpyHeader,
  data: &[u8],
  expected_dim: usize,
) -> Result<Vec<Vec<f32>>> {
  ensure!(
    header.descr == "<f4",
    "vectors.npy descr is '{}', only little-endian float32 ('<f4') is supported",
    header.descr
  );
  ensure!(!header.fortran_order, "vectors.npy is Fortran-ordered");
  ensure!(
    header.shape.len() == 2 && header.shape[1] == expected_dim,
    "vectors.npy shape {:?} does not match expected {expected_dim} dimensions",
    header.shape
  );
  let rows = header.shape[0];
  let dim = header.shape[1];
  ensure!(
    dim > 0,
    "vectors.npy declares rows of {dim} floats; refusing to decode a zero-width prototype"
  );
  ensure!(
    data.len() == rows * dim * 4,
    "vectors.npy has {} bytes, expected {}",
    data.len(),
    rows * dim * 4
  );
  let mut matrix = Vec::with_capacity(rows);
  for row in data.chunks_exact(dim * 4) {
    matrix.push(
      row
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
        .collect(),
    );
  }
  Ok(matrix)
}

/// Numpy fixed-width unicode ids are UTF-32 little endian, NUL padded (`<U8`).
fn decode_unicode_ids(header: &NpyHeader, data: &[u8]) -> Result<Vec<String>> {
  ensure!(
    header.descr.starts_with("<U") || header.descr.starts_with("|U"),
    "ids.npy descr is '{}', only fixed-width unicode ('<U<n') is supported",
    header.descr
  );
  ensure!(!header.fortran_order, "ids.npy is Fortran-ordered");
  let width: usize = header.descr[2..]
    .parse()
    .with_context(|| format!("ids.npy descr '{}' is malformed", header.descr))?;
  ensure!(
    width > 0,
    "ids.npy descr '{}' declares zero-width profile ids",
    header.descr
  );
  ensure!(
    header.shape.len() == 1,
    "ids.npy shape {:?} is not 1-D",
    header.shape
  );
  let count = header.shape[0];
  let item_bytes = width * 4;
  ensure!(
    data.len() == count * item_bytes,
    "ids.npy has {} bytes, expected {}",
    data.len(),
    count * item_bytes
  );
  let mut ids = Vec::with_capacity(count);
  for item in data.chunks_exact(item_bytes) {
    let mut value = String::new();
    for unit in item.as_chunks::<4>().0 {
      let code = u32::from_le_bytes([unit[0], unit[1], unit[2], unit[3]]);
      if code == 0 {
        break;
      }
      let Some(character) = char::from_u32(code) else {
        bail!("ids.npy contains the non-unicode code point {code}");
      };
      value.push(character);
    }
    ensure!(!value.is_empty(), "ids.npy contains an empty profile id");
    ids.push(value);
  }
  Ok(ids)
}

/// Test-only writer for a synthetic store: numpy-format `.npy` byte arrays (v1 or v2
/// header) packed into an uncompressed NPZ archive.
#[cfg(test)]
pub(crate) fn write_npy_f4(rows: &[Vec<f32>], dim: usize, header_v2: bool) -> Vec<u8> {
  let shape = if rows.is_empty() {
    "(0, 0)".to_string()
  } else {
    format!("({}, {})", rows.len(), dim)
  };
  let mut header = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': {shape}, }}");
  pad_npy_header(&mut header, header_v2);
  let mut out = Vec::new();
  out.extend_from_slice(b"\x93NUMPY");
  if header_v2 {
    out.extend_from_slice(&[2, 0]);
    out.extend_from_slice(&(header.len() as u32).to_le_bytes());
  } else {
    out.extend_from_slice(&[1, 0]);
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
  }
  out.extend_from_slice(header.as_bytes());
  for row in rows {
    for value in row {
      out.extend_from_slice(&value.to_le_bytes());
    }
  }
  out
}

#[cfg(test)]
pub(crate) fn write_npy_ids(ids: &[&str], width: usize, header_v2: bool) -> Vec<u8> {
  let mut header = format!(
    "{{'descr': '<U{width}', 'fortran_order': False, 'shape': ({}, ), }}",
    ids.len()
  );
  pad_npy_header(&mut header, header_v2);
  let mut out = Vec::new();
  out.extend_from_slice(b"\x93NUMPY");
  if header_v2 {
    out.extend_from_slice(&[2, 0]);
    out.extend_from_slice(&(header.len() as u32).to_le_bytes());
  } else {
    out.extend_from_slice(&[1, 0]);
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
  }
  out.extend_from_slice(header.as_bytes());
  for id in ids {
    let mut units: Vec<u32> = id.chars().map(|c| c as u32).collect();
    assert!(units.len() <= width, "test id longer than declared width");
    units.resize(width, 0);
    for code in units {
      out.extend_from_slice(&code.to_le_bytes());
    }
  }
  out
}

#[cfg(test)]
fn pad_npy_header(header: &mut String, header_v2: bool) {
  // numpy pads the header dict so the whole header block is 64-byte aligned.
  let base = if header_v2 { 12 } else { 10 };
  while !(base + header.len() + 1).is_multiple_of(64) {
    header.push(' ');
  }
  header.push('\n');
}

#[cfg(test)]
pub(crate) fn write_npz(path: &Path, ids_npy: &[u8], vectors_npy: &[u8]) -> Result<()> {
  use std::io::Write;
  let file = fs::File::create(path)?;
  let mut archive = zip::ZipWriter::new(file);
  let options =
    zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
  archive.start_file(IDS_ENTRY, options)?;
  archive.write_all(ids_npy)?;
  archive.start_file(VECTORS_ENTRY, options)?;
  archive.write_all(vectors_npy)?;
  archive.finish()?;
  Ok(())
}

#[cfg(test)]
mod tests {
  use super::*;
  use std::time::{SystemTime, UNIX_EPOCH};

  fn temp_dir(tag: &str) -> PathBuf {
    let unique = SystemTime::now()
      .duration_since(UNIX_EPOCH)
      .map(|since| since.as_nanos())
      .unwrap_or(0);
    let path = std::env::temp_dir().join(format!(
      "dnotetaker-speakers-{tag}-{}-{unique}",
      std::process::id()
    ));
    fs::create_dir_all(&path).expect("create temp dir");
    path
  }

  /// Three profiles: one named with two prototypes, one unnamed, one not confirmed.
  /// Vectors are 4-D so the tests stay small; dim equality is still enforced.
  fn synthetic_store(dir: &Path, version: u32, dim: usize, id_count: usize, row_count: usize) {
    let json = serde_json::json!({
      "version": version,
      "next_id": 4,
      "last_mint_ts": 0,
      "speakers": {
        "spk_0001": { "name": "Ada Q", "status": "confirmed", "prototypes": 2 },
        "spk_0002": { "name": null, "status": "confirmed", "prototypes": 1 },
        "spk_0003": { "name": "Not Enrolled", "status": "provisional", "prototypes": 1 }
      }
    });
    fs::write(
      dir.join(STORE_JSON),
      serde_json::to_vec_pretty(&json).expect("json"),
    )
    .expect("write json");
    let mut ids: Vec<String> = vec!["spk_0001".to_string(), "spk_0001".to_string()];
    if id_count > 2 {
      ids.push("spk_0002".to_string());
    }
    if id_count > 3 {
      ids.push("spk_0003".to_string());
    }
    ids.truncate(id_count);
    let id_refs: Vec<&str> = ids.iter().map(String::as_str).collect();
    let base: Vec<f32> = (0..dim).map(|i| (i as f32 + 1.0) / 10.0).collect();
    let negated: Vec<f32> = base.iter().map(|v| -v).collect();
    let orthogonal: Vec<f32> = (0..dim)
      .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
      .collect();
    let mut rows = vec![base.clone(), negated.clone()];
    if row_count > 2 {
      rows.push(orthogonal.clone());
    }
    if row_count > 3 {
      rows.push(base.clone());
    }
    rows.truncate(row_count);
    let ids_npy = write_npy_ids(&id_refs, 8, false);
    let vectors_npy = write_npy_f4(&rows, dim, false);
    write_npz(&dir.join(PROTOTYPES_NPZ), &ids_npy, &vectors_npy).expect("write npz");
  }

  #[test]
  fn store_loads_confirmed_profiles_only() {
    let dir = temp_dir("load");
    synthetic_store(&dir, 1, 4, 4, 4);
    let store = SpeakerStore::load(&dir, 4).expect("load store");
    assert_eq!(store.dim, 4);
    assert_eq!(store.profiles.len(), 2, "provisional profile is skipped");
    assert_eq!(store.skipped_profiles, 1);
    let named = store
      .profiles
      .iter()
      .find(|p| p.id == "spk_0001")
      .expect("named");
    assert_eq!(named.prototypes.len(), 2);
    assert_eq!(named.declared_prototypes, 2);
    assert_eq!(named.label(), "Ada Q");
    let unnamed = store
      .profiles
      .iter()
      .find(|p| p.id == "spk_0002")
      .expect("unnamed");
    assert_eq!(unnamed.name, None);
    assert_eq!(unnamed.label(), "spk_0002", "unnamed profile labels by id");
    assert_eq!(store.speakers_json_sha256.len(), 64);
    assert_eq!(store.prototypes_npz_sha256.len(), 64);
  }

  #[test]
  fn store_rejects_unsupported_version() {
    let dir = temp_dir("version");
    synthetic_store(&dir, 2, 4, 4, 4);
    let error = SpeakerStore::load(&dir, 4).expect_err("version 2 is refused");
    assert!(error.to_string().contains("only version 1 is supported"));
  }

  #[test]
  fn store_rejects_embedder_dim_mismatch() {
    let dir = temp_dir("dim");
    synthetic_store(&dir, 1, 4, 3, 3);
    let error = SpeakerStore::load(&dir, 192).expect_err("dim must match the embedder");
    assert!(
      format!("{error:#}").contains("expected 192 dimensions"),
      "chain: {error:#}"
    );
  }

  #[test]
  fn degenerate_widths_are_refused_instead_of_panicking() {
    // `chunks_exact(0)` panics, so a zero-width member is a data error, never a decode.
    let vectors = NpyHeader {
      descr: "<f4".to_string(),
      fortran_order: false,
      shape: vec![2, 0],
    };
    let error = decode_f32_matrix(&vectors, &[], 0).expect_err("zero-width prototype rows");
    assert!(
      format!("{error:#}").contains("zero-width"),
      "chain: {error:#}"
    );

    let ids = NpyHeader {
      descr: "<U0".to_string(),
      fortran_order: false,
      shape: vec![1],
    };
    let error = decode_unicode_ids(&ids, &[]).expect_err("zero-width profile ids");
    assert!(
      format!("{error:#}").contains("zero-width"),
      "chain: {error:#}"
    );

    // A zero-dimensional embedder is refused before any member is decoded.
    let dir = temp_dir("zero-dim");
    synthetic_store(&dir, 1, 0, 2, 2);
    let error = SpeakerStore::load(&dir, 0).expect_err("a 0-dimensional model cannot match");
    assert!(
      format!("{error:#}").contains("0-dimensional"),
      "chain: {error:#}"
    );
  }

  #[test]
  fn store_rejects_id_vector_mismatch_and_unknown_id() {
    let dir = temp_dir("id-mismatch");
    synthetic_store(&dir, 1, 4, 3, 4);
    let error = SpeakerStore::load(&dir, 4).expect_err("3 ids vs 4 vectors");
    assert!(
      format!("{error:#}").contains("does not match 4 vector rows"),
      "chain: {error:#}"
    );

    let dir = temp_dir("unknown-id");
    fs::create_dir_all(&dir).expect("dir");
    let json = serde_json::json!({
      "version": 1,
      "speakers": { "spk_0001": { "name": "Ada Q", "status": "confirmed", "prototypes": 1 } }
    });
    fs::write(dir.join(STORE_JSON), json.to_string()).expect("write json");
    let ids = write_npy_ids(&["spk_9999"], 8, false);
    let vectors = write_npy_f4(&[vec![1.0, 0.0, 0.0, 0.0]], 4, false);
    write_npz(&dir.join(PROTOTYPES_NPZ), &ids, &vectors).expect("npz");
    let error = SpeakerStore::load(&dir, 4).expect_err("unknown profile id");
    assert!(error.to_string().contains("unknown profile spk_9999"));
  }

  #[test]
  fn store_rejects_non_finite_vectors_and_declared_count_mismatch() {
    let dir = temp_dir("load-corrupt");
    synthetic_store(&dir, 1, 4, 4, 4);
    let json: serde_json::Value =
      serde_json::from_slice(&fs::read(dir.join(STORE_JSON)).expect("read json")).expect("json");
    let mut edited = json.as_object().expect("object").clone();
    edited["speakers"]["spk_0001"]["prototypes"] = serde_json::json!(5);
    fs::write(
      dir.join(STORE_JSON),
      serde_json::to_vec_pretty(&serde_json::Value::Object(edited)).expect("encode"),
    )
    .expect("write json");
    let error = SpeakerStore::load(&dir, 4).expect_err("declared count must be checked");
    assert!(
      error.to_string().contains("declares 5 prototypes"),
      "{error:#}"
    );

    let dir = temp_dir("load-nan");
    let ids_npy = write_npy_ids(&["spk_0001"], 8, false);
    let vectors_npy = write_npy_f4(&[vec![f32::NAN, 0.5, 0.5, 0.5]], 4, false);
    write_npz(&dir.join(PROTOTYPES_NPZ), &ids_npy, &vectors_npy).expect("write npz");
    fs::write(
      dir.join(STORE_JSON),
      serde_json::to_vec_pretty(&serde_json::json!({
        "version": 1,
        "speakers": { "spk_0001": { "name": "Ada Q", "status": "confirmed", "prototypes": 1 } }
      }))
      .expect("encode"),
    )
    .expect("write json");
    let error = SpeakerStore::load(&dir, 4).expect_err("non-finite vectors must be rejected");
    assert!(error.to_string().contains("non-finite"), "{error:#}");
  }

  #[test]
  fn match_uses_max_cosine_and_respects_threshold() {
    let dir = temp_dir("match");
    synthetic_store(&dir, 1, 4, 3, 3);
    let store = SpeakerStore::load(&dir, 4).expect("load store");
    let base: Vec<f32> = (0..4).map(|i| (i as f32 + 1.0) / 10.0).collect();
    let matched = store
      .best_match(&[base.clone(), vec![0.0; 4]])
      .expect("own prototype matches");
    assert_eq!(matched.profile_id, "spk_0001");
    assert_eq!(matched.name.as_deref(), Some("Ada Q"));
    assert!(
      (matched.score - 1.0).abs() < 1e-5,
      "self cosine is 1: {matched:?}"
    );

    let orthogonal: Vec<f32> = (0..4)
      .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
      .collect();
    let other = store
      .best_match(&[orthogonal])
      .expect("orthogonal vector is spk_0002's prototype");
    assert_eq!(other.profile_id, "spk_0002");
    assert_eq!(other.name, None);
    assert_eq!(other.label(), "spk_0002");

    let noise: Vec<f32> = (0..4).map(|i| (i as f32 - 1.5) * 0.3).collect();
    let scores = store.scores(&[noise]);
    assert_eq!(scores.len(), store.profiles.len());
    assert!(
      store
        .best_match_with_threshold(&[vec![0.0; 4]], MATCH_THRESHOLD)
        .is_none(),
      "a zero vector never matches"
    );
    assert!(
      store.best_match(&[]).is_none(),
      "no prototypes means no match"
    );
  }

  #[test]
  fn enrolled_profiles_are_exposed() {
    let dir = temp_dir("enrolled-profiles");
    synthetic_store(&dir, 1, 4, 4, 4);
    let store = SpeakerStore::load(&dir, 4).expect("load store");
    let profiles = store.enrolled_profiles();
    assert_eq!(profiles.len(), store.profiles.len());
    assert!(profiles.iter().all(|profile| !profile.id.is_empty()));
    let query = vec![vec![1.0, 0.0, 0.0, 0.0]];
    let candidates = store.candidates(&query, 2);
    assert!(!candidates.is_empty());
    assert!(candidates.len() <= 2);
    assert!(
      candidates
        .iter()
        .all(|candidate| candidate.score.is_finite())
    );
    let (matched, combined) = store.match_and_candidates(&query, 2);
    assert_eq!(matched, store.best_match(&query));
    assert_eq!(combined, candidates);
    fs::remove_dir_all(dir).unwrap();
  }

  #[test]
  fn speaker_match_margin_rejects_ambiguous_profile() {
    let dir = temp_dir("match-margin");
    let json = serde_json::json!({
      "version": 1,
      "next_id": 3,
      "last_mint_ts": 0,
      "speakers": {
        "spk_0001": { "name": "Ada Q", "status": "confirmed", "prototypes": 1 },
        "spk_0002": { "name": "Grace R", "status": "confirmed", "prototypes": 1 }
      }
    });
    fs::write(
      dir.join(STORE_JSON),
      serde_json::to_vec_pretty(&json).expect("json"),
    )
    .expect("write json");
    let ids = write_npy_ids(&["spk_0001", "spk_0002"], 8, false);
    let vectors = write_npy_f4(&[vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]], 3, false);
    write_npz(&dir.join(PROTOTYPES_NPZ), &ids, &vectors).expect("write npz");
    let store = SpeakerStore::load(&dir, 3).expect("load store");

    let clear = vec![0.8_f32, 0.6, 0.0];
    let clear_match = store.best_match(&[clear]).expect("clear winner matches");
    assert_eq!(clear_match.profile_id, "spk_0001");
    assert!(clear_match.score > 0.75);

    let ambiguous = vec![0.75_f32, 0.66, 0.0];
    let abs = store
      .best_match_with_threshold(std::slice::from_ref(&ambiguous), MATCH_THRESHOLD)
      .expect("absolute floor alone accepts the ambiguous centroid");
    assert_eq!(abs.profile_id, "spk_0001");
    assert!(
      store.best_match(&[ambiguous]).is_none(),
      "top1-top2 gap below MATCH_MARGIN must reject the ambiguous profile"
    );
    fs::remove_dir_all(dir).unwrap();
  }

  #[test]
  fn scores_are_sorted_best_first() {
    let dir = temp_dir("scores");
    synthetic_store(&dir, 1, 4, 3, 3);
    let store = SpeakerStore::load(&dir, 4).expect("load store");
    let base: Vec<f32> = (0..4).map(|i| (i as f32 + 1.0) / 10.0).collect();
    let scores = store.scores(&[base]);
    assert_eq!(scores[0].0.id, "spk_0001");
    assert!(scores[0].1 >= scores[1].1, "sorted descending");
  }

  #[test]
  fn npy_header_v2_and_utf32_ids_round_trip() {
    let ids = write_npy_ids(&["spk_0001", "spk_0029"], 8, true);
    let (header, data) = parse_npy_header(&ids).expect("v2 header parses");
    assert_eq!(header.descr, "<U8");
    assert_eq!(header.shape, vec![2]);
    assert!(!header.fortran_order);
    assert_eq!(
      decode_unicode_ids(&header, data).expect("ids"),
      ["spk_0001", "spk_0029"]
    );
  }

  #[test]
  fn npy_rejects_wrong_descr_fortran_order_and_big_endian() {
    let header = NpyHeader {
      descr: ">f4".to_string(),
      fortran_order: false,
      shape: vec![1, 4],
    };
    let error = decode_f32_matrix(&header, &[0u8; 16], 4).expect_err("big-endian refused");
    assert!(error.to_string().contains("only little-endian float32"));

    let header = NpyHeader {
      descr: "<f4".to_string(),
      fortran_order: true,
      shape: vec![1, 4],
    };
    assert!(
      decode_f32_matrix(&header, &[0u8; 16], 4)
        .expect_err("fortran order refused")
        .to_string()
        .contains("Fortran-ordered")
    );

    let header = NpyHeader {
      descr: "S8".to_string(),
      fortran_order: false,
      shape: vec![1],
    };
    assert!(
      decode_unicode_ids(&header, &[0u8; 8])
        .expect_err("byte ids refused")
        .to_string()
        .contains("only fixed-width unicode")
    );
  }

  #[test]
  fn npy_rejects_not_an_array_and_bad_version() {
    assert!(
      parse_npy_header(b"PK\x03\x04junk")
        .expect_err("not npy")
        .to_string()
        .contains("not a numpy .npy array")
    );
    let mut bytes = vec![0u8; 64];
    bytes[0..6].copy_from_slice(b"\x93NUMPY");
    bytes[6] = 9;
    assert!(
      parse_npy_header(&bytes)
        .expect_err("future npy version")
        .to_string()
        .contains("unsupported .npy format version 9")
    );
  }

  #[test]
  fn store_dir_prefers_override() {
    let dir = temp_dir("store-dir");
    assert_eq!(resolve_store_dir(Some(&dir)), dir);
    assert_eq!(resolve_store_dir(None), PathBuf::from(DEFAULT_STORE_DIR));
    assert_eq!(
      resolve_store_dir(Some(&PathBuf::from("/opt/dnotetaker-speakers"))),
      PathBuf::from("/opt/dnotetaker-speakers")
    );
  }

  #[test]
  fn cosine_is_orthogonal_and_parallel_aware() {
    assert!((cosine(&[1.0, 0.0], &[1.0, 0.0]) - 1.0).abs() < 1e-6);
    assert!(cosine(&[1.0, 0.0], &[0.0, 1.0]).abs() < 1e-6);
    assert!((cosine(&[1.0, 0.0], &[-1.0, 0.0]) + 1.0).abs() < 1e-6);
    assert_eq!(cosine(&[0.0, 0.0], &[1.0, 1.0]), 0.0);
    assert_eq!(cosine(&[1.0], &[1.0, 2.0]), 0.0);
  }
}
