//! Mutable per-session speaker identity map (`notes/<session>/speakers.json`).
//!
//! `transcript.jsonl` stays append-only and records only the track-local diarizer label
//! (`S1..Sn`/`U`). This sidecar resolves those labels to enrolled profile ids/names or
//! hand-edited names per track, so fixing who said what never rewrites transcript lines.
//! Auto updates never overwrite entries whose `source` is manual; an omitted `source`
//! defaults to manual so a hand-written file is protected by default.

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

/// Session-level speaker map file name inside the session directory. Distinct from the
/// enrolled store at `speakers/speakers.json`.
pub const SESSION_SPEAKERS_FILE: &str = "speakers.json";
/// Schema version of the session speaker map.
pub const SESSION_SPEAKERS_VERSION: u32 = 1;

/// How a label's identity was produced. Missing `source` in JSON means [`Self::Manual`]
/// so hand-edited entries are never overwritten by auto matching; any other value is
/// rejected on load rather than silently coerced.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SpeakerSource {
  Auto,
  #[default]
  Manual,
}

impl SpeakerSource {
  pub fn is_auto(self) -> bool {
    matches!(self, Self::Auto)
  }
}

/// One resolved local label. `speaker_id`/`speaker_name` may both be absent (fallback to
/// the local label); an unnamed enrolled profile keeps its id only.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct SpeakerLabelEntry {
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub speaker_id: Option<String>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub speaker_name: Option<String>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub speaker_score: Option<f32>,
  #[serde(default)]
  pub source: SpeakerSource,
}

/// Evidence carried on a finalized turn into an auto sidecar update.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AutoIdentity<'a> {
  pub speaker_id: &'a str,
  pub speaker_name: Option<&'a str>,
  pub speaker_score: Option<f32>,
}

/// Versioned map: `tracks.<track_id>.<local_label>`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionSpeakers {
  #[serde(default = "default_version")]
  pub version: u32,
  #[serde(default)]
  pub tracks: BTreeMap<String, BTreeMap<String, SpeakerLabelEntry>>,
}

fn default_version() -> u32 {
  SESSION_SPEAKERS_VERSION
}

impl Default for SessionSpeakers {
  fn default() -> Self {
    Self {
      version: SESSION_SPEAKERS_VERSION,
      tracks: BTreeMap::new(),
    }
  }
}

pub fn session_speakers_path(session_dir: &Path) -> PathBuf {
  session_dir.join(SESSION_SPEAKERS_FILE)
}

impl SessionSpeakers {
  /// Loads the sidecar; a missing file is an empty map (not an error).
  pub fn load(path: &Path) -> Result<Self> {
    let text = match fs::read_to_string(path) {
      Ok(text) => text,
      Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Self::default()),
      Err(error) => return Err(error).with_context(|| format!("read {}", path.display())),
    };
    let map: Self =
      serde_json::from_str(&text).with_context(|| format!("parse {}", path.display()))?;
    ensure!(
      map.version == SESSION_SPEAKERS_VERSION,
      "{} declares version {}, only version {} is supported",
      path.display(),
      map.version,
      SESSION_SPEAKERS_VERSION
    );
    for (track, labels) in &map.tracks {
      for (label, entry) in labels {
        ensure!(
          !track.is_empty() && !label.is_empty(),
          "{} has an empty track or speaker label",
          path.display()
        );
        ensure!(
          entry.speaker_score.is_none_or(f32::is_finite),
          "{} has a non-finite speaker_score for {track}/{label}",
          path.display()
        );
      }
    }
    Ok(map)
  }

  pub fn load_for_session(session_dir: &Path) -> Result<Self> {
    Self::load(&session_speakers_path(session_dir))
  }

  /// Writes the map atomically via `speakers.json.tmp` + rename, with sync_all before
  /// rename and a best-effort directory sync.
  pub fn save_atomic(&self, path: &Path) -> Result<()> {
    let mut bytes = serde_json::to_vec_pretty(self).context("serialize session speakers")?;
    bytes.push(b'\n');
    let tmp = path.with_extension("json.tmp");
    let result = (|| -> Result<()> {
      let mut file = OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .open(&tmp)
        .with_context(|| format!("open {}", tmp.display()))?;
      file
        .write_all(&bytes)
        .with_context(|| format!("write {}", tmp.display()))?;
      file
        .sync_all()
        .with_context(|| format!("sync {}", tmp.display()))?;
      drop(file);
      fs::rename(&tmp, path).with_context(|| format!("replace {}", path.display()))?;
      if let Some(parent) = path.parent()
        && let Ok(dir) = fs::File::open(parent)
      {
        let _ = dir.sync_all();
      }
      Ok(())
    })();
    if result.is_err() {
      let _ = fs::remove_file(&tmp);
    }
    result
  }

  pub fn entry(&self, track_id: &str, speaker: &str) -> Option<&SpeakerLabelEntry> {
    self.tracks.get(track_id)?.get(speaker)
  }

  /// Display label resolution: sidecar entry first (manual or auto), then legacy
  /// transcript fields, then the local label. An explicit sidecar entry with both fields
  /// absent resolves to the local label instead of falling back to stale legacy data.
  pub fn resolve<'a>(
    &'a self,
    track_id: &str,
    speaker: &'a str,
    legacy_id: Option<&'a str>,
    legacy_name: Option<&'a str>,
  ) -> &'a str {
    if let Some(entry) = self.entry(track_id, speaker) {
      return non_blank(entry.speaker_name.as_deref())
        .or_else(|| non_blank(entry.speaker_id.as_deref()))
        .unwrap_or(speaker);
    }
    legacy_label(speaker, legacy_id, legacy_name)
  }
}

fn non_blank(value: Option<&str>) -> Option<&str> {
  value.filter(|text| !text.trim().is_empty())
}

/// Shared display fallback for legacy embedded identity fields: enrolled name, then
/// profile id, then the local label, ignoring blank strings.
pub fn legacy_label<'a>(
  speaker: &'a str,
  legacy_id: Option<&'a str>,
  legacy_name: Option<&'a str>,
) -> &'a str {
  non_blank(legacy_name)
    .or_else(|| non_blank(legacy_id))
    .unwrap_or(speaker)
}

/// Updates one auto entry in the sidecar file, re-reading the current file first so
/// existing manual entries and better auto evidence are preserved. Returns `Ok(true)`
/// when the file changed. The file is owned by the transcript worker while a recording
/// is active; hand-editing is expected only for stopped sessions (including while the
/// review screen is open).
pub fn update_auto_mapping(
  path: &Path,
  track_id: &str,
  speaker: &str,
  identity: AutoIdentity<'_>,
) -> Result<bool> {
  if speaker.is_empty() || identity.speaker_id.is_empty() {
    return Ok(false);
  }
  let mut map = SessionSpeakers::load(path)?;
  let track = map.tracks.entry(track_id.to_string()).or_default();
  let existing = track.get(speaker);
  if let Some(existing) = existing {
    if !existing.source.is_auto() {
      return Ok(false);
    }
    if let Some(old_score) = existing.speaker_score
      && identity
        .speaker_score
        .is_none_or(|new_score| new_score <= old_score)
    {
      return Ok(false);
    }
  }
  let next = SpeakerLabelEntry {
    speaker_id: Some(identity.speaker_id.to_string()),
    speaker_name: identity.speaker_name.map(str::to_string),
    speaker_score: identity.speaker_score,
    source: SpeakerSource::Auto,
  };
  if existing == Some(&next) {
    return Ok(false);
  }
  track.insert(speaker.to_string(), next);
  map.save_atomic(path)?;
  Ok(true)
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
      "dnotetaker-speaker-map-{tag}-{}-{unique}",
      std::process::id()
    ));
    fs::create_dir_all(&path).expect("create temp dir");
    path
  }

  #[test]
  fn speaker_map_round_trips_and_manual_wins() {
    let dir = temp_dir("roundtrip");
    let path = session_speakers_path(&dir);
    assert!(!path.exists());
    let missing = SessionSpeakers::load(&path).expect("missing sidecar is empty");
    assert!(missing.tracks.is_empty());

    assert!(
      update_auto_mapping(
        &path,
        "01-mic",
        "S2",
        AutoIdentity {
          speaker_id: "spk_0005",
          speaker_name: Some("Elvis"),
          speaker_score: Some(0.72),
        }
      )
      .expect("auto insert"),
      "first auto identity writes the sidecar"
    );
    let loaded = SessionSpeakers::load(&path).expect("load sidecar");
    let entry = loaded.entry("01-mic", "S2").expect("entry");
    assert_eq!(entry.speaker_id.as_deref(), Some("spk_0005"));
    assert_eq!(entry.speaker_name.as_deref(), Some("Elvis"));
    assert_eq!(entry.source, SpeakerSource::Auto);
    assert_eq!(loaded.resolve("01-mic", "S2", None, None), "Elvis");
    assert_eq!(
      loaded.resolve("01-mic", "S1", Some("legacy_id"), Some("Legacy Name")),
      "Legacy Name",
      "absent sidecar entries fall back to legacy transcript fields"
    );
    assert_eq!(
      loaded.resolve("02-out", "S2", None, None),
      "S2",
      "track ids keep duplicate local labels separate"
    );
    assert!(
      !path.with_extension("json.tmp").exists(),
      "temp file removed"
    );

    assert!(
      !update_auto_mapping(
        &path,
        "01-mic",
        "S2",
        AutoIdentity {
          speaker_id: "spk_0005",
          speaker_name: Some("Elvis"),
          speaker_score: Some(0.60),
        }
      )
      .expect("lower score ignored"),
      "a weaker auto score must not overwrite better evidence"
    );
    assert!(
      update_auto_mapping(
        &path,
        "01-mic",
        "S2",
        AutoIdentity {
          speaker_id: "spk_0005",
          speaker_name: Some("Elvis"),
          speaker_score: Some(0.88),
        }
      )
      .expect("higher score updates"),
      "a stronger auto score replaces the old one"
    );

    // Hand edit: omit source (defaults to manual) and correct the name.
    let mut manual = SessionSpeakers::load(&path).expect("reload");
    manual
      .tracks
      .get_mut("01-mic")
      .unwrap()
      .get_mut("S2")
      .unwrap()
      .speaker_name = Some("Elvis (manual)".to_string());
    manual
      .tracks
      .get_mut("01-mic")
      .unwrap()
      .get_mut("S2")
      .unwrap()
      .source = SpeakerSource::Manual;
    manual.save_atomic(&path).expect("save manual");
    assert!(
      !update_auto_mapping(
        &path,
        "01-mic",
        "S2",
        AutoIdentity {
          speaker_id: "spk_0001",
          speaker_name: Some("Efren"),
          speaker_score: Some(0.99),
        }
      )
      .expect("manual protected"),
      "manual entries must never be overwritten by auto matching"
    );
    let loaded = SessionSpeakers::load(&path).expect("reload manual");
    assert_eq!(loaded.resolve("01-mic", "S2", None, None), "Elvis (manual)");
    assert_eq!(
      loaded.entry("01-mic", "S2").unwrap().source,
      SpeakerSource::Manual
    );

    // A hand-written file with omitted `source` is manual by default.
    fs::write(
      &path,
      r#"{"version":1,"tracks":{"01-mic":{"S1":{"speaker_id":"spk_0001","speaker_name":"Efren"}}}}"#,
    )
    .expect("write hand file");
    let hand = SessionSpeakers::load(&path).expect("hand file loads");
    assert_eq!(
      hand.entry("01-mic", "S1").unwrap().source,
      SpeakerSource::Manual
    );
    assert!(
      !update_auto_mapping(
        &path,
        "01-mic",
        "S1",
        AutoIdentity {
          speaker_id: "spk_0002",
          speaker_name: Some("Octavio"),
          speaker_score: Some(0.99),
        }
      )
      .expect("omitted source is manual")
    );
    assert_eq!(
      SessionSpeakers::load(&path)
        .unwrap()
        .resolve("01-mic", "S1", None, None),
      "Efren"
    );

    // Unknown `source` values are rejected instead of being silently coerced.
    fs::write(
      &path,
      r#"{"version":1,"tracks":{"01-mic":{"S1":{"speaker_name":"Efren","source":"Manual"}}}}"#,
    )
    .expect("write bad source");
    let error = SessionSpeakers::load(&path).expect_err("capitalized source is rejected");
    assert!(error.to_string().contains("parse"), "{error:#}");

    fs::write(&path, "{not json").expect("corrupt sidecar");
    assert!(SessionSpeakers::load(&path).is_err());
    fs::remove_dir_all(dir).unwrap();
  }
}
