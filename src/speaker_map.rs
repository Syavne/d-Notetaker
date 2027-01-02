//! Per-session speaker identity files.
//!
//! `transcript.jsonl` stays append-only and records only the track-local diarizer label
//! (`S1..Sn`/`U`). Identity is split into two files with one writer each so the speaker
//! panel can edit live during a recording without racing the transcript worker:
//!
//! - `speakers.json`: manual overrides, owned by the TUI speaker panel.
//! - `speakers.auto.json`: automatic evidence (best policy match, score, and top
//!   candidates from the enrolled store), owned by the transcript worker.
//!
//! Display resolution precedence is manual override, then automatic evidence, then
//! legacy identity fields embedded in old transcript lines, then the local label.

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

use crate::speakers::SpeakerCandidate;

/// Manual override file inside the session directory. Distinct from the enrolled store
/// at `speakers/speakers.json`.
pub const SESSION_SPEAKERS_FILE: &str = "speakers.json";
/// Automatic evidence file inside the session directory, written by the transcript
/// worker.
pub const SESSION_AUTO_SPEAKERS_FILE: &str = "speakers.auto.json";
/// Schema version of both session speaker files.
pub const SESSION_SPEAKERS_VERSION: u32 = 1;

/// One manual label override; every loaded entry must carry at least one non-blank
/// `speaker_id` or `speaker_name` (blank entries are rejected on load).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct SpeakerLabelEntry {
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub speaker_id: Option<String>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub speaker_name: Option<String>,
}

/// One label's automatic evidence: the policy-approved match (if any) and the top
/// candidates from the enrolled store, including rejected/ambiguous ones.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct AutoSpeakerEntry {
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub speaker_id: Option<String>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub speaker_name: Option<String>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub speaker_score: Option<f32>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub candidates: Vec<SpeakerCandidate>,
}

/// Manual override map: `tracks.<track_id>.<local_label>`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionSpeakers {
  #[serde(default = "default_version")]
  pub version: u32,
  #[serde(default)]
  pub tracks: BTreeMap<String, BTreeMap<String, SpeakerLabelEntry>>,
}

/// Automatic evidence map: `tracks.<track_id>.<local_label>`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionAutoSpeakers {
  #[serde(default = "default_version")]
  pub version: u32,
  #[serde(default)]
  pub tracks: BTreeMap<String, BTreeMap<String, AutoSpeakerEntry>>,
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

impl Default for SessionAutoSpeakers {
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

pub fn session_auto_speakers_path(session_dir: &Path) -> PathBuf {
  session_dir.join(SESSION_AUTO_SPEAKERS_FILE)
}

/// Which layer supplied a resolved display identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IdentitySource {
  Manual,
  Auto,
  Legacy,
  Local,
}

impl IdentitySource {
  pub fn label(self) -> &'static str {
    match self {
      Self::Manual => "manual",
      Self::Auto => "auto",
      Self::Legacy => "legacy",
      Self::Local => "unmatched",
    }
  }
}

/// Resolved identity for one `(track_id, label)` row of the speaker panel.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedIdentity<'a> {
  pub display_name: &'a str,
  pub source: IdentitySource,
  pub speaker_id: Option<&'a str>,
  pub score: Option<f32>,
  pub candidates: &'a [SpeakerCandidate],
}

/// Manual override write: `speakers.json` is owned by the TUI speaker panel.
pub fn set_manual_identity(
  path: &Path,
  track_id: &str,
  speaker: &str,
  speaker_id: Option<&str>,
  speaker_name: Option<&str>,
) -> Result<bool> {
  ensure!(
    !track_id.is_empty() && !speaker.is_empty(),
    "manual identity needs a track id and speaker label"
  );
  let speaker_id = non_blank_owned(speaker_id);
  let speaker_name = non_blank_owned(speaker_name);
  ensure!(
    speaker_id.is_some() || speaker_name.is_some(),
    "manual identity needs speaker_id or speaker_name"
  );
  let mut map = SessionSpeakers::load(path)?;
  let entry = SpeakerLabelEntry {
    speaker_id,
    speaker_name,
  };
  let track = map.tracks.entry(track_id.to_string()).or_default();
  if track.get(speaker) == Some(&entry) {
    return Ok(false);
  }
  track.insert(speaker.to_string(), entry);
  map.save_atomic(path)?;
  Ok(true)
}

/// Removes a manual override so resolution falls back to automatic evidence/legacy/local.
pub fn clear_manual_identity(path: &Path, track_id: &str, speaker: &str) -> Result<bool> {
  let mut map = SessionSpeakers::load(path)?;
  let Some(track) = map.tracks.get_mut(track_id) else {
    return Ok(false);
  };
  if track.remove(speaker).is_none() {
    return Ok(false);
  }
  if track.is_empty() {
    map.tracks.remove(track_id);
  }
  map.save_atomic(path)?;
  Ok(true)
}

/// Evidence carried on a finalized turn into an automatic evidence update.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AutoEvidence<'a> {
  pub speaker_id: Option<&'a str>,
  pub speaker_name: Option<&'a str>,
  pub speaker_score: Option<f32>,
  pub candidates: &'a [SpeakerCandidate],
}

impl SessionSpeakers {
  /// Loads the manual map; a missing file is an empty map (not an error).
  pub fn load(path: &Path) -> Result<Self> {
    let Some(text) = read_optional(path)? else {
      return Ok(Self::default());
    };
    let map: Self =
      serde_json::from_str(&text).with_context(|| format!("parse {}", path.display()))?;
    validate_version(path, map.version)?;
    for (track, labels) in &map.tracks {
      for (label, entry) in labels {
        ensure!(
          !track.is_empty() && !label.is_empty(),
          "{} has an empty track or speaker label",
          path.display()
        );
        ensure!(
          non_blank(entry.speaker_id.as_deref()).is_some()
            || non_blank(entry.speaker_name.as_deref()).is_some(),
          "{} has an empty manual entry for {track}/{label}",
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
    save_json_atomic(path, self, "session speakers")
  }

  pub fn entry(&self, track_id: &str, speaker: &str) -> Option<&SpeakerLabelEntry> {
    self.tracks.get(track_id)?.get(speaker)
  }
}

impl SessionAutoSpeakers {
  /// Loads automatic evidence; a missing file is an empty map (not an error).
  pub fn load(path: &Path) -> Result<Self> {
    let Some(text) = read_optional(path)? else {
      return Ok(Self::default());
    };
    let map: Self =
      serde_json::from_str(&text).with_context(|| format!("parse {}", path.display()))?;
    validate_version(path, map.version)?;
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
        for candidate in &entry.candidates {
          ensure!(
            !candidate.profile_id.is_empty() && candidate.score.is_finite(),
            "{} has an invalid candidate for {track}/{label}",
            path.display()
          );
        }
      }
    }
    Ok(map)
  }

  pub fn load_for_session(session_dir: &Path) -> Result<Self> {
    Self::load(&session_auto_speakers_path(session_dir))
  }

  /// Writes automatic evidence atomically via `speakers.auto.json.tmp` + rename.
  pub fn save_atomic(&self, path: &Path) -> Result<()> {
    save_json_atomic(path, self, "session auto speakers")
  }

  pub fn entry(&self, track_id: &str, speaker: &str) -> Option<&AutoSpeakerEntry> {
    self.tracks.get(track_id)?.get(speaker)
  }
}

fn read_optional(path: &Path) -> Result<Option<String>> {
  match fs::read_to_string(path) {
    Ok(text) => Ok(Some(text)),
    Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
    Err(error) => Err(error).with_context(|| format!("read {}", path.display())),
  }
}

fn validate_version(path: &Path, version: u32) -> Result<()> {
  ensure!(
    version == SESSION_SPEAKERS_VERSION,
    "{} declares version {}, only version {} is supported",
    path.display(),
    version,
    SESSION_SPEAKERS_VERSION
  );
  Ok(())
}

fn save_json_atomic<T: Serialize>(path: &Path, value: &T, what: &str) -> Result<()> {
  let mut bytes = serde_json::to_vec_pretty(value).with_context(|| format!("serialize {what}"))?;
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

/// Loads both session maps; a corrupt file yields an empty map for that layer and an
/// error message, so the other layer keeps working and the TUI can surface the problem.
pub fn load_session_maps(
  session_dir: &Path,
) -> (SessionSpeakers, SessionAutoSpeakers, Option<String>) {
  let mut errors: Vec<String> = Vec::new();
  let manual = match SessionSpeakers::load_for_session(session_dir) {
    Ok(map) => map,
    Err(error) => {
      errors.push(format!("speakers.json: {error:#}"));
      SessionSpeakers::default()
    }
  };
  let auto = match SessionAutoSpeakers::load_for_session(session_dir) {
    Ok(map) => map,
    Err(error) => {
      errors.push(format!("speakers.auto.json: {error:#}"));
      SessionAutoSpeakers::default()
    }
  };
  let error = if errors.is_empty() {
    None
  } else {
    Some(errors.join("; "))
  };
  (manual, auto, error)
}

fn non_blank(value: Option<&str>) -> Option<&str> {
  value.filter(|text| !text.trim().is_empty())
}

fn non_blank_owned(value: Option<&str>) -> Option<String> {
  value
    .map(str::trim)
    .filter(|text| !text.is_empty())
    .map(str::to_string)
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

/// Merges automatic evidence for one label, keeping the best-scoring approved match and
/// the latest candidate list. The transcript worker is the only writer of this file.
pub fn update_auto_evidence(
  path: &Path,
  track_id: &str,
  speaker: &str,
  evidence: AutoEvidence<'_>,
) -> Result<bool> {
  if track_id.is_empty() || speaker.is_empty() {
    return Ok(false);
  }
  let has_match = evidence
    .speaker_id
    .is_some_and(|speaker_id| !speaker_id.is_empty());
  if !has_match && evidence.candidates.is_empty() {
    return Ok(false);
  }
  let mut map = SessionAutoSpeakers::load(path)?;
  let track = map.tracks.entry(track_id.to_string()).or_default();
  let existing = track.get(speaker).cloned();
  let mut next = existing.clone().unwrap_or_default();
  if has_match {
    let speaker_id = evidence.speaker_id.unwrap_or_default();
    let improves = match (next.speaker_score, evidence.speaker_score) {
      (Some(old_score), Some(new_score)) => new_score > old_score,
      (None, _) => true,
      (Some(_), None) => false,
    };
    if improves {
      next.speaker_id = Some(speaker_id.to_string());
      next.speaker_name = non_blank_owned(evidence.speaker_name);
      next.speaker_score = evidence.speaker_score;
    }
  }
  if !evidence.candidates.is_empty() && next.candidates != evidence.candidates {
    next.candidates = evidence.candidates.to_vec();
  }
  if existing.as_ref() == Some(&next) {
    return Ok(false);
  }
  track.insert(speaker.to_string(), next);
  map.save_atomic(path)?;
  Ok(true)
}

/// Resolves one label's display identity with the precedence manual > auto > legacy >
/// local. `candidates` always comes from the automatic layer so the panel editor can
/// offer the best enrolled matches even while a manual override is active.
pub fn resolve_identity<'a>(
  manual: Option<&'a SpeakerLabelEntry>,
  auto: Option<&'a AutoSpeakerEntry>,
  speaker: &'a str,
  legacy_id: Option<&'a str>,
  legacy_name: Option<&'a str>,
) -> ResolvedIdentity<'a> {
  let candidates = auto.map_or(&[][..], |entry| entry.candidates.as_slice());
  if let Some(entry) = manual {
    if let Some(name) = non_blank(entry.speaker_name.as_deref()) {
      return ResolvedIdentity {
        display_name: name,
        source: IdentitySource::Manual,
        speaker_id: non_blank(entry.speaker_id.as_deref()),
        score: None,
        candidates,
      };
    }
    if let Some(id) = non_blank(entry.speaker_id.as_deref()) {
      return ResolvedIdentity {
        display_name: id,
        source: IdentitySource::Manual,
        speaker_id: Some(id),
        score: None,
        candidates,
      };
    }
  }
  if let Some(entry) = auto {
    if let Some(name) = non_blank(entry.speaker_name.as_deref()) {
      return ResolvedIdentity {
        display_name: name,
        source: IdentitySource::Auto,
        speaker_id: non_blank(entry.speaker_id.as_deref()),
        score: entry.speaker_score.filter(|score| score.is_finite()),
        candidates,
      };
    }
    if let Some(id) = non_blank(entry.speaker_id.as_deref()) {
      return ResolvedIdentity {
        display_name: id,
        source: IdentitySource::Auto,
        speaker_id: Some(id),
        score: entry.speaker_score.filter(|score| score.is_finite()),
        candidates,
      };
    }
  }
  if let Some(name) = non_blank(legacy_name) {
    return ResolvedIdentity {
      display_name: name,
      source: IdentitySource::Legacy,
      speaker_id: non_blank(legacy_id),
      score: None,
      candidates,
    };
  }
  if let Some(id) = non_blank(legacy_id) {
    return ResolvedIdentity {
      display_name: id,
      source: IdentitySource::Legacy,
      speaker_id: Some(id),
      score: None,
      candidates,
    };
  }
  ResolvedIdentity {
    display_name: speaker,
    source: IdentitySource::Local,
    speaker_id: None,
    score: None,
    candidates,
  }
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

  fn candidate(profile_id: &str, name: &str, score: f32) -> SpeakerCandidate {
    SpeakerCandidate {
      profile_id: profile_id.to_string(),
      name: Some(name.to_string()),
      score,
    }
  }

  #[test]
  fn manual_identity_set_and_clear_roundtrip() {
    let dir = temp_dir("manual");
    let path = session_speakers_path(&dir);
    assert!(!path.exists());
    assert!(!clear_manual_identity(&path, "01-mic", "S1").expect("missing map clears as no-op"));

    assert!(
      set_manual_identity(&path, "01-mic", "S2", Some("spk_0005"), Some("Elvis"))
        .expect("set manual")
    );
    assert!(
      !set_manual_identity(&path, "01-mic", "S2", Some(" spk_0005 "), Some(" Elvis "))
        .expect("same entry is a no-op")
    );
    let loaded = SessionSpeakers::load(&path).expect("load manual");
    let entry = loaded.entry("01-mic", "S2").expect("manual entry");
    assert_eq!(entry.speaker_id.as_deref(), Some("spk_0005"));
    assert_eq!(entry.speaker_name.as_deref(), Some("Elvis"));
    assert!(
      !path.with_extension("json.tmp").exists(),
      "temp file removed"
    );

    let resolved = resolve_identity(Some(entry), None, "S2", None, None);
    assert_eq!(resolved.display_name, "Elvis");
    assert_eq!(resolved.source, IdentitySource::Manual);
    assert_eq!(resolved.speaker_id, Some("spk_0005"));

    assert!(set_manual_identity(&path, "01-mic", "S1", None, Some("Efren")).expect("name only"));
    let loaded = SessionSpeakers::load(&path).expect("reload");
    assert!(loaded.entry("01-mic", "S1").unwrap().speaker_id.is_none());
    assert_eq!(
      loaded
        .entry("01-mic", "S1")
        .unwrap()
        .speaker_name
        .as_deref(),
      Some("Efren")
    );

    assert!(clear_manual_identity(&path, "01-mic", "S2").expect("clear S2"));
    assert!(!clear_manual_identity(&path, "01-mic", "S2").expect("clearing again is no-op"));
    let loaded = SessionSpeakers::load(&path).expect("reload");
    assert!(loaded.entry("01-mic", "S2").is_none());
    assert!(loaded.entry("01-mic", "S1").is_some());
    assert!(
      set_manual_identity(&path, "01-mic", "S1", None, Some("   ")).is_err(),
      "blank manual names are rejected"
    );
    fs::remove_dir_all(dir).unwrap();
  }

  #[test]
  fn auto_evidence_keeps_best_match_and_latest_candidates() {
    let dir = temp_dir("auto");
    let path = session_auto_speakers_path(&dir);
    let first_candidates = vec![
      candidate("spk_0005", "Elvis", 0.72),
      candidate("spk_0001", "Efren", 0.64),
    ];
    assert!(
      update_auto_evidence(
        &path,
        "01-mic",
        "S2",
        AutoEvidence {
          speaker_id: Some("spk_0005"),
          speaker_name: Some("Elvis"),
          speaker_score: Some(0.72),
          candidates: &first_candidates,
        }
      )
      .expect("first auto evidence")
    );
    let loaded = SessionAutoSpeakers::load(&path).expect("load auto");
    let entry = loaded.entry("01-mic", "S2").expect("auto entry");
    assert_eq!(entry.speaker_id.as_deref(), Some("spk_0005"));
    assert_eq!(entry.speaker_name.as_deref(), Some("Elvis"));
    assert_eq!(entry.speaker_score, Some(0.72));
    assert_eq!(entry.candidates, first_candidates);
    assert_eq!(
      resolve_identity(None, Some(entry), "S2", None, None).source,
      IdentitySource::Auto
    );
    assert_eq!(
      resolve_identity(None, Some(entry), "S2", None, None).score,
      Some(0.72)
    );

    let second_candidates = vec![
      candidate("spk_0005", "Elvis", 0.60),
      candidate("spk_0001", "Efren", 0.61),
    ];
    assert!(
      update_auto_evidence(
        &path,
        "01-mic",
        "S2",
        AutoEvidence {
          speaker_id: Some("spk_0005"),
          speaker_name: Some("Elvis"),
          speaker_score: Some(0.60),
          candidates: &second_candidates,
        }
      )
      .expect("weaker match keeps identity but updates candidates")
    );
    let loaded = SessionAutoSpeakers::load(&path).expect("reload auto");
    let entry = loaded.entry("01-mic", "S2").expect("entry");
    assert_eq!(
      entry.speaker_score,
      Some(0.72),
      "weaker match must not replace"
    );
    assert_eq!(entry.candidates, second_candidates);
    assert!(
      !update_auto_evidence(
        &path,
        "01-mic",
        "S2",
        AutoEvidence {
          speaker_id: Some("spk_0005"),
          speaker_name: Some("Elvis"),
          speaker_score: Some(0.60),
          candidates: &second_candidates,
        }
      )
      .expect("identical update is a no-op")
    );
    assert!(
      update_auto_evidence(
        &path,
        "01-mic",
        "S2",
        AutoEvidence {
          speaker_id: Some("spk_0001"),
          speaker_name: Some("Efren"),
          speaker_score: Some(0.88),
          candidates: &second_candidates,
        }
      )
      .expect("stronger match replaces identity")
    );
    let entry = SessionAutoSpeakers::load(&path)
      .unwrap()
      .entry("01-mic", "S2")
      .unwrap()
      .clone();
    assert_eq!(entry.speaker_id.as_deref(), Some("spk_0001"));
    assert_eq!(entry.speaker_score, Some(0.88));

    // Unmatched label with candidates still creates an evidence row for the panel.
    assert!(
      update_auto_evidence(
        &path,
        "01-mic",
        "S1",
        AutoEvidence {
          speaker_id: None,
          speaker_name: None,
          speaker_score: None,
          candidates: &first_candidates,
        }
      )
      .expect("candidate-only evidence")
    );
    let unmatched = SessionAutoSpeakers::load(&path)
      .unwrap()
      .entry("01-mic", "S1")
      .unwrap()
      .clone();
    assert!(unmatched.speaker_id.is_none());
    assert_eq!(unmatched.candidates, first_candidates);
    assert_eq!(
      resolve_identity(None, Some(&unmatched), "S1", None, None).source,
      IdentitySource::Local
    );
    fs::remove_dir_all(dir).unwrap();
  }

  #[test]
  fn resolution_prefers_manual_then_auto_then_legacy_then_local() {
    let dir = temp_dir("precedence");
    let manual_path = session_speakers_path(&dir);
    let auto_path = session_auto_speakers_path(&dir);
    let candidates = vec![candidate("spk_0005", "Elvis", 0.81)];
    update_auto_evidence(
      &auto_path,
      "01-mic",
      "S2",
      AutoEvidence {
        speaker_id: Some("spk_0005"),
        speaker_name: Some("Elvis"),
        speaker_score: Some(0.81),
        candidates: &candidates,
      },
    )
    .expect("auto evidence");
    set_manual_identity(&manual_path, "01-mic", "S2", None, Some("Efren"))
      .expect("manual override");

    let (manual, auto, error) = load_session_maps(&dir);
    assert!(error.is_none(), "{error:?}");
    let resolved = resolve_identity(
      manual.entry("01-mic", "S2"),
      auto.entry("01-mic", "S2"),
      "S2",
      Some("legacy_id"),
      Some("Legacy Name"),
    );
    assert_eq!(resolved.display_name, "Efren");
    assert_eq!(resolved.source, IdentitySource::Manual);
    assert_eq!(resolved.candidates, candidates.as_slice());

    // No manual entry: auto wins over legacy, and candidates stay available.
    let resolved = resolve_identity(
      manual.entry("01-mic", "S1"),
      auto.entry("01-mic", "S2"),
      "S2",
      Some("legacy_id"),
      Some("Legacy Name"),
    );
    assert_eq!(resolved.display_name, "Elvis");
    assert_eq!(resolved.source, IdentitySource::Auto);
    assert_eq!(resolved.score, Some(0.81));

    // No speaker-map entry: legacy embedded fields fall back, then the local label.
    let legacy = resolve_identity(None, None, "S2", Some("legacy_id"), Some("Legacy Name"));
    assert_eq!(legacy.display_name, "Legacy Name");
    assert_eq!(legacy.source, IdentitySource::Legacy);
    let id_only = resolve_identity(None, None, "S2", Some("spk_0007"), None);
    assert_eq!(id_only.display_name, "spk_0007");
    assert_eq!(id_only.source, IdentitySource::Legacy);
    let local = resolve_identity(None, None, "S2", None, Some("   "));
    assert_eq!(local.display_name, "S2");
    assert_eq!(local.source, IdentitySource::Local);
    let blank_manual = SpeakerLabelEntry::default();
    let resolved = resolve_identity(Some(&blank_manual), None, "S2", None, None);
    assert_eq!(resolved.source, IdentitySource::Local);
    assert_eq!(resolved.display_name, "S2");
    fs::remove_dir_all(dir).unwrap();
  }

  #[test]
  fn manual_map_rejects_blank_entries() {
    let dir = temp_dir("blank-manual");
    let path = session_speakers_path(&dir);
    fs::write(&path, r#"{"version":1,"tracks":{"01-mic":{"S1":{}}}}"#)
      .expect("write blank manual entry");
    let error = SessionSpeakers::load(&path).expect_err("blank entry is rejected");
    assert!(
      error.to_string().contains("empty manual entry"),
      "{error:#}"
    );
    let (_, _, error) = load_session_maps(&dir);
    assert!(
      error.as_deref().unwrap_or("").contains("speakers.json"),
      "{error:?}"
    );
    fs::remove_dir_all(dir).unwrap();
  }

  #[test]
  fn corrupt_files_report_errors_without_hiding_the_other_layer() {
    let dir = temp_dir("corrupt");
    let manual_path = session_speakers_path(&dir);
    let auto_path = session_auto_speakers_path(&dir);
    set_manual_identity(&manual_path, "01-mic", "S1", None, Some("Efren")).expect("manual");
    std::fs::write(&auto_path, "{not json").expect("corrupt auto");
    let (manual, auto, error) = load_session_maps(&dir);
    assert_eq!(
      manual
        .entry("01-mic", "S1")
        .unwrap()
        .speaker_name
        .as_deref(),
      Some("Efren")
    );
    assert!(auto.tracks.is_empty());
    assert!(
      error
        .as_deref()
        .unwrap_or("")
        .contains("speakers.auto.json"),
      "{error:?}"
    );

    std::fs::write(&manual_path, r#"{"version":9,"tracks":{}}"#).expect("bad version");
    let (_, _, error) = load_session_maps(&dir);
    assert!(
      error.as_deref().unwrap_or("").contains("speakers.json"),
      "{error:?}"
    );
    fs::remove_dir_all(dir).unwrap();
  }
}
