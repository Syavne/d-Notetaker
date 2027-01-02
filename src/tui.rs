use crate::pulse::{Device, Pulse, VIRTUAL_SINK_NAME, VirtualSink};
use crate::recorder::{Recorder, RecorderOptions, TrackInfo, TrackState};
use crate::speaker_map::{
  IdentitySource, SessionAutoSpeakers, SessionSpeakers, clear_manual_identity, load_session_maps,
  resolve_identity, session_speakers_path, set_manual_identity,
};
use crate::speakers::{EnrolledProfile, SpeakerCandidate};
use crate::transcript::{TranscriptEntry, read_transcript, transcript_path};
use crate::vad::VadConfig;
use anyhow::{Context, Result};
use chrono::{DateTime, Local};
use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Clear, List, ListItem, ListState, Paragraph};
use ratatui::{DefaultTerminal, Frame};
use signal_hook::SigId;
use signal_hook::consts::signal::{SIGHUP, SIGINT, SIGTERM};
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

const POLL_INTERVAL: Duration = Duration::from_millis(100);

enum Mode {
  Picker,
  Recording(Recorder),
  Review(ReviewState),
}

/// Fallback review page size until the first render measures the pane.
const REVIEW_PAGE_FALLBACK: usize = 10;

struct RecordingSnapshot {
  elapsed: Duration,
  started_at: DateTime<Local>,
  session_dir: PathBuf,
  tracks: Vec<TrackInfo>,
  live_split: bool,
  transcript_available: bool,
  transcript: Vec<TranscriptEntry>,
  manual_speakers: SessionSpeakers,
  auto_speakers: SessionAutoSpeakers,
  speakers_error: Option<String>,
  transcript_dropped: u64,
  transcript_problem: Option<String>,
  /// Audio bytes queued for the recogniser right now; rendered when non-zero.
  transcript_backlog_bytes: u64,
  /// Start-time status lines (`Recorder::notes`): live splitting, speaker-store hashes,
  /// and the reason transcription is off. Rendered instead of being dropped on the floor.
  notes: Vec<String>,
}

/// Post-stop transcript review screen state: the transcript file read once, grouped
/// per-track logical lines, pre-wrapped into the display rows the pane actually renders,
/// and a scroll offset in display rows.
struct ReviewState {
  session_dir: PathBuf,
  transcript_file: PathBuf,
  tracks: Vec<String>,
  /// Parsed transcript lines used for speaker-panel labels and legacy identity fallback.
  entry_list: Vec<TranscriptEntry>,
  /// Manual overrides loaded from `speakers.json` (written by the speaker panel).
  manual_speakers: SessionSpeakers,
  /// Automatic evidence loaded from `speakers.auto.json` (written by the worker).
  auto_speakers: SessionAutoSpeakers,
  profiles: Vec<EnrolledProfile>,
  /// Start-time notes carried over from the session that just ended.
  notes: Vec<String>,
  lines: Vec<String>,
  /// For each logical line, the (time, label) parts when it is a transcript header, so
  /// the header can be wrapped with its two colors intact.
  headers: Vec<Option<(String, String)>>,
  /// `lines` wrapped to the measured pane width. The paragraph is rendered without its own
  /// wrapping so a scroll offset in this list is exactly one terminal row per entry:
  /// `Paragraph::scroll` with `Wrap` offsets rendered rows, not logical lines, so a
  /// logical-line offset can never reach the tail of a wrapped transcript.
  rows: Vec<Line<'static>>,
  /// Row index where each logical line begins; `↑`/`↓` and paging snap to these.
  row_starts: Vec<usize>,
  /// Inner width `rows` were wrapped at; 0 until the first render measures the pane.
  width: usize,
  entries: usize,
  scroll: usize,
  page: usize,
  dropped: u64,
  problem: Option<String>,
  read_error: Option<String>,
  speakers_error: Option<String>,
  stop_message: String,
}

impl ReviewState {
  #[allow(clippy::too_many_arguments)]
  fn new(
    session_dir: PathBuf,
    started_at: DateTime<Local>,
    tracks: Vec<String>,
    notes: Vec<String>,
    profiles: Vec<EnrolledProfile>,
    dropped: u64,
    problem: Option<String>,
    stop_message: String,
  ) -> Self {
    let transcript_file = transcript_path(&session_dir);
    let (entries, read_error) = match read_transcript(&transcript_file) {
      Ok(entries) => (entries, None),
      Err(error) => (Vec::new(), Some(format!("{error:#}"))),
    };
    let (manual_speakers, auto_speakers, speakers_error) = load_session_maps(&session_dir);
    let count = entries.len();
    let (lines, headers) = build_review_lines(&tracks, &entries, &started_at);
    Self {
      session_dir,
      transcript_file,
      tracks,
      entry_list: entries,
      manual_speakers,
      auto_speakers,
      profiles,
      notes,
      lines,
      headers,
      rows: Vec::new(),
      row_starts: Vec::new(),
      width: 0,
      entries: count,
      scroll: 0,
      page: REVIEW_PAGE_FALLBACK,
      dropped,
      problem,
      read_error,
      speakers_error,
      stop_message,
    }
  }

  /// Reloads the manual and automatic identity maps; history lines only carry labels,
  /// so identity changes affect the speaker panel without rewrapping the transcript.
  fn refresh_speakers(&mut self) {
    let (manual_speakers, auto_speakers, speakers_error) = load_session_maps(&self.session_dir);
    self.manual_speakers = manual_speakers;
    self.auto_speakers = auto_speakers;
    self.speakers_error = speakers_error;
  }

  /// Measures the pane: re-wraps only when the width changed (a terminal resize) and then
  /// re-snaps the scroll offset, so a resize never leaves the offset past the last row.
  fn measure(&mut self, inner_width: usize, inner_height: usize) {
    let width = inner_width.max(20);
    if self.width != width {
      let (rows, row_starts) = wrap_review_rows(&self.lines, &self.headers, width);
      self.rows = rows;
      self.row_starts = row_starts;
      self.width = width;
    }
    self.page = inner_height.max(1);
    self.clamp_scroll();
  }

  /// Last offset that still fills the pane with rendered rows.
  fn last_page(&self) -> usize {
    self.rows.len().saturating_sub(self.page.max(1))
  }

  /// Snaps a requested row down to the start of a logical line and never past the last
  /// page, so paging never shows a partial line at the top or blank rows at the bottom.
  fn snap(&self, row: usize) -> usize {
    let limit = self.last_page().min(row);
    self
      .row_starts
      .iter()
      .copied()
      .take_while(|start| *start <= limit)
      .last()
      .unwrap_or(0)
  }

  fn clamp_scroll(&mut self) {
    self.scroll = self.snap(self.scroll);
  }

  /// `↑`/`↓`: one transcript line, however many rows it wrapped into.
  fn scroll_line(&mut self, delta: isize) {
    if delta > 0 {
      let next = self
        .row_starts
        .iter()
        .copied()
        .find(|start| *start > self.scroll)
        .unwrap_or(self.scroll);
      self.scroll = self.snap(next);
    } else {
      self.scroll = self
        .row_starts
        .iter()
        .copied()
        .take_while(|start| *start < self.scroll)
        .last()
        .unwrap_or(0);
    }
  }

  /// `PgUp`/`PgDn`: one pane height, snapped to a line start.
  fn scroll_page(&mut self, delta: isize) {
    let target = self.scroll as isize + delta * self.page.max(1) as isize;
    self.scroll = if target < 0 {
      0
    } else {
      self.snap(target as usize)
    };
  }

  /// `End`: the very last rendered row, even when that puts a wrapped continuation row on
  /// the first line. The newest turns are the point of the screen, so tail visibility wins
  /// over line snapping here.
  fn scroll_to_end(&mut self) {
    self.scroll = self.last_page();
  }

  /// One status line for the notes area, empty when the session had no notes.
  fn notes_line(&self) -> String {
    self.notes.join(" · ")
  }
}

/// Short track qualifier taken from the index-prefixed track id (`01-mic` -> `01`).
fn track_qualifier(track_id: &str) -> &str {
  match track_id.find('-') {
    Some(index) => &track_id[..index],
    None => track_id,
  }
}

/// Local wall-clock time for a turn, derived from the session's local start and offset.
fn format_local_time(started_at: &DateTime<Local>, offset_ms: u64) -> String {
  let when = i64::try_from(offset_ms)
    .ok()
    .and_then(chrono::Duration::try_milliseconds)
    .and_then(|delta| started_at.checked_add_signed(delta))
    .unwrap_or(*started_at);
  when.format("%H:%M:%S").to_string()
}

/// Header parts for a turn: local time `14:05:09` and immutable track-qualified label
/// `01·S2`, kept separate so each part gets its own color. Names never appear in
/// history rows; the Speakers panel is the identity legend.
fn transcript_header_parts(
  entry: &TranscriptEntry,
  started_at: &DateTime<Local>,
) -> (String, String) {
  (
    format_local_time(started_at, entry.start_ms),
    format!("{}·{}", track_qualifier(&entry.track_id), entry.speaker),
  )
}

/// Review lines grouped per track, in track order, each entry in session time order.
/// Each entry is a header line (local time + label) followed by its transcript text.
/// `headers` carries the header parts for entries at the same line index.
fn build_review_lines(
  tracks: &[String],
  entries: &[TranscriptEntry],
  started_at: &DateTime<Local>,
) -> (Vec<String>, Vec<Option<(String, String)>>) {
  let mut lines = Vec::new();
  let mut headers = Vec::new();
  for track in tracks {
    lines.push(format!("── {track} ──"));
    headers.push(None);
    let mut shown = 0usize;
    for entry in entries.iter().filter(|entry| &entry.track_id == track) {
      let (time, label) = transcript_header_parts(entry, started_at);
      lines.push(format!("{time} {label}"));
      headers.push(Some((time, label)));
      lines.push(entry.text.clone());
      headers.push(None);
      shown += 1;
    }
    if shown == 0 {
      lines.push("  (no transcript lines)".to_string());
      headers.push(None);
    }
  }
  (lines, headers)
}

#[derive(Debug, Clone, PartialEq)]
struct SpeakerPanelRow {
  track_id: String,
  label: String,
  display_name: String,
  source: IdentitySource,
  score: Option<f32>,
  candidates: Vec<SpeakerCandidate>,
}

fn speaker_label_order(label: &str) -> (u8, u64, &str) {
  if let Some(number) = label.strip_prefix('S')
    && let Ok(index) = number.parse::<u64>()
  {
    return (0, index, label);
  }
  if label == "U" {
    return (1, 0, label);
  }
  (2, 0, label)
}

fn build_speaker_panel_rows(
  tracks: &[String],
  entries: &[TranscriptEntry],
  manual: &SessionSpeakers,
  auto: &SessionAutoSpeakers,
) -> Vec<SpeakerPanelRow> {
  let mut track_ids: Vec<String> = Vec::new();
  let mut seen_tracks: BTreeSet<String> = BTreeSet::new();
  for track in tracks {
    if seen_tracks.insert(track.clone()) {
      track_ids.push(track.clone());
    }
  }
  let mut extras: BTreeSet<String> = BTreeSet::new();
  for entry in entries {
    if !seen_tracks.contains(&entry.track_id) {
      extras.insert(entry.track_id.clone());
    }
  }
  for track in manual.tracks.keys().chain(auto.tracks.keys()) {
    if !seen_tracks.contains(track) {
      extras.insert(track.clone());
    }
  }
  track_ids.extend(extras);

  let mut rows = Vec::new();
  for track_id in track_ids {
    let mut labels: BTreeSet<String> = BTreeSet::new();
    for entry in entries.iter().filter(|entry| entry.track_id == track_id) {
      labels.insert(entry.speaker.clone());
    }
    if let Some(labels_map) = manual.tracks.get(&track_id) {
      labels.extend(labels_map.keys().cloned());
    }
    if let Some(labels_map) = auto.tracks.get(&track_id) {
      labels.extend(labels_map.keys().cloned());
    }
    let mut labels: Vec<String> = labels.into_iter().collect();
    labels.sort_by(|a, b| speaker_label_order(a).cmp(&speaker_label_order(b)));
    for label in labels {
      let mut legacy_id: Option<String> = None;
      let mut legacy_name: Option<String> = None;
      for entry in entries
        .iter()
        .filter(|entry| entry.track_id == track_id && entry.speaker == label)
      {
        if entry
          .speaker_id
          .as_deref()
          .is_some_and(|value| !value.trim().is_empty())
        {
          legacy_id = entry.speaker_id.clone();
        }
        if entry
          .speaker_name
          .as_deref()
          .is_some_and(|value| !value.trim().is_empty())
        {
          legacy_name = entry.speaker_name.clone();
        }
      }
      let (display_name, source, score, candidates) = {
        let resolved = resolve_identity(
          manual.entry(&track_id, &label),
          auto.entry(&track_id, &label),
          &label,
          legacy_id.as_deref(),
          legacy_name.as_deref(),
        );
        (
          resolved.display_name.to_string(),
          resolved.source,
          resolved.score,
          resolved.candidates.to_vec(),
        )
      };
      rows.push(SpeakerPanelRow {
        track_id: track_id.clone(),
        label,
        display_name,
        source,
        score,
        candidates,
      });
    }
  }
  rows
}

fn speaker_row_text(row: &SpeakerPanelRow) -> String {
  let label = format!("{}·{}", track_qualifier(&row.track_id), row.label);
  match row.source {
    IdentitySource::Manual => format!("{label}  {}  [manual]", row.display_name),
    IdentitySource::Auto => match row.score {
      Some(score) => format!("{label}  {}  [auto {score:.2}]", row.display_name),
      None => format!("{label}  {}  [auto]", row.display_name),
    },
    IdentitySource::Legacy => format!("{label}  {}  [legacy]", row.display_name),
    IdentitySource::Local => format!("{label}  unmatched"),
  }
}

/// Greedy word wrap of one line into display rows no wider than `width`.
fn wrap_text_rows(line: &str, width: usize) -> Vec<String> {
  let width = width.max(1);
  let mut rows: Vec<String> = Vec::new();
  let mut current = String::new();
  for word in line.split_whitespace() {
    let joined = if current.is_empty() {
      word.to_string()
    } else {
      format!("{current} {word}")
    };
    if joined.chars().count() <= width {
      current = joined;
      continue;
    }
    if !current.is_empty() {
      rows.push(std::mem::take(&mut current));
    }
    // A single word wider than the pane is hard-split so it still reaches the screen.
    let mut rest = word.to_string();
    while rest.chars().count() > width {
      rows.push(rest.chars().take(width).collect());
      rest = rest.chars().skip(width).collect();
    }
    current = rest;
  }
  if current.is_empty() {
    rows.push(String::new());
  } else {
    rows.push(current);
  }
  rows
}

/// Wraps whitespace-separated words while preserving each part's style. The greedy
/// wrapping matches `wrap_text_rows`, including hard-splitting long words.
fn wrap_styled_words(parts: &[(&str, Style)], width: usize) -> Vec<Line<'static>> {
  let width = width.max(1);
  let mut rows: Vec<Line<'static>> = Vec::new();
  let mut current: Vec<Span<'static>> = Vec::new();
  let mut current_width = 0usize;
  for &(text, style) in parts {
    for word in text.split_whitespace() {
      let word_len = word.chars().count();
      if current_width > 0 && current_width + 1 + word_len <= width {
        current.push(Span::raw(" "));
        current.push(Span::styled(word.to_string(), style));
        current_width += 1 + word_len;
        continue;
      }
      if current_width > 0 {
        rows.push(Line::from(std::mem::take(&mut current)));
      }
      if word_len <= width {
        current.push(Span::styled(word.to_string(), style));
        current_width = word_len;
        continue;
      }
      let mut rest = word.to_string();
      while rest.chars().count() > width {
        let chunk: String = rest.chars().take(width).collect();
        rest = rest.chars().skip(width).collect();
        rows.push(Line::from(Span::styled(chunk, style)));
      }
      let rest_len = rest.chars().count();
      current.push(Span::styled(rest, style));
      current_width = rest_len;
    }
  }
  if current.is_empty() {
    rows.push(Line::from(String::new()));
  } else {
    rows.push(Line::from(current));
  }
  rows
}

/// Header row with time and speaker label in distinct colors.
fn wrap_header_line(time: &str, label: &str, width: usize) -> Vec<Line<'static>> {
  wrap_styled_words(
    &[
      (time, Style::default().fg(Color::Cyan)),
      (label, Style::default().fg(Color::Yellow)),
    ],
    width,
  )
}

/// Wraps review lines with transcript headers colored by part and all other lines plain.
fn wrap_review_rows(
  lines: &[String],
  headers: &[Option<(String, String)>],
  width: usize,
) -> (Vec<Line<'static>>, Vec<usize>) {
  let width = width.max(1);
  let mut rows: Vec<Line<'static>> = Vec::new();
  let mut starts = Vec::with_capacity(lines.len());
  for (line, header) in lines.iter().zip(headers) {
    starts.push(rows.len());
    match header {
      Some((time, label)) => rows.extend(wrap_header_line(time, label, width)),
      None => rows.extend(wrap_text_rows(line, width).into_iter().map(Line::from)),
    }
  }
  (rows, starts)
}

fn push_wrapped_styled(lines: &mut Vec<Line<'static>>, text: &str, width: usize, style: Style) {
  for row in wrap_text_rows(text, width) {
    lines.push(Line::from(Span::styled(row, style)));
  }
}

/// Wrapped transcript rows for the live pane, rebuilt only when the snapshot or pane
/// width changes so the draw loop clones just the visible window instead of re-wrapping
/// the whole bounded snapshot every frame.
#[derive(Debug, Default)]
struct LiveTranscriptCache {
  width: usize,
  entries: Vec<TranscriptEntry>,
  rows: Vec<Line<'static>>,
}

#[derive(Debug, Clone, PartialEq)]
struct ProfileChoice {
  id: String,
  name: Option<String>,
  score: Option<f32>,
}

impl ProfileChoice {
  fn label(&self) -> &str {
    self
      .name
      .as_deref()
      .filter(|name| !name.trim().is_empty())
      .unwrap_or(&self.id)
  }

  fn text(&self) -> String {
    match self.score {
      Some(score) => format!("{}  {:.2}", self.label(), score),
      None => self.label().to_string(),
    }
  }
}

#[derive(Debug, Clone, PartialEq)]
enum SpeakerEditMode {
  Choose,
  Manual { input: String, cursor: usize },
}

enum EditorAction {
  Profile { id: String, name: Option<String> },
  ManualName(String),
  RestoreAuto,
}

#[derive(Debug, Clone, PartialEq)]
struct SpeakerEditState {
  session_dir: PathBuf,
  track_id: String,
  label: String,
  choices: Vec<ProfileChoice>,
  selected: usize,
  mode: SpeakerEditMode,
  error: Option<String>,
  has_manual: bool,
  prefill_name: String,
}

impl SpeakerEditState {
  fn move_choice(&mut self, delta: isize) {
    let last = self.choices.len() as isize;
    let next = (self.selected as isize + delta).clamp(0, last) as usize;
    self.selected = next;
    self.error = None;
  }

  fn switch_to_manual(&mut self) {
    if matches!(self.mode, SpeakerEditMode::Manual { .. }) {
      return;
    }
    let input = self.prefill_name.clone();
    let cursor = input.chars().count();
    self.mode = SpeakerEditMode::Manual { input, cursor };
    self.error = None;
  }

  fn switch_to_choose(&mut self) {
    self.mode = SpeakerEditMode::Choose;
    self.error = None;
  }
}

fn build_profile_choices(
  profiles: &[EnrolledProfile],
  candidates: &[SpeakerCandidate],
) -> Vec<ProfileChoice> {
  let mut choices = Vec::new();
  let mut seen: BTreeSet<String> = BTreeSet::new();
  for candidate in candidates {
    if candidate.score.is_finite() && seen.insert(candidate.profile_id.clone()) {
      choices.push(ProfileChoice {
        id: candidate.profile_id.clone(),
        name: candidate.name.clone(),
        score: Some(candidate.score),
      });
    }
  }
  let mut rest: Vec<&EnrolledProfile> = profiles
    .iter()
    .filter(|profile| !seen.contains(&profile.id))
    .collect();
  rest.sort_by(|a, b| {
    a.label()
      .to_lowercase()
      .cmp(&b.label().to_lowercase())
      .then_with(|| a.id.cmp(&b.id))
  });
  for profile in rest {
    choices.push(ProfileChoice {
      id: profile.id.clone(),
      name: profile.name.clone(),
      score: None,
    });
  }
  choices
}

#[derive(Debug)]
struct SpeakerPanelState {
  selected_key: Option<(String, String)>,
  focused: bool,
  /// Whether the last rendered layout showed the side panel (width >= 64). Defaults to
  /// true so non-rendered unit states still allow panel navigation until the first
  /// render establishes the real terminal width.
  visible: bool,
  scroll: usize,
  edit: Option<SpeakerEditState>,
}

impl Default for SpeakerPanelState {
  fn default() -> Self {
    Self {
      selected_key: None,
      focused: false,
      visible: true,
      scroll: 0,
      edit: None,
    }
  }
}

impl SpeakerPanelState {
  fn sync_selection(&mut self, rows: &[SpeakerPanelRow]) -> Option<usize> {
    if rows.is_empty() {
      self.selected_key = None;
      return None;
    }
    if let Some((track_id, label)) = &self.selected_key
      && let Some(index) = rows
        .iter()
        .position(|row| &row.track_id == track_id && &row.label == label)
    {
      return Some(index);
    }
    self.selected_key = Some((rows[0].track_id.clone(), rows[0].label.clone()));
    Some(0)
  }

  fn move_selection(&mut self, rows: &[SpeakerPanelRow], delta: isize) {
    if rows.is_empty() {
      return;
    }
    let current = self.sync_selection(rows).unwrap_or(0) as isize;
    let last = rows.len().saturating_sub(1) as isize;
    let next = (current + delta).clamp(0, last) as usize;
    self.selected_key = Some((rows[next].track_id.clone(), rows[next].label.clone()));
  }

  fn ensure_visible(&mut self, selected: Option<usize>, row_count: usize, height: usize) {
    let height = height.max(1);
    let max_scroll = row_count.saturating_sub(height);
    if let Some(selected) = selected {
      if selected < self.scroll {
        self.scroll = selected;
      } else if selected >= self.scroll + height {
        self.scroll = selected + 1 - height;
      }
    }
    self.scroll = self.scroll.min(max_scroll);
  }
}

struct SpeakerPanelContext {
  session_dir: PathBuf,
  tracks: Vec<String>,
  entries: Vec<TranscriptEntry>,
  manual: SessionSpeakers,
  auto: SessionAutoSpeakers,
  profiles: Vec<EnrolledProfile>,
}

fn split_workspace(area: Rect) -> (Rect, Option<Rect>) {
  if area.width < 64 {
    return (area, None);
  }
  let base_width = (area.width / 3)
    .clamp(26, 38)
    .min(area.width.saturating_sub(24));
  // One third wider than the original 26-38 col panel, keeping the 24-col transcript floor.
  let panel_width = (base_width + base_width / 3).min(area.width.saturating_sub(24));
  if panel_width < 20 {
    return (area, None);
  }
  let [left, right] =
    Layout::horizontal([Constraint::Min(24), Constraint::Length(panel_width)]).areas(area);
  (left, Some(right))
}

fn byte_index(input: &str, char_index: usize) -> usize {
  input
    .char_indices()
    .nth(char_index)
    .map_or(input.len(), |(index, _)| index)
}

fn edit_text_input(input: &mut String, cursor: &mut usize, key: &KeyEvent) -> bool {
  let char_count = input.chars().count();
  match key.code {
    KeyCode::Char(character)
      if !key.modifiers.contains(KeyModifiers::CONTROL)
        && !key.modifiers.contains(KeyModifiers::ALT) =>
    {
      let at = byte_index(input, *cursor);
      input.insert(at, character);
      *cursor = (*cursor + 1).min(char_count + 1);
      true
    }
    KeyCode::Backspace => {
      if *cursor > 0 {
        let from = byte_index(input, *cursor - 1);
        let to = byte_index(input, *cursor);
        input.replace_range(from..to, "");
        *cursor -= 1;
      }
      true
    }
    KeyCode::Delete => {
      if *cursor < char_count {
        let from = byte_index(input, *cursor);
        let to = byte_index(input, *cursor + 1);
        input.replace_range(from..to, "");
      }
      true
    }
    KeyCode::Left => {
      *cursor = (*cursor).saturating_sub(1);
      true
    }
    KeyCode::Right => {
      *cursor = (*cursor + 1).min(char_count);
      true
    }
    KeyCode::Home => {
      *cursor = 0;
      true
    }
    KeyCode::End => {
      *cursor = char_count;
      true
    }
    _ => false,
  }
}

fn render_text_with_cursor(input: &str, cursor: usize) -> String {
  let at = byte_index(input, cursor);
  let mut text = String::with_capacity(input.len() + 1);
  text.push_str(&input[..at]);
  text.push('▏');
  text.push_str(&input[at..]);
  text
}

fn render_speaker_panel(
  frame: &mut Frame,
  area: Rect,
  panel: &mut SpeakerPanelState,
  rows: &[SpeakerPanelRow],
  error: Option<&str>,
) {
  let inner_height = area.height.saturating_sub(2) as usize;
  let error_rows = usize::from(error.is_some());
  let list_height = inner_height.saturating_sub(error_rows).max(1);
  let selected = panel.sync_selection(rows);
  panel.ensure_visible(selected, rows.len(), list_height);
  let mut lines: Vec<Line<'static>> = Vec::new();
  if let Some(error) = error {
    lines.push(Line::from(Span::styled(
      format!("! {error}"),
      Style::default().fg(Color::Red),
    )));
  }
  if rows.is_empty() {
    lines.push(Line::from(Span::styled(
      "  (no labels yet)",
      Style::default().fg(Color::DarkGray),
    )));
  }
  for (index, row) in rows.iter().enumerate().skip(panel.scroll).take(list_height) {
    let marker = if selected == Some(index) {
      if panel.focused { "▶ " } else { "▸ " }
    } else {
      "  "
    };
    let style = if selected == Some(index) && panel.focused {
      Style::default()
        .bg(Color::Blue)
        .fg(Color::White)
        .add_modifier(Modifier::BOLD)
    } else {
      match row.source {
        IdentitySource::Manual => Style::default().fg(Color::Cyan),
        IdentitySource::Auto => Style::default().fg(Color::Green),
        IdentitySource::Legacy => Style::default().fg(Color::Yellow),
        IdentitySource::Local => Style::default().fg(Color::DarkGray),
      }
    };
    lines.push(Line::from(Span::styled(
      format!("{marker}{}", speaker_row_text(row)),
      style,
    )));
  }
  let title = if panel.focused {
    "Speakers (focus)"
  } else {
    "Speakers"
  };
  frame.render_widget(
    Paragraph::new(lines).block(Block::bordered().title(title)),
    area,
  );
}

fn render_speaker_editor(frame: &mut Frame, area: Rect, edit: &SpeakerEditState) {
  let width = area
    .width
    .saturating_sub(4)
    .clamp(32, 72)
    .min(area.width.saturating_sub(2))
    .max(1);
  let height = area
    .height
    .saturating_sub(2)
    .clamp(8, 18)
    .min(area.height)
    .max(1);
  let popup = Rect {
    x: area.x + area.width.saturating_sub(width) / 2,
    y: area.y + area.height.saturating_sub(height) / 2,
    width,
    height,
  };
  frame.render_widget(Clear, popup);
  let inner_height = height.saturating_sub(2) as usize;
  let title = format!(
    "Identity — {}·{}",
    track_qualifier(&edit.track_id),
    edit.label
  );
  let mut lines: Vec<Line<'static>> = Vec::new();
  match &edit.mode {
    SpeakerEditMode::Choose => {
      let list_height = inner_height.saturating_sub(2).max(1);
      let total = edit.choices.len() + 1;
      let start = edit.selected.saturating_sub(list_height.saturating_sub(1));
      for index in start..(start + list_height).min(total) {
        let selected = index == edit.selected;
        let marker = if selected { "▶ " } else { "  " };
        let (text, base_style) = if let Some(choice) = edit.choices.get(index) {
          (
            format!("{marker}{}", choice.text()),
            if choice.score.is_some() {
              Style::default().fg(Color::Green)
            } else {
              Style::default()
            },
          )
        } else {
          (
            format!("{marker}✎ Type a name…"),
            Style::default().fg(Color::Cyan),
          )
        };
        let style = if selected {
          Style::default()
            .bg(Color::Blue)
            .fg(Color::White)
            .add_modifier(Modifier::BOLD)
        } else {
          base_style
        };
        lines.push(Line::from(Span::styled(text, style)));
      }
      if let Some(error) = &edit.error {
        lines.push(Line::from(Span::styled(
          format!("! {error}"),
          Style::default().fg(Color::Red),
        )));
      }
      lines.push(Line::from(Span::styled(
        "↑/↓ select · Enter choose · m type a name · r restore auto · Esc cancel",
        Style::default().fg(Color::DarkGray),
      )));
    }
    SpeakerEditMode::Manual { input, cursor } => {
      lines.push(Line::from(Span::styled(
        "Manual name:",
        Style::default().fg(Color::DarkGray),
      )));
      lines.push(Line::from(Span::styled(
        render_text_with_cursor(input, *cursor),
        Style::default().fg(Color::Cyan),
      )));
      if let Some(error) = &edit.error {
        lines.push(Line::from(Span::styled(
          format!("! {error}"),
          Style::default().fg(Color::Red),
        )));
      }
      lines.push(Line::from(Span::styled(
        "Enter save · Esc back",
        Style::default().fg(Color::DarkGray),
      )));
    }
  }
  frame.render_widget(
    Paragraph::new(lines).block(Block::bordered().title(title)),
    popup,
  );
}

/// Keyboard scroll state for the live recording transcript pane. It scrolls by display
/// rows so even one very long wrapped turn stays traversable, follows the newest turns
/// by default, and resumes following when scrolled back to the last page.
#[derive(Debug, Clone)]
struct LiveTranscriptScroll {
  rows: usize,
  page: usize,
  scroll: usize,
  follow_tail: bool,
}

impl Default for LiveTranscriptScroll {
  fn default() -> Self {
    Self {
      rows: 0,
      page: REVIEW_PAGE_FALLBACK,
      scroll: 0,
      follow_tail: true,
    }
  }
}

impl LiveTranscriptScroll {
  fn last_page(&self) -> usize {
    self.rows.saturating_sub(self.page.max(1))
  }

  fn update(&mut self, rows: usize, page: usize) {
    self.rows = rows;
    self.page = page.max(1);
    let last = self.last_page();
    if self.follow_tail || self.scroll > last {
      self.scroll = last;
    }
  }

  fn scroll_line(&mut self, delta: isize) {
    let last = self.last_page();
    if last == 0 {
      self.scroll = 0;
      self.follow_tail = true;
      return;
    }
    if delta > 0 {
      if self.follow_tail {
        return;
      }
      self.scroll = (self.scroll + 1).min(last);
      if self.scroll >= last {
        self.scroll = last;
        self.follow_tail = true;
      }
    } else {
      self.follow_tail = false;
      self.scroll = self.scroll.saturating_sub(1).min(last);
    }
  }

  fn scroll_page(&mut self, delta: isize) {
    let last = self.last_page();
    if last == 0 {
      self.scroll = 0;
      self.follow_tail = true;
      return;
    }
    if delta > 0 {
      if self.follow_tail {
        return;
      }
      let target = self.scroll.saturating_add(self.page.max(1));
      if target >= last {
        self.scroll = last;
        self.follow_tail = true;
      } else {
        self.scroll = target;
        self.follow_tail = false;
      }
    } else {
      self.scroll = self.scroll.saturating_sub(self.page.max(1)).min(last);
      self.follow_tail = false;
    }
  }
}

/// Why transcription is off for this session: the recorder's own note when it has one
/// (missing pinned GGUF, live splitting off), otherwise the generic hint.
fn transcript_off_reason(notes: &[String]) -> String {
  notes
    .iter()
    .find_map(|note| note.strip_prefix("transcript off: "))
    .map(str::to_string)
    .unwrap_or_else(|| {
      "needs live speaker splitting and the pinned parakeet-ultra model".to_string()
    })
}

/// Dropped-line and problem warning shared by the live pane and the review screen.
fn transcript_warning(dropped: u64, problem: Option<&str>) -> Option<String> {
  match (dropped, problem) {
    (0, None) => None,
    (0, Some(problem)) => Some(format!("transcript: {problem}")),
    (dropped, None) => Some(format!("{dropped} transcript lines dropped")),
    (dropped, Some(problem)) => Some(format!("{dropped} transcript lines dropped: {problem}")),
  }
}

/// Queued recogniser audio, as the live pane shows it: absent while the queue is empty,
/// so a healthy session keeps the line out of the way. Bytes are native-format audio, not
/// wall-clock seconds; the drop counter stays the authoritative loss indicator.
fn transcript_backlog_notice(backlog_bytes: u64) -> Option<String> {
  if backlog_bytes == 0 {
    return None;
  }
  Some(format!(
    "recogniser backlog: {} queued",
    format_bytes(backlog_bytes)
  ))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PickerFocus {
  Sources,
  LiveSplit,
}

pub struct App {
  pulse: Pulse,
  virtual_sink: Option<VirtualSink>,
  sink_warning: Option<String>,
  devices: Vec<Device>,
  selected: Vec<bool>,
  list_state: ListState,
  focus: PickerFocus,
  live_split: bool,
  live_split_unavailable: bool,
  live_transcript: LiveTranscriptScroll,
  live_transcript_cache: LiveTranscriptCache,
  speaker_panel: SpeakerPanelState,
  mode: Mode,
  message: Option<String>,
  notes_root: PathBuf,
  should_quit: bool,
}

impl App {
  pub fn new() -> Result<Self> {
    let pulse = Pulse::system();
    let notes_root = std::env::current_dir()
      .context("determine current working directory")?
      .join("notes");
    Self::with_pulse(pulse, notes_root)
  }

  pub fn with_pulse(pulse: Pulse, notes_root: PathBuf) -> Result<Self> {
    let (virtual_sink, sink_warning) = match VirtualSink::ensure(&pulse) {
      Ok(sink) => (Some(sink), None),
      Err(error) => (None, Some(format!("Virtual sink setup failed: {error:#}"))),
    };
    let devices = pulse
      .list_devices()
      .context("list audio sources with pactl")?;
    let selected = vec![false; devices.len()];
    let mut list_state = ListState::default();
    if !devices.is_empty() {
      list_state.select(Some(0));
    }
    Ok(Self {
      pulse,
      virtual_sink,
      sink_warning,
      devices,
      selected,
      list_state,
      focus: PickerFocus::Sources,
      live_split: true,
      live_split_unavailable: false,
      live_transcript: LiveTranscriptScroll::default(),
      live_transcript_cache: LiveTranscriptCache::default(),
      speaker_panel: SpeakerPanelState::default(),
      mode: Mode::Picker,
      message: None,
      notes_root,
      should_quit: false,
    })
  }

  fn move_selection(&mut self, delta: isize) {
    if self.devices.is_empty() {
      return;
    }
    let current = self.list_state.selected().unwrap_or(0) as isize;
    let max = self.devices.len().saturating_sub(1) as isize;
    let next = (current + delta).clamp(0, max) as usize;
    self.list_state.select(Some(next));
  }

  fn toggle_index(&mut self, index: usize) {
    let Some(device) = self.devices.get(index) else {
      return;
    };
    if !device.is_supported() {
      self.message = Some(format!(
        "Unsupported source format: {} ({})",
        device.description, device.raw_sample_spec
      ));
      return;
    }
    self.selected[index] = !self.selected[index];
  }

  fn toggle_current(&mut self) {
    if let Some(index) = self.list_state.selected() {
      self.toggle_index(index);
    }
  }

  fn toggle_all(&mut self) {
    let supported_selected = self
      .devices
      .iter()
      .zip(self.selected.iter())
      .filter(|(device, _)| device.is_supported())
      .all(|(_, selected)| *selected);
    for (device, selected) in self.devices.iter().zip(self.selected.iter_mut()) {
      if device.is_supported() {
        *selected = !supported_selected;
      }
    }
    self.message = Some(if supported_selected {
      "Selection cleared".to_string()
    } else {
      "All supported sources selected".to_string()
    });
  }

  fn selected_devices(&self) -> Vec<Device> {
    self
      .devices
      .iter()
      .zip(self.selected.iter())
      .filter(|(device, selected)| device.is_supported() && **selected)
      .map(|(device, _)| device.clone())
      .collect()
  }

  fn refresh_devices(&mut self) {
    match self.pulse.list_devices() {
      Ok(devices) => {
        let previous_selected: Vec<String> = self
          .devices
          .iter()
          .zip(self.selected.iter())
          .filter(|(_, selected)| **selected)
          .map(|(device, _)| device.name.clone())
          .collect();
        self.devices = devices;
        self.selected = self
          .devices
          .iter()
          .map(|device| device.is_supported() && previous_selected.contains(&device.name))
          .collect();
        if self.devices.is_empty() {
          self.list_state.select(None);
        } else {
          let index = self
            .list_state
            .selected()
            .unwrap_or(0)
            .min(self.devices.len() - 1);
          self.list_state.select(Some(index));
        }
        self.message = Some(format!("Loaded {} audio sources", self.devices.len()));
      }
      Err(error) => {
        self.message = Some(format!("Refresh failed: {error:#}"));
      }
    }
  }

  fn recorder_options(&self) -> RecorderOptions {
    RecorderOptions {
      live_split: self.live_split,
      ..RecorderOptions::default()
    }
  }

  fn start_recording(&mut self) {
    let devices = self.selected_devices();
    if devices.is_empty() {
      self.message = Some("Select at least one supported source before recording".to_string());
      return;
    }
    match Recorder::start_with_options(
      &self.notes_root,
      &devices,
      VadConfig::default(),
      Local::now(),
      self.recorder_options(),
    ) {
      Ok(recorder) => {
        self.live_split_unavailable = recorder.warning().is_some();
        self.message = recorder.warning().map(str::to_string);
        self.live_transcript = LiveTranscriptScroll::default();
        self.live_transcript_cache = LiveTranscriptCache::default();
        self.speaker_panel = SpeakerPanelState::default();
        self.mode = Mode::Recording(recorder);
      }
      Err(error) => {
        self.message = Some(format!("Failed to start recording: {error:#}"));
      }
    }
  }

  /// Stops the recorder, then opens the transcript review screen for that session.
  fn stop_recording(&mut self) {
    let previous = std::mem::replace(&mut self.mode, Mode::Picker);
    let Mode::Recording(mut recorder) = previous else {
      return;
    };
    let session_dir = recorder.session_dir().to_path_buf();
    let started_at = *recorder.started_at();
    let warning = recorder.warning().map(str::to_string);
    let tracks: Vec<String> = recorder
      .tracks()
      .iter()
      .map(|track| track.id.clone())
      .collect();
    let transcription_on = recorder.transcription_enabled();
    let notes: Vec<String> = recorder.notes().to_vec();
    let profiles = recorder.enrolled_profiles().to_vec();
    let mut message = match recorder.stop() {
      Ok(()) => format!("Recording saved to {}", session_dir.display()),
      Err(error) => format!("Stopped with errors ({}): {error:#}", session_dir.display()),
    };
    if let Some(warning) = warning {
      message.push_str(&format!(" · {warning}"));
    }
    let summary = recorder.transcript_summary();
    let (dropped, problem) = match summary {
      Some(summary) => (summary.dropped, summary.problem.clone()),
      None if transcription_on => (0, None),
      None => (
        0,
        Some("transcription was off for this session".to_string()),
      ),
    };
    self.message = Some(message.clone());
    self.speaker_panel.focused = false;
    self.speaker_panel.edit = None;
    self.mode = Mode::Review(ReviewState::new(
      session_dir,
      started_at,
      tracks,
      notes,
      profiles,
      dropped,
      problem,
      message,
    ));
  }

  /// Leaves review and returns to the picker.
  /// Test seam: current review scroll position (`None` outside review mode).
  #[cfg(test)]
  fn mode_scroll(&self) -> Option<usize> {
    match &self.mode {
      Mode::Review(state) => Some(state.scroll),
      _ => None,
    }
  }

  fn leave_review(&mut self) {
    if let Mode::Review(state) = &self.mode {
      self.message = Some(state.stop_message.clone());
    }
    self.speaker_panel.focused = false;
    self.speaker_panel.edit = None;
    self.mode = Mode::Picker;
  }

  fn speaker_context(&self) -> Option<SpeakerPanelContext> {
    match &self.mode {
      Mode::Recording(recorder) => {
        let session_dir = recorder.session_dir().to_path_buf();
        let (manual, auto, _) = load_session_maps(&session_dir);
        Some(SpeakerPanelContext {
          session_dir,
          tracks: recorder
            .tracks()
            .iter()
            .map(|track| track.id.clone())
            .collect(),
          entries: recorder
            .transcript_shared()
            .map(|shared| shared.snapshot())
            .unwrap_or_default(),
          manual,
          auto,
          profiles: recorder.enrolled_profiles().to_vec(),
        })
      }
      Mode::Review(state) => {
        let (manual, auto, _) = load_session_maps(&state.session_dir);
        Some(SpeakerPanelContext {
          session_dir: state.session_dir.clone(),
          tracks: state.tracks.clone(),
          entries: state.entry_list.clone(),
          manual,
          auto,
          profiles: state.profiles.clone(),
        })
      }
      Mode::Picker => None,
    }
  }

  fn speaker_rows(&self) -> Option<Vec<SpeakerPanelRow>> {
    let context = self.speaker_context()?;
    Some(build_speaker_panel_rows(
      &context.tracks,
      &context.entries,
      &context.manual,
      &context.auto,
    ))
  }

  fn move_speaker_selection(&mut self, delta: isize) {
    let Some(rows) = self.speaker_rows() else {
      return;
    };
    self.speaker_panel.move_selection(&rows, delta);
  }

  fn open_speaker_editor(&mut self) {
    let Some(context) = self.speaker_context() else {
      return;
    };
    let rows = build_speaker_panel_rows(
      &context.tracks,
      &context.entries,
      &context.manual,
      &context.auto,
    );
    let Some(index) = self.speaker_panel.sync_selection(&rows) else {
      self.message = Some("No speaker labels detected yet".to_string());
      return;
    };
    let row = rows[index].clone();
    let manual_entry = context.manual.entry(&row.track_id, &row.label);
    let has_manual = manual_entry.is_some();
    let prefill_name = manual_entry
      .and_then(|entry| entry.speaker_name.clone())
      .unwrap_or_default();
    let choices = build_profile_choices(&context.profiles, &row.candidates);
    self.speaker_panel.focused = true;
    self.speaker_panel.edit = Some(SpeakerEditState {
      session_dir: context.session_dir,
      track_id: row.track_id,
      label: row.label,
      choices,
      selected: 0,
      mode: SpeakerEditMode::Choose,
      error: None,
      has_manual,
      prefill_name,
    });
  }

  fn handle_editor_key(&mut self, key: KeyEvent) {
    let mut close = false;
    if let Some(edit) = self.speaker_panel.edit.as_mut() {
      let mut action: Option<EditorAction> = None;
      if matches!(&edit.mode, SpeakerEditMode::Choose) {
        match key.code {
          KeyCode::Up => edit.move_choice(-1),
          KeyCode::Down => edit.move_choice(1),
          KeyCode::PageUp => edit.move_choice(-5),
          KeyCode::PageDown => edit.move_choice(5),
          KeyCode::Char('m') => edit.switch_to_manual(),
          KeyCode::Char('r') => {
            if edit.has_manual {
              action = Some(EditorAction::RestoreAuto);
            } else {
              edit.error = Some("No manual override to restore".to_string());
            }
          }
          KeyCode::Enter => {
            if edit.selected == edit.choices.len() {
              edit.switch_to_manual();
            } else if let Some(choice) = edit.choices.get(edit.selected).cloned() {
              action = Some(EditorAction::Profile {
                id: choice.id,
                name: choice.name,
              });
            }
          }
          KeyCode::Esc => close = true,
          _ => {}
        }
      } else if let SpeakerEditMode::Manual { input, cursor } = &mut edit.mode {
        match key.code {
          KeyCode::Enter => {
            let name = input.trim().to_string();
            if name.is_empty() {
              edit.error = Some("Name cannot be empty".to_string());
            } else {
              action = Some(EditorAction::ManualName(name));
            }
          }
          KeyCode::Esc => edit.switch_to_choose(),
          _ => {
            if edit_text_input(input, cursor, &key) {
              edit.error = None;
            }
          }
        }
      }
      if let Some(action) = action {
        let path = session_speakers_path(&edit.session_dir);
        let result = match action {
          EditorAction::Profile { id, name } => set_manual_identity(
            &path,
            &edit.track_id,
            &edit.label,
            Some(&id),
            name.as_deref(),
          ),
          EditorAction::ManualName(name) => {
            set_manual_identity(&path, &edit.track_id, &edit.label, None, Some(&name))
          }
          EditorAction::RestoreAuto => clear_manual_identity(&path, &edit.track_id, &edit.label),
        };
        match result {
          Ok(_) => close = true,
          Err(error) => edit.error = Some(format!("{error:#}")),
        }
      }
    }
    if close {
      self.speaker_panel.edit = None;
      if let Mode::Review(state) = &mut self.mode {
        state.refresh_speakers();
      }
    }
  }

  fn handle_key(&mut self, key: KeyEvent) -> Result<()> {
    if key.kind == KeyEventKind::Release {
      return Ok(());
    }
    let ctrl_c = key.modifiers.contains(KeyModifiers::CONTROL)
      && matches!(key.code, KeyCode::Char('c') | KeyCode::Char('C'));
    if self.speaker_panel.edit.is_some() && !ctrl_c {
      self.handle_editor_key(key);
      return Ok(());
    }

    if matches!(self.mode, Mode::Review(_)) {
      if ctrl_c || matches!(key.code, KeyCode::Char('q')) {
        self.mode = Mode::Picker;
        self.should_quit = true;
        return Ok(());
      }
      if matches!(key.code, KeyCode::Enter | KeyCode::Esc) {
        self.leave_review();
        return Ok(());
      }
      if self.speaker_panel.visible && matches!(key.code, KeyCode::Tab | KeyCode::BackTab) {
        self.speaker_panel.focused = !self.speaker_panel.focused;
        return Ok(());
      }
      if self.speaker_panel.visible && matches!(key.code, KeyCode::Char('e')) {
        self.open_speaker_editor();
        return Ok(());
      }
      if self.speaker_panel.visible && self.speaker_panel.focused {
        match key.code {
          KeyCode::Up => self.move_speaker_selection(-1),
          KeyCode::Down => self.move_speaker_selection(1),
          KeyCode::PageUp => self.move_speaker_selection(-5),
          KeyCode::PageDown => self.move_speaker_selection(5),
          _ => {}
        }
        return Ok(());
      }
      if let Mode::Review(state) = &mut self.mode {
        match key.code {
          KeyCode::Up => state.scroll_line(-1),
          KeyCode::Down => state.scroll_line(1),
          KeyCode::PageUp => state.scroll_page(-1),
          KeyCode::PageDown => state.scroll_page(1),
          KeyCode::Home => state.scroll = 0,
          KeyCode::End => state.scroll_to_end(),
          _ => {}
        }
      }
      return Ok(());
    }

    match &self.mode {
      Mode::Review(_) => {}
      Mode::Recording(_) => {
        if ctrl_c || matches!(key.code, KeyCode::Char('q')) {
          self.stop_recording();
          self.should_quit = true;
        } else if matches!(key.code, KeyCode::Char('s') | KeyCode::Enter) {
          // Stop, then review the transcript of the session that just ended.
          self.stop_recording();
        } else if self.speaker_panel.visible && matches!(key.code, KeyCode::Tab | KeyCode::BackTab)
        {
          self.speaker_panel.focused = !self.speaker_panel.focused;
        } else if self.speaker_panel.visible && matches!(key.code, KeyCode::Char('e')) {
          self.open_speaker_editor();
        } else if self.speaker_panel.visible && self.speaker_panel.focused {
          match key.code {
            KeyCode::Up => self.move_speaker_selection(-1),
            KeyCode::Down => self.move_speaker_selection(1),
            KeyCode::PageUp => self.move_speaker_selection(-5),
            KeyCode::PageDown => self.move_speaker_selection(5),
            _ => {}
          }
        } else {
          match key.code {
            KeyCode::Up => self.live_transcript.scroll_line(-1),
            KeyCode::Down => self.live_transcript.scroll_line(1),
            KeyCode::PageUp => self.live_transcript.scroll_page(-1),
            KeyCode::PageDown => self.live_transcript.scroll_page(1),
            _ => {}
          }
        }
      }
      Mode::Picker => {
        if ctrl_c || matches!(key.code, KeyCode::Char('q') | KeyCode::Esc) {
          self.should_quit = true;
          return Ok(());
        }
        match key.code {
          KeyCode::Tab | KeyCode::BackTab => {
            self.focus = match self.focus {
              PickerFocus::Sources => PickerFocus::LiveSplit,
              PickerFocus::LiveSplit => PickerFocus::Sources,
            };
          }
          KeyCode::Up if self.focus == PickerFocus::Sources => self.move_selection(-1),
          KeyCode::Down if self.focus == PickerFocus::Sources => self.move_selection(1),
          KeyCode::Char(' ') => match self.focus {
            PickerFocus::Sources => self.toggle_current(),
            PickerFocus::LiveSplit => {
              self.live_split = !self.live_split;
              self.message = Some(if self.live_split {
                "Live speaker splitting enabled".to_string()
              } else {
                "Live speaker splitting disabled".to_string()
              });
            }
          },
          KeyCode::Char('a') if self.focus == PickerFocus::Sources => self.toggle_all(),
          KeyCode::Char('f') if self.focus == PickerFocus::Sources => self.refresh_devices(),
          KeyCode::Char('r') | KeyCode::Enter => self.start_recording(),
          _ => {}
        }
      }
    }
    Ok(())
  }

  pub fn shutdown(&mut self) {
    if matches!(self.mode, Mode::Recording(_)) {
      let previous = std::mem::replace(&mut self.mode, Mode::Picker);
      if let Mode::Recording(mut recorder) = previous {
        let _ = recorder.stop();
      }
    }
    self.virtual_sink.take();
  }

  fn render_picker(&mut self, frame: &mut Frame) {
    let [
      header_area,
      info_area,
      main_area,
      checkbox_area,
      message_area,
      footer_area,
    ] = Layout::vertical([
      Constraint::Length(1),
      Constraint::Length(1),
      Constraint::Min(3),
      Constraint::Length(1),
      Constraint::Length(1),
      Constraint::Length(1),
    ])
    .areas(frame.area());

    let title = Line::from(vec![
      Span::styled(
        "d-Notetaker",
        Style::default()
          .fg(Color::Cyan)
          .add_modifier(Modifier::BOLD),
      ),
      Span::raw(" — select audio sources to record"),
    ]);
    frame.render_widget(Paragraph::new(title), header_area);

    let sink_line = match &self.sink_warning {
      Some(warning) => Line::from(Span::styled(
        format!("Virtual sink: {warning}"),
        Style::default().fg(Color::Yellow),
      )),
      None => Line::from(Span::styled(
        format!(
          "Virtual sink: {VIRTUAL_SINK_NAME} ready — route call audio to it (monitored to default output)"
        ),
        Style::default().fg(Color::Green),
      )),
    };
    frame.render_widget(Paragraph::new(sink_line), info_area);

    if self.devices.is_empty() {
      let empty = Paragraph::new("No capture sources found. Press f to refresh or q to quit.")
        .block(Block::bordered().title("Sources"));
      frame.render_widget(empty, main_area);
    } else {
      let items: Vec<ListItem> = self
        .devices
        .iter()
        .enumerate()
        .map(|(index, device)| {
          let marker = if !device.is_supported() {
            "[!]"
          } else if self.selected[index] {
            "[x]"
          } else {
            "[ ]"
          };
          let virtual_tag = if device.is_virtual_sink {
            " (virtual output)"
          } else {
            ""
          };
          let text = format!(
            "{marker} {}  {}{}  ·  {}",
            device.kind.short_label(),
            device.description,
            virtual_tag,
            device.spec_text()
          );
          let style = if !device.is_supported() {
            Style::default().fg(Color::DarkGray)
          } else if self.selected[index] {
            Style::default().fg(Color::Green)
          } else {
            Style::default()
          };
          ListItem::new(Line::from(Span::styled(text, style)))
        })
        .collect();
      let (highlight_style, highlight_symbol) = if self.focus == PickerFocus::Sources {
        (
          Style::default()
            .bg(Color::Blue)
            .fg(Color::White)
            .add_modifier(Modifier::BOLD),
          "▶ ",
        )
      } else {
        (Style::default().fg(Color::Gray), "  ")
      };
      let list = List::new(items)
        .block(Block::bordered().title("Sources"))
        .highlight_style(highlight_style)
        .highlight_symbol(highlight_symbol);
      frame.render_stateful_widget(list, main_area, &mut self.list_state);
    }

    let checkbox_marker = if self.live_split { "[x]" } else { "[ ]" };
    // AGENTS.md: the checkbox keeps saying why splitting (and therefore transcription and
    // names) is unavailable after a start failed to load the speaker model.
    let checkbox_text = format!(
      " {checkbox_marker} Live speaker splitting (intervention files + raw chunks backup){}",
      if self.live_split_unavailable {
        "  (model unavailable)"
      } else {
        ""
      }
    );
    let checkbox_style = if self.focus == PickerFocus::LiveSplit {
      Style::default()
        .bg(Color::Blue)
        .fg(Color::White)
        .add_modifier(Modifier::BOLD)
    } else if self.live_split_unavailable {
      Style::default().fg(Color::Red)
    } else if self.live_split {
      Style::default().fg(Color::Green)
    } else {
      Style::default().fg(Color::DarkGray)
    };
    frame.render_widget(
      Paragraph::new(Span::styled(checkbox_text, checkbox_style)),
      checkbox_area,
    );

    if let Some(message) = &self.message {
      frame.render_widget(
        Paragraph::new(message.clone()).style(Style::default().fg(Color::Yellow)),
        message_area,
      );
    }
    frame.render_widget(
      Paragraph::new(
        "↑/↓ move  Space toggle  Tab live-split  a all  Enter/r record  f refresh  q quit",
      )
      .style(Style::default().fg(Color::DarkGray)),
      footer_area,
    );
  }

  fn render_recording(&mut self, frame: &mut Frame, snapshot: &RecordingSnapshot) {
    let [header_area, info_area, main_area, message_area, footer_area] = Layout::vertical([
      Constraint::Length(1),
      Constraint::Length(1),
      Constraint::Min(3),
      Constraint::Length(1),
      Constraint::Length(1),
    ])
    .areas(frame.area());

    let header = Line::from(vec![
      Span::styled(
        format!("● RECORDING  {}", format_duration(snapshot.elapsed)),
        Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
      ),
      Span::raw(format!("  → {}", snapshot.session_dir.display())),
    ]);
    frame.render_widget(Paragraph::new(header), header_area);
    let live_label = if snapshot.live_split { "on" } else { "off" };
    let transcript_label = if snapshot.transcript_available {
      "on"
    } else {
      "off"
    };
    frame.render_widget(
      Paragraph::new(format!(
        "Sources locked — stopping finalizes chunks · Live speaker splitting: {live_label} · Transcript: {transcript_label}"
      ))
      .style(Style::default().fg(Color::DarkGray)),
      info_area,
    );

    let mut lines = Vec::new();
    for track in &snapshot.tracks {
      let shared = &track.shared;
      let state = shared.state();
      let (state_label, state_color) = match state {
        TrackState::Starting => ("starting", Color::Yellow),
        TrackState::Idle => ("idle", Color::DarkGray),
        TrackState::Active => ("RECORDING", Color::Green),
        TrackState::Stopped => ("stopped", Color::Yellow),
        TrackState::Error => ("error", Color::Red),
      };
      let mut spans = vec![
        Span::styled(
          format!("[{state_label}] "),
          Style::default()
            .fg(state_color)
            .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
          track.id.clone(),
          Style::default().add_modifier(Modifier::BOLD),
        ),
        Span::raw(format!(
          "  {} {}  ·  chunks {}/{}  ·  interventions {}/{}  ·  {} saved",
          track.device.kind.short_label(),
          track.device.spec_text(),
          shared.chunks_finished(),
          shared.chunks_opened(),
          shared.interventions_finished(),
          shared.interventions_opened(),
          format_bytes(shared.bytes_saved())
        )),
      ];
      if let Some(problem) = shared.problem() {
        spans.push(Span::styled(
          format!("  ! {problem}"),
          Style::default().fg(Color::Red),
        ));
      }
      lines.push(Line::from(spans));
    }
    if lines.is_empty() {
      lines.push(Line::from("No active tracks"));
    }
    let (left_area, panel_area) = split_workspace(main_area);
    self.speaker_panel.visible = panel_area.is_some();
    if !self.speaker_panel.visible {
      self.speaker_panel.focused = false;
    }
    let tracks_height =
      (snapshot.tracks.len() as u16 + 2).clamp(4, left_area.height.saturating_sub(4).max(4));
    let [tracks_area, transcript_area] =
      Layout::vertical([Constraint::Length(tracks_height), Constraint::Min(3)]).areas(left_area);
    frame.render_widget(
      Paragraph::new(lines).block(Block::bordered().title("Tracks (locked)")),
      tracks_area,
    );

    let transcript_width = (transcript_area.width as usize).saturating_sub(2).max(1);
    // Warnings and the transcription-off reason stay pinned above the scrolled turns so
    // they remain visible while the pane follows the newest turns.
    let mut status_lines: Vec<Line<'static>> = Vec::new();
    if let Some(warning) = transcript_warning(
      snapshot.transcript_dropped,
      snapshot.transcript_problem.as_deref(),
    ) {
      push_wrapped_styled(
        &mut status_lines,
        &format!("! {warning}"),
        transcript_width,
        Style::default().fg(Color::Red),
      );
    }
    if let Some(backlog) = transcript_backlog_notice(snapshot.transcript_backlog_bytes) {
      push_wrapped_styled(
        &mut status_lines,
        &backlog,
        transcript_width,
        Style::default().fg(Color::Yellow),
      );
    }
    if !snapshot.transcript_available {
      // Prefer the recorder's own reason (missing pinned model, live splitting off) over
      // the generic hint so the operator learns what to install.
      push_wrapped_styled(
        &mut status_lines,
        &format!(
          "Transcription off: {}",
          transcript_off_reason(&snapshot.notes)
        ),
        transcript_width,
        Style::default().fg(Color::DarkGray),
      );
    }
    if panel_area.is_none()
      && let Some(error) = snapshot.speakers_error.as_deref()
    {
      push_wrapped_styled(
        &mut status_lines,
        &format!("! speaker maps: {error}"),
        transcript_width,
        Style::default().fg(Color::Red),
      );
    }
    if self.live_transcript_cache.width != transcript_width
      || self.live_transcript_cache.entries != snapshot.transcript
    {
      let mut rows: Vec<Line<'static>> = Vec::new();
      for entry in &snapshot.transcript {
        let (time, label) = transcript_header_parts(entry, &snapshot.started_at);
        rows.extend(wrap_header_line(&time, &label, transcript_width));
        push_wrapped_styled(&mut rows, &entry.text, transcript_width, Style::default());
      }
      self.live_transcript_cache = LiveTranscriptCache {
        width: transcript_width,
        entries: snapshot.transcript.clone(),
        rows,
      };
    }
    let inner_height = transcript_area.height.saturating_sub(2) as usize;
    status_lines.truncate(status_lines.len().min(inner_height));
    let status_rows = status_lines.len();
    let pane_rows = inner_height.saturating_sub(status_rows);
    let row_count = self.live_transcript_cache.rows.len();
    self.live_transcript.update(row_count, pane_rows);
    let scroll = self.live_transcript.scroll;
    let mut transcript_lines = status_lines;
    transcript_lines.extend(
      self
        .live_transcript_cache
        .rows
        .iter()
        .skip(scroll)
        .take(pane_rows)
        .cloned(),
    );
    frame.render_widget(
      Paragraph::new(transcript_lines).block(Block::bordered().title("Transcript")),
      transcript_area,
    );

    if let Some(panel_area) = panel_area {
      let track_ids: Vec<String> = snapshot
        .tracks
        .iter()
        .map(|track| track.id.clone())
        .collect();
      let panel_rows = build_speaker_panel_rows(
        &track_ids,
        &snapshot.transcript,
        &snapshot.manual_speakers,
        &snapshot.auto_speakers,
      );
      render_speaker_panel(
        frame,
        panel_area,
        &mut self.speaker_panel,
        &panel_rows,
        snapshot.speakers_error.as_deref(),
      );
    }

    if let Some(message) = &self.message {
      frame.render_widget(
        Paragraph::new(message.clone()).style(Style::default().fg(Color::Yellow)),
        message_area,
      );
    }
    let footer = if !self.speaker_panel.visible {
      "↑/↓ PgUp/PgDn scroll   ·   s / Enter stop & review   ·   q stop & quit"
    } else if self.speaker_panel.focused {
      "↑/↓ select speaker   ·   e edit identity   ·   Tab transcript   ·   s stop & review   ·   q stop & quit"
    } else {
      "↑/↓ PgUp/PgDn scroll   ·   Tab speakers   ·   e edit speaker   ·   s / Enter stop & review   ·   q stop & quit"
    };
    frame.render_widget(
      Paragraph::new(footer).style(Style::default().fg(Color::DarkGray)),
      footer_area,
    );
    if let Some(edit) = &self.speaker_panel.edit {
      render_speaker_editor(frame, frame.area(), edit);
    }
  }

  fn render(&mut self, frame: &mut Frame) {
    if matches!(self.mode, Mode::Review(_)) {
      self.render_review(frame);
      return;
    }
    let snapshot = match &self.mode {
      Mode::Picker | Mode::Review(_) => None,
      Mode::Recording(recorder) => {
        let shared = recorder.transcript_shared();
        let session_dir = recorder.session_dir().to_path_buf();
        let (manual_speakers, auto_speakers, speakers_error) = load_session_maps(&session_dir);
        Some(RecordingSnapshot {
          elapsed: recorder.elapsed(),
          started_at: *recorder.started_at(),
          session_dir,
          tracks: recorder.tracks().to_vec(),
          live_split: recorder.live_split_enabled(),
          transcript_available: recorder.transcription_enabled(),
          transcript: shared
            .as_ref()
            .map(|shared| shared.snapshot())
            .unwrap_or_default(),
          manual_speakers,
          auto_speakers,
          speakers_error,
          transcript_dropped: shared.as_ref().map(|shared| shared.dropped()).unwrap_or(0),
          transcript_problem: shared.as_ref().and_then(|shared| shared.problem()),
          transcript_backlog_bytes: recorder.transcript_backlog_bytes(),
          notes: recorder.notes().to_vec(),
        })
      }
    };
    match snapshot {
      None => self.render_picker(frame),
      Some(snapshot) => self.render_recording(frame, &snapshot),
    }
  }

  fn render_review(&mut self, frame: &mut Frame) {
    // The notes row only costs a line when the session actually produced notes.
    let notes_rows = match &self.mode {
      Mode::Review(state) if !state.notes.is_empty() => 1,
      _ => 0,
    };
    let [
      header_area,
      info_area,
      notes_area,
      main_area,
      message_area,
      footer_area,
    ] = Layout::vertical([
      Constraint::Length(1),
      Constraint::Length(1),
      Constraint::Length(notes_rows),
      Constraint::Min(3),
      Constraint::Length(1),
      Constraint::Length(1),
    ])
    .areas(frame.area());
    let message = self.message.clone();
    let (transcript_area, panel_area) = split_workspace(main_area);
    self.speaker_panel.visible = panel_area.is_some();
    if !self.speaker_panel.visible {
      self.speaker_panel.focused = false;
    }
    if let Mode::Review(state) = &mut self.mode {
      state.refresh_speakers();
      state.measure(
        (transcript_area.width as usize).saturating_sub(2),
        (transcript_area.height as usize).saturating_sub(2),
      );
      let header = Line::from(vec![
        Span::styled(
          "TRANSCRIPT REVIEW",
          Style::default()
            .fg(Color::Cyan)
            .add_modifier(Modifier::BOLD),
        ),
        Span::raw(format!("  → {}", state.session_dir.display())),
      ]);
      frame.render_widget(Paragraph::new(header), header_area);
      let mut info = vec![Span::raw(format!(
        "{} transcript lines · {} track(s) · {}",
        state.entries,
        state.tracks.len(),
        state.transcript_file.display()
      ))];
      if let Some(warning) = transcript_warning(state.dropped, state.problem.as_deref()) {
        info.push(Span::styled(
          format!("  ! {warning}"),
          Style::default().fg(Color::Red),
        ));
      }
      if let Some(error) = &state.read_error {
        info.push(Span::styled(
          format!("  ! {error}"),
          Style::default().fg(Color::Red),
        ));
      }
      if let Some(error) = &state.speakers_error {
        info.push(Span::styled(
          format!("  ! {error}"),
          Style::default().fg(Color::Red),
        ));
      }
      frame.render_widget(
        Paragraph::new(Line::from(info)).style(Style::default().fg(Color::DarkGray)),
        info_area,
      );
      if !state.notes.is_empty() {
        frame.render_widget(
          Paragraph::new(state.notes_line()).style(Style::default().fg(Color::DarkGray)),
          notes_area,
        );
      }
      let paragraph = Paragraph::new(state.rows.clone())
        .block(Block::bordered().title("Transcript (per track)"))
        .scroll((state.scroll as u16, 0));
      frame.render_widget(paragraph, transcript_area);
      if let Some(panel_area) = panel_area {
        let panel_rows = build_speaker_panel_rows(
          &state.tracks,
          &state.entry_list,
          &state.manual_speakers,
          &state.auto_speakers,
        );
        render_speaker_panel(
          frame,
          panel_area,
          &mut self.speaker_panel,
          &panel_rows,
          state.speakers_error.as_deref(),
        );
      }
    }
    if let Some(message) = message {
      frame.render_widget(
        Paragraph::new(message).style(Style::default().fg(Color::Yellow)),
        message_area,
      );
    }
    let footer = if !self.speaker_panel.visible {
      "↑/↓ PgUp/PgDn scroll · Enter/Esc back · q quit"
    } else if self.speaker_panel.focused {
      "↑/↓ select speaker · e edit identity · Tab transcript · Enter/Esc back · q quit"
    } else {
      "↑/↓ PgUp/PgDn scroll · Tab speakers · e edit speaker · Enter/Esc back · q quit"
    };
    frame.render_widget(
      Paragraph::new(footer).style(Style::default().fg(Color::DarkGray)),
      footer_area,
    );
    if let Some(edit) = &self.speaker_panel.edit {
      render_speaker_editor(frame, frame.area(), edit);
    }
  }

  fn run_session(&mut self, terminal: &mut DefaultTerminal, shutdown: &AtomicBool) -> Result<()> {
    loop {
      if shutdown.load(Ordering::Relaxed) {
        break;
      }
      terminal.draw(|frame| self.render(frame))?;
      if event::poll(POLL_INTERVAL)?
        && let Event::Key(key) = event::read()?
      {
        self.handle_key(key)?;
      }
      if self.should_quit || shutdown.load(Ordering::Relaxed) {
        break;
      }
    }
    Ok(())
  }
}

impl Drop for App {
  fn drop(&mut self) {
    self.shutdown();
  }
}

pub struct ShutdownSignals {
  flag: Arc<AtomicBool>,
  ids: Vec<SigId>,
}

impl ShutdownSignals {
  pub fn flag(&self) -> Arc<AtomicBool> {
    self.flag.clone()
  }
}

impl Drop for ShutdownSignals {
  fn drop(&mut self) {
    for id in self.ids.drain(..) {
      let _ = signal_hook::low_level::unregister(id);
    }
  }
}

pub fn install_shutdown_signals() -> Result<ShutdownSignals> {
  let flag = Arc::new(AtomicBool::new(false));
  let mut ids = Vec::new();
  let result = (|| -> Result<()> {
    for (signal, exit_code) in [(SIGINT, 130), (SIGTERM, 143), (SIGHUP, 129)] {
      ids.push(
        signal_hook::flag::register_conditional_shutdown(signal, exit_code, flag.clone())
          .with_context(|| format!("register forced shutdown handler for signal {signal}"))?,
      );
      ids.push(
        signal_hook::flag::register(signal, flag.clone())
          .with_context(|| format!("register shutdown flag handler for signal {signal}"))?,
      );
    }
    Ok(())
  })();
  if let Err(error) = result {
    for id in ids {
      let _ = signal_hook::low_level::unregister(id);
    }
    return Err(error);
  }
  Ok(ShutdownSignals { flag, ids })
}

pub fn run_tui(terminal: &mut DefaultTerminal, shutdown: &AtomicBool) -> Result<()> {
  if shutdown.load(Ordering::Relaxed) {
    return Ok(());
  }
  let mut app = App::new()?;
  terminal.hide_cursor()?;
  let result = app.run_session(terminal, shutdown);
  app.shutdown();
  let _ = terminal.show_cursor();
  result
}

fn format_duration(duration: Duration) -> String {
  let total_seconds = duration.as_secs();
  let hours = total_seconds / 3600;
  let minutes = (total_seconds % 3600) / 60;
  let seconds = total_seconds % 60;
  format!("{hours:02}:{minutes:02}:{seconds:02}")
}

fn format_bytes(bytes: u64) -> String {
  const KIB: f64 = 1024.0;
  const MIB: f64 = KIB * 1024.0;
  const GIB: f64 = MIB * 1024.0;
  let value = bytes as f64;
  if value >= GIB {
    format!("{:.2} GiB", value / GIB)
  } else if value >= MIB {
    format!("{:.1} MiB", value / MIB)
  } else if value >= KIB {
    format!("{:.1} KiB", value / KIB)
  } else {
    format!("{bytes} B")
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use anyhow::anyhow;
  use chrono::TimeZone;
  use std::path::Path;
  use std::sync::{Arc, Mutex};

  fn started_time() -> DateTime<Local> {
    Local
      .with_ymd_and_hms(2026, 12, 31, 14, 5, 9)
      .single()
      .unwrap()
  }

  fn fake_pulse() -> (Pulse, Arc<Mutex<Vec<Vec<String>>>>) {
    let calls = Arc::new(Mutex::new(Vec::<Vec<String>>::new()));
    let calls_clone = calls.clone();
    let pulse = Pulse::with_runner(move |args| {
      calls_clone.lock().unwrap().push(args.to_vec());
      let parts: Vec<&str> = args.iter().map(String::as_str).collect();
      match parts.as_slice() {
        ["list", "short", "modules"] => Ok(String::new()),
        ["get-default-sink"] => Ok("alsa_output.hdmi\n".to_string()),
        ["load-module", "module-null-sink", ..] => Ok("10\n".to_string()),
        ["load-module", "module-loopback", ..] => Ok("11\n".to_string()),
        ["unload-module", _] => Ok(String::new()),
        ["-f", "json", "list", "sources"] => Ok(r#"[
          {"name":"alsa_input.mic","description":"Camera Mono","sample_specification":"s16le 1ch 16000Hz","monitor_source":""},
          {"name":"weird.input","description":"Weird Source","sample_specification":"u8 1ch 8000Hz","monitor_source":""}
        ]"#.to_string()),
        ["-f", "json", "list", "sinks"] => Ok(r#"[
          {"name":"alsa_output.hdmi","description":"HDMI Output","sample_specification":"s16le 2ch 44100Hz","monitor_source":"alsa_output.hdmi.monitor"},
          {"name":"DNotetakerSink","description":"d-Notetaker-Virtual-Sink","sample_specification":"s16le 2ch 44100Hz","monitor_source":"DNotetakerSink.monitor"}
        ]"#.to_string()),
        other => Err(anyhow!("unexpected args: {other:?}")),
      }
    });
    (pulse, calls)
  }

  fn test_notes_root() -> PathBuf {
    std::env::temp_dir().join(format!("dnotetaker-tui-test-{}", std::process::id()))
  }

  #[test]
  fn app_auto_provisions_virtual_sink_and_lists_sources() {
    let (pulse, calls) = fake_pulse();
    let app = App::with_pulse(pulse, test_notes_root()).unwrap();
    assert!(app.sink_warning.is_none());
    assert!(app.virtual_sink.is_some());
    assert_eq!(app.devices.len(), 4);
    assert!(app.devices[0].name.contains("alsa_input.mic"));
    assert!(!app.devices[1].is_supported());
    assert!(app.devices[2].is_virtual_sink);
    assert_eq!(app.devices[2].name, "DNotetakerSink.monitor");
    assert_eq!(app.list_state.selected(), Some(0));
    {
      let calls = calls.lock().unwrap();
      assert!(calls.iter().any(|c| {
        c.first().map(String::as_str) == Some("load-module")
          && c.get(1).map(String::as_str) == Some("module-null-sink")
          && c.iter().any(|arg| arg == "sink_name=DNotetakerSink")
      }));
      assert!(calls.iter().any(|c| {
        c.first().map(String::as_str) == Some("load-module")
          && c.get(1).map(String::as_str) == Some("module-loopback")
          && c.iter().any(|arg| arg == "source=DNotetakerSink.monitor")
      }));
    }
    drop(app);
    let calls = calls.lock().unwrap();
    assert!(calls.iter().any(|c| {
      c.first().map(String::as_str) == Some("unload-module")
        && c.get(1).map(String::as_str) == Some("11")
    }));
    assert!(calls.iter().any(|c| {
      c.first().map(String::as_str) == Some("unload-module")
        && c.get(1).map(String::as_str) == Some("10")
    }));
  }

  #[test]
  fn picker_navigation_toggles_supported_sources_and_quits() {
    let (pulse, _calls) = fake_pulse();
    let mut app = App::with_pulse(pulse, test_notes_root()).unwrap();
    let press = |code| KeyEvent::new(code, KeyModifiers::NONE);

    app.handle_key(press(KeyCode::Down)).unwrap();
    assert_eq!(app.list_state.selected(), Some(1));
    app.handle_key(press(KeyCode::Char(' '))).unwrap();
    assert!(!app.selected[1]);
    assert!(app.message.as_deref().unwrap_or("").contains("Unsupported"));

    app.handle_key(press(KeyCode::Down)).unwrap();
    app.handle_key(press(KeyCode::Char(' '))).unwrap();
    assert!(app.selected[2]);

    app.handle_key(press(KeyCode::Char('a'))).unwrap();
    assert_eq!(app.selected, vec![true, false, true, true]);
    app.handle_key(press(KeyCode::Char('a'))).unwrap();
    assert_eq!(app.selected, vec![false, false, false, false]);

    app.handle_key(press(KeyCode::Char('r'))).unwrap();
    assert!(
      app
        .message
        .as_deref()
        .unwrap_or("")
        .contains("Select at least one")
    );
    assert!(matches!(app.mode, Mode::Picker));

    app.handle_key(press(KeyCode::Char('q'))).unwrap();
    assert!(app.should_quit);
  }

  #[test]
  fn refresh_keeps_selected_supported_sources_and_formats_values() {
    let (pulse, _calls) = fake_pulse();
    let mut app = App::with_pulse(pulse, test_notes_root()).unwrap();
    app.selected[0] = true;
    app.selected[2] = true;
    app.selected[3] = true;
    app.refresh_devices();
    assert_eq!(app.selected, vec![true, false, true, true]);
    assert_eq!(format_duration(Duration::from_secs(3661)), "01:01:01");
    assert_eq!(format_bytes(1024), "1.0 KiB");
    let _ = std::fs::remove_dir_all(test_notes_root());
  }
  fn entry(
    track_id: &str,
    start_ms: u64,
    speaker: &str,
    name: Option<&str>,
    text: &str,
  ) -> TranscriptEntry {
    TranscriptEntry {
      track_id: track_id.to_string(),
      file: format!("{track_id}/interventions/000001_{speaker}_{start_ms:09}ms.wav"),
      speaker: speaker.to_string(),
      speaker_id: name.map(|_| "spk_0001".to_string()),
      speaker_name: name.map(str::to_string),
      speaker_score: name.map(|_| 0.91),
      start_ms,
      duration_ms: 1_000,
      lang: Some("en".to_string()),
      lang_prob: Some(0.9),
      in_scope_prob: Some(0.95),
      turn_seq: Some(1),
      segment_seq: Some(1),
      gap_before_ms: Some(0),
      split_reason: Some(crate::diarization::SplitReason::SpeakerChange),
      text: text.to_string(),
    }
  }

  fn transcript_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
      "dnotetaker-tui-{}-{}-{tag}",
      std::process::id(),
      std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|since| since.as_nanos())
        .unwrap_or(0)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
  }

  fn write_transcript(dir: &Path, entries: &[TranscriptEntry]) {
    let path = dir.join("transcript.jsonl");
    let mut writer = crate::transcript::TranscriptWriter::new(&path);
    for entry in entries {
      writer.append(entry).unwrap();
    }
    writer.sync_to_disk().unwrap();
  }

  fn review_state(dir: &Path, tracks: &[&str], entries: &[TranscriptEntry]) -> ReviewState {
    write_transcript(dir, entries);
    ReviewState::new(
      dir.to_path_buf(),
      started_time(),
      tracks.iter().map(|track| track.to_string()).collect(),
      vec![
        "speaker names off: no speakers.json in speakers".to_string(),
        "transcript off: no parakeet-ultra-Q8_0.gguf model found".to_string(),
      ],
      Vec::new(),
      0,
      None,
      "Recording saved".to_string(),
    )
  }

  /// A review state measured as if the pane were `width` cells wide and `height` tall.
  fn measured_state(
    dir: &Path,
    tracks: &[&str],
    entries: &[TranscriptEntry],
    width: usize,
    height: usize,
  ) -> ReviewState {
    let mut state = review_state(dir, tracks, entries);
    state.measure(width, height);
    state
  }

  #[test]
  fn history_uses_immutable_speaker_labels() {
    let dir = transcript_dir("history-labels");
    let entries = vec![
      entry("01-mic", 0, "S2", Some("Legacy Ada"), "first"),
      entry("02-out", 0, "S1", None, "second"),
    ];
    write_transcript(&dir, &entries);
    let manual_path = crate::speaker_map::session_speakers_path(&dir);
    set_manual_identity(&manual_path, "01-mic", "S2", None, Some("Efren")).unwrap();

    let mut state = ReviewState::new(
      dir.clone(),
      started_time(),
      vec!["01-mic".to_string(), "02-out".to_string()],
      Vec::new(),
      Vec::new(),
      0,
      None,
      "Recording saved".to_string(),
    );
    assert_eq!(state.lines[1], "14:05:09 01·S2");
    assert_eq!(state.lines[4], "14:05:09 02·S1");
    let (time, label) = transcript_header_parts(&entries[0], &started_time());
    assert_eq!(time, "14:05:09");
    assert_eq!(label, "01·S2");

    set_manual_identity(&manual_path, "01-mic", "S2", None, Some("Efren (fixed)")).unwrap();
    state.refresh_speakers();
    assert_eq!(
      state.lines[1], "14:05:09 01·S2",
      "changing identity must never change history rows"
    );
    let rows = build_speaker_panel_rows(
      &state.tracks,
      &state.entry_list,
      &state.manual_speakers,
      &state.auto_speakers,
    );
    let row = rows
      .iter()
      .find(|row| row.track_id == "01-mic" && row.label == "S2")
      .unwrap();
    assert_eq!(row.display_name, "Efren (fixed)");
    assert_eq!(row.source, IdentitySource::Manual);
    let _ = std::fs::remove_dir_all(dir);
  }

  #[test]
  fn review_panel_resolves_manual_auto_and_legacy() {
    let dir = transcript_dir("review-panel");
    let entries = vec![
      entry("01-mic", 0, "S1", None, "first"),
      entry("01-mic", 1_000, "S2", None, "second"),
      entry("02-out", 0, "S2", Some("Legacy Ada"), "legacy"),
    ];
    write_transcript(&dir, &entries);
    let manual_path = crate::speaker_map::session_speakers_path(&dir);
    let auto_path = crate::speaker_map::session_auto_speakers_path(&dir);
    set_manual_identity(
      &manual_path,
      "01-mic",
      "S1",
      Some("spk_0001"),
      Some("Efren"),
    )
    .expect("manual override");
    let candidates = vec![
      crate::speakers::SpeakerCandidate {
        profile_id: "spk_0002".to_string(),
        name: Some("Octavio".to_string()),
        score: 0.88,
      },
      crate::speakers::SpeakerCandidate {
        profile_id: "spk_0001".to_string(),
        name: Some("Efren".to_string()),
        score: 0.75,
      },
    ];
    crate::speaker_map::update_auto_evidence(
      &auto_path,
      "01-mic",
      "S2",
      crate::speaker_map::AutoEvidence {
        speaker_id: Some("spk_0002"),
        speaker_name: Some("Octavio"),
        speaker_score: Some(0.88),
        candidates: &candidates,
      },
    )
    .expect("auto evidence");
    let auto_saved = SessionAutoSpeakers::load(&auto_path).unwrap();
    let manual_saved = SessionSpeakers::load(&manual_path).unwrap();
    let profiles = vec![
      EnrolledProfile {
        id: "spk_0001".to_string(),
        name: Some("Efren".to_string()),
      },
      EnrolledProfile {
        id: "spk_0002".to_string(),
        name: Some("Octavio".to_string()),
      },
    ];
    let tracks = vec!["01-mic".to_string(), "02-out".to_string()];

    let mut state = ReviewState::new(
      dir.clone(),
      started_time(),
      tracks.clone(),
      Vec::new(),
      profiles.clone(),
      0,
      None,
      "Recording saved".to_string(),
    );
    assert!(state.read_error.is_none(), "{:?}", state.read_error);
    assert!(state.speakers_error.is_none(), "{:?}", state.speakers_error);
    assert_eq!(state.lines[1], "14:05:09 01·S1");
    assert_eq!(state.lines[3], "14:05:10 01·S2");
    let rows = build_speaker_panel_rows(
      &state.tracks,
      &state.entry_list,
      &state.manual_speakers,
      &state.auto_speakers,
    );
    let manual = rows
      .iter()
      .find(|row| row.track_id == "01-mic" && row.label == "S1")
      .unwrap();
    assert_eq!(manual.display_name, "Efren");
    assert_eq!(manual.source, IdentitySource::Manual);
    assert!(manual.candidates.is_empty());
    let auto = rows
      .iter()
      .find(|row| row.track_id == "01-mic" && row.label == "S2")
      .unwrap();
    assert_eq!(auto.display_name, "Octavio");
    assert_eq!(auto.source, IdentitySource::Auto);
    assert_eq!(auto.score, Some(0.88));
    assert_eq!(auto.candidates, candidates);
    let legacy = rows
      .iter()
      .find(|row| row.track_id == "02-out" && row.label == "S2")
      .unwrap();
    assert_eq!(legacy.display_name, "Legacy Ada");
    assert_eq!(legacy.source, IdentitySource::Legacy);
    assert_eq!(speaker_row_text(manual), "01·S1  Efren  [manual]");
    assert_eq!(speaker_row_text(auto), "01·S2  Octavio  [auto 0.88]");
    assert_eq!(speaker_row_text(legacy), "02·S2  Legacy Ada  [legacy]");

    set_manual_identity(
      &manual_path,
      "01-mic",
      "S1",
      Some("spk_0001"),
      Some("Efren (fixed)"),
    )
    .expect("edit manual while review open");
    state.refresh_speakers();
    assert_eq!(state.lines[1], "14:05:09 01·S1");
    let rows = build_speaker_panel_rows(
      &state.tracks,
      &state.entry_list,
      &state.manual_speakers,
      &state.auto_speakers,
    );
    assert_eq!(
      rows
        .iter()
        .find(|row| row.track_id == "01-mic" && row.label == "S1")
        .unwrap()
        .display_name,
      "Efren (fixed)"
    );

    // Corrupt automatic evidence while review is open: manual still resolves and the
    // error is reported and cleared once the file is repaired.
    std::fs::write(&auto_path, "not json").unwrap();
    state.refresh_speakers();
    assert!(
      state
        .speakers_error
        .as_deref()
        .unwrap_or("")
        .contains("speakers.auto.json"),
      "{:?}",
      state.speakers_error
    );
    let rows = build_speaker_panel_rows(
      &state.tracks,
      &state.entry_list,
      &state.manual_speakers,
      &state.auto_speakers,
    );
    assert_eq!(
      rows
        .iter()
        .find(|row| row.track_id == "01-mic" && row.label == "S1")
        .unwrap()
        .display_name,
      "Efren (fixed)"
    );
    auto_saved.save_atomic(&auto_path).unwrap();
    state.refresh_speakers();
    assert!(state.speakers_error.is_none(), "{:?}", state.speakers_error);

    // Corrupt manual map at open: error is reported, automatic/legacy still resolve.
    std::fs::write(&manual_path, "not json").unwrap();
    let mut broken = ReviewState::new(
      dir.clone(),
      started_time(),
      tracks.clone(),
      Vec::new(),
      profiles.clone(),
      0,
      None,
      "Recording saved".to_string(),
    );
    assert!(broken.read_error.is_none(), "{:?}", broken.read_error);
    assert!(
      broken
        .speakers_error
        .as_deref()
        .unwrap_or("")
        .contains("speakers.json"),
      "{:?}",
      broken.speakers_error
    );
    let rows = build_speaker_panel_rows(
      &broken.tracks,
      &broken.entry_list,
      &broken.manual_speakers,
      &broken.auto_speakers,
    );
    assert_eq!(
      rows
        .iter()
        .find(|row| row.track_id == "01-mic" && row.label == "S1")
        .unwrap()
        .source,
      IdentitySource::Local
    );
    assert_eq!(
      rows
        .iter()
        .find(|row| row.track_id == "01-mic" && row.label == "S2")
        .unwrap()
        .display_name,
      "Octavio"
    );
    manual_saved.save_atomic(&manual_path).unwrap();
    broken.refresh_speakers();
    assert!(
      broken.speakers_error.is_none(),
      "{:?}",
      broken.speakers_error
    );
    let _ = std::fs::remove_dir_all(dir);
  }

  #[test]
  fn panel_lists_labels_with_manual_auto_and_candidates() {
    let dir = transcript_dir("panel-rows");
    let entries = vec![
      entry("01-mic", 0, "S10", Some("Legacy"), "ten"),
      entry("01-mic", 0, "S2", None, "two"),
      entry("01-mic", 0, "S1", None, "one"),
      entry("01-mic", 0, "U", None, "unassigned"),
    ];
    let manual_path = crate::speaker_map::session_speakers_path(&dir);
    let auto_path = crate::speaker_map::session_auto_speakers_path(&dir);
    set_manual_identity(&manual_path, "01-mic", "S2", None, Some("Efren")).unwrap();
    let candidates = vec![crate::speakers::SpeakerCandidate {
      profile_id: "spk_0003".to_string(),
      name: Some("Grace".to_string()),
      score: 0.58,
    }];
    crate::speaker_map::update_auto_evidence(
      &auto_path,
      "01-mic",
      "S1",
      crate::speaker_map::AutoEvidence {
        speaker_id: None,
        speaker_name: None,
        speaker_score: None,
        candidates: &candidates,
      },
    )
    .unwrap();
    set_manual_identity(&manual_path, "02-out", "S1", None, Some("Octavio")).unwrap();
    let (manual, auto, error) = load_session_maps(&dir);
    assert!(error.is_none(), "{error:?}");
    let rows = build_speaker_panel_rows(&["01-mic".to_string()], &entries, &manual, &auto);
    let keys: Vec<(&str, &str)> = rows
      .iter()
      .map(|row| (row.track_id.as_str(), row.label.as_str()))
      .collect();
    assert_eq!(
      keys,
      vec![
        ("01-mic", "S1"),
        ("01-mic", "S2"),
        ("01-mic", "S10"),
        ("01-mic", "U"),
        ("02-out", "S1"),
      ],
      "labels sort S1, S2, S10, U and extra tracks append"
    );
    assert_eq!(rows[0].source, IdentitySource::Local);
    assert_eq!(rows[0].candidates, candidates);
    assert_eq!(rows[0].display_name, "S1");
    assert_eq!(speaker_row_text(&rows[0]), "01·S1  unmatched");
    assert_eq!(rows[1].source, IdentitySource::Manual);
    assert_eq!(speaker_row_text(&rows[1]), "01·S2  Efren  [manual]");
    assert_eq!(rows[2].source, IdentitySource::Legacy);
    assert_eq!(rows[2].display_name, "Legacy");
    assert_eq!(rows[3].source, IdentitySource::Local);
    assert_eq!(rows[4].display_name, "Octavio");
    assert_eq!(rows[4].source, IdentitySource::Manual);
    let _ = std::fs::remove_dir_all(dir);
  }

  #[test]
  fn speaker_editor_manual_and_profile_actions() {
    let (pulse, _calls) = fake_pulse();
    let mut app = App::with_pulse(pulse, test_notes_root()).unwrap();
    let dir = transcript_dir("speaker-editor");
    let entries = vec![
      entry("01-mic", 0, "S1", None, "first"),
      entry("01-mic", 1_000, "S2", None, "second"),
    ];
    write_transcript(&dir, &entries);
    let auto_path = crate::speaker_map::session_auto_speakers_path(&dir);
    let candidates = vec![crate::speakers::SpeakerCandidate {
      profile_id: "spk_0001".to_string(),
      name: Some("Ada Q".to_string()),
      score: 0.81,
    }];
    crate::speaker_map::update_auto_evidence(
      &auto_path,
      "01-mic",
      "S1",
      crate::speaker_map::AutoEvidence {
        speaker_id: Some("spk_0001"),
        speaker_name: Some("Ada Q"),
        speaker_score: Some(0.81),
        candidates: &candidates,
      },
    )
    .unwrap();
    let profiles = vec![
      EnrolledProfile {
        id: "spk_0001".to_string(),
        name: Some("Ada Q".to_string()),
      },
      EnrolledProfile {
        id: "spk_0002".to_string(),
        name: Some("Octavio".to_string()),
      },
    ];
    let state = ReviewState::new(
      dir.clone(),
      started_time(),
      vec!["01-mic".to_string()],
      Vec::new(),
      profiles,
      0,
      None,
      "Recording saved".to_string(),
    );
    app.mode = Mode::Review(state);
    let press = |code| KeyEvent::new(code, KeyModifiers::NONE);

    // Tab focuses the speaker panel; e opens the editor for the selected label.
    app.handle_key(press(KeyCode::Tab)).unwrap();
    assert!(app.speaker_panel.focused);
    app.handle_key(press(KeyCode::Char('e'))).unwrap();
    let edit = app.speaker_panel.edit.as_ref().expect("editor open");
    assert_eq!(edit.label, "S1");
    assert_eq!(edit.choices[0].id, "spk_0001");
    assert_eq!(edit.choices[0].score, Some(0.81));
    assert_eq!(edit.choices[1].id, "spk_0002");
    assert_eq!(edit.choices[1].score, None);

    // Pick the second enrolled profile.
    app.handle_key(press(KeyCode::Down)).unwrap();
    app.handle_key(press(KeyCode::Enter)).unwrap();
    assert!(app.speaker_panel.edit.is_none());
    let manual_path = crate::speaker_map::session_speakers_path(&dir);
    let manual = SessionSpeakers::load(&manual_path).unwrap();
    let entry = manual.entry("01-mic", "S1").expect("manual entry");
    assert_eq!(entry.speaker_id.as_deref(), Some("spk_0002"));
    assert_eq!(entry.speaker_name.as_deref(), Some("Octavio"));
    let rows = app.speaker_rows().unwrap();
    assert_eq!(rows[0].display_name, "Octavio");
    assert_eq!(rows[0].source, IdentitySource::Manual);
    assert!(
      SessionAutoSpeakers::load(&auto_path)
        .unwrap()
        .entry("01-mic", "S1")
        .is_some(),
      "picking a profile must not touch the automatic evidence file"
    );

    // Restore automatic suggestion: deletes the manual entry, auto evidence remains.
    app.handle_key(press(KeyCode::Char('e'))).unwrap();
    app.handle_key(press(KeyCode::Char('r'))).unwrap();
    assert!(app.speaker_panel.edit.is_none());
    let manual = SessionSpeakers::load(&manual_path).unwrap();
    assert!(manual.entry("01-mic", "S1").is_none());
    let rows = app.speaker_rows().unwrap();
    assert_eq!(rows[0].display_name, "Ada Q");
    assert_eq!(rows[0].source, IdentitySource::Auto);

    // Manual name entry for an unenrolled/confused speaker via the explicit final row.
    app.handle_key(press(KeyCode::Char('e'))).unwrap();
    app.handle_key(press(KeyCode::Down)).unwrap();
    app.handle_key(press(KeyCode::Down)).unwrap();
    app.handle_key(press(KeyCode::Enter)).unwrap();
    assert!(matches!(
      app.speaker_panel.edit.as_ref().unwrap().mode,
      SpeakerEditMode::Manual { .. }
    ));
    for character in "Efren".chars() {
      app
        .handle_key(KeyEvent::new(KeyCode::Char(character), KeyModifiers::NONE))
        .unwrap();
    }
    app.handle_key(press(KeyCode::Enter)).unwrap();
    assert!(app.speaker_panel.edit.is_none());
    let manual = SessionSpeakers::load(&manual_path).unwrap();
    let entry = manual.entry("01-mic", "S1").expect("manual name");
    assert!(entry.speaker_id.is_none());
    assert_eq!(entry.speaker_name.as_deref(), Some("Efren"));
    let rows = app.speaker_rows().unwrap();
    assert_eq!(rows[0].display_name, "Efren");
    assert_eq!(rows[0].source, IdentitySource::Manual);

    // The `m` shortcut still enters manual mode; Escape backs out to the list, then
    // cancels without changing the map.
    app.handle_key(press(KeyCode::Char('e'))).unwrap();
    app.handle_key(press(KeyCode::Char('m'))).unwrap();
    assert!(matches!(
      app.speaker_panel.edit.as_ref().unwrap().mode,
      SpeakerEditMode::Manual { .. }
    ));
    app.handle_key(press(KeyCode::Esc)).unwrap();
    assert!(matches!(
      app.speaker_panel.edit.as_ref().unwrap().mode,
      SpeakerEditMode::Choose
    ));
    app.handle_key(press(KeyCode::Esc)).unwrap();
    assert!(app.speaker_panel.edit.is_none());
    assert_eq!(
      SessionSpeakers::load(&manual_path)
        .unwrap()
        .entry("01-mic", "S1")
        .unwrap()
        .speaker_name
        .as_deref(),
      Some("Efren")
    );

    // Panel navigation selects the next label (S2) before opening the editor.
    app.handle_key(press(KeyCode::Down)).unwrap();
    app.handle_key(press(KeyCode::Char('e'))).unwrap();
    assert_eq!(app.speaker_panel.edit.as_ref().unwrap().label, "S2");
    app.handle_key(press(KeyCode::Esc)).unwrap();
    let _ = std::fs::remove_dir_all(dir);
  }

  #[test]
  fn text_input_editing_handles_cursor_and_backspace() {
    let mut input = String::from("Efren");
    let mut cursor = 2usize;
    let key = |code| KeyEvent::new(code, KeyModifiers::NONE);
    assert!(edit_text_input(
      &mut input,
      &mut cursor,
      &key(KeyCode::Left)
    ));
    assert_eq!(cursor, 1);
    assert!(edit_text_input(
      &mut input,
      &mut cursor,
      &key(KeyCode::Char('x'))
    ));
    assert_eq!(input, "Exfren");
    assert_eq!(cursor, 2);
    assert!(edit_text_input(
      &mut input,
      &mut cursor,
      &key(KeyCode::Backspace)
    ));
    assert_eq!(input, "Efren");
    assert_eq!(cursor, 1);
    assert!(edit_text_input(
      &mut input,
      &mut cursor,
      &key(KeyCode::Delete)
    ));
    assert_eq!(input, "Eren");
    assert!(edit_text_input(&mut input, &mut cursor, &key(KeyCode::End)));
    assert_eq!(cursor, 4);
    assert_eq!(render_text_with_cursor(&input, cursor), "Eren▏");
  }

  #[test]
  fn split_workspace_hides_panel_on_narrow_terminals() {
    let wide = Rect {
      x: 0,
      y: 0,
      width: 100,
      height: 30,
    };
    let (left, right) = split_workspace(wide);
    assert!(right.is_some());
    assert!(left.width >= 24);
    assert_eq!(right.unwrap().width, 44, "33 cols + one third");
    let narrow = Rect {
      x: 0,
      y: 0,
      width: 50,
      height: 30,
    };
    assert!(split_workspace(narrow).1.is_none());
  }

  #[test]
  fn hidden_panel_does_not_capture_panel_keys() {
    let (pulse, _calls) = fake_pulse();
    let mut app = App::with_pulse(pulse, test_notes_root()).unwrap();
    let dir = transcript_dir("hidden-panel-keys");
    let entries = vec![entry("01-mic", 0, "S1", None, "first")];
    write_transcript(&dir, &entries);
    let state = ReviewState::new(
      dir.clone(),
      started_time(),
      vec!["01-mic".to_string()],
      Vec::new(),
      Vec::new(),
      0,
      None,
      "Recording saved".to_string(),
    );
    app.mode = Mode::Review(state);
    app.speaker_panel.visible = false;
    let press = |code| KeyEvent::new(code, KeyModifiers::NONE);

    app.handle_key(press(KeyCode::Tab)).unwrap();
    assert!(!app.speaker_panel.focused);
    app.handle_key(press(KeyCode::Char('e'))).unwrap();
    assert!(
      app.speaker_panel.edit.is_none(),
      "hidden panel must not open its editor"
    );
    let _ = std::fs::remove_dir_all(dir);
  }

  #[test]
  fn review_status_line_surfaces_start_time_notes() {
    let dir = transcript_dir("review-notes");
    let state = review_state(&dir, &["01-mic"], &[entry("01-mic", 0, "S1", None, "one")]);
    let line = state.notes_line();
    assert!(
      line.contains("speaker names off") && line.contains("transcript off"),
      "start-time notes must reach the review screen: {line}"
    );
    let _ = std::fs::remove_dir_all(dir);
  }

  #[test]
  fn local_time_uses_session_start_and_crosses_midnight() {
    assert_eq!(format_local_time(&started_time(), 0), "14:05:09");
    assert_eq!(format_local_time(&started_time(), 1_200), "14:05:10");
    let late = Local
      .with_ymd_and_hms(2026, 12, 31, 23, 59, 59)
      .single()
      .unwrap();
    assert_eq!(format_local_time(&late, 2_000), "00:00:01");
  }

  #[test]
  fn header_colors_time_and_label_differently() {
    let rows = wrap_header_line("14:05:09", "01·S2", 80);
    assert_eq!(rows.len(), 1);
    let spans = &rows[0].spans;
    let text: String = spans.iter().map(|span| span.content.as_ref()).collect();
    assert_eq!(text, "14:05:09 01·S2");
    assert_eq!(spans[0].style.fg, Some(Color::Cyan));
    assert_eq!(spans[1].content.as_ref(), " ");
    assert!(
      spans[1..]
        .iter()
        .filter(|span| span.content.as_ref() != " ")
        .all(|span| span.style.fg == Some(Color::Yellow)),
      "speaker label must use its own color: {spans:?}"
    );
  }

  #[test]
  fn live_transcript_scrolls_with_keys_and_resumes_following_at_tail() {
    let mut state = LiveTranscriptScroll::default();
    state.update(41, 12);
    assert!(state.follow_tail);
    assert_eq!(state.scroll, 29);

    state.scroll_line(-1);
    assert!(!state.follow_tail);
    assert_eq!(state.scroll, 28);
    state.scroll_page(-1);
    assert_eq!(state.scroll, 16);
    state.scroll_line(1);
    assert_eq!(state.scroll, 17);
    state.scroll_page(1);
    assert!(state.follow_tail);
    assert_eq!(state.scroll, 29);

    state.scroll_line(-1);
    assert_eq!(state.scroll, 28);
    state.update(51, 12);
    assert!(!state.follow_tail);
    assert_eq!(state.scroll, 28, "new turns must not move a scrolled view");
    state.scroll_page(1);
    assert!(state.follow_tail);
    assert_eq!(state.scroll, 39);

    // Growing the pane while scrolled up clamps the offset without resuming follow.
    let mut scrolled = LiveTranscriptScroll::default();
    scrolled.update(51, 12);
    scrolled.scroll_line(-1);
    assert!(!scrolled.follow_tail);
    assert_eq!(scrolled.scroll, 38);
    scrolled.update(41, 30);
    assert!(!scrolled.follow_tail);
    assert_eq!(
      scrolled.scroll, 11,
      "clamped to the new last page, still paused"
    );

    // A single wrapped line taller than the page is still traversed row by row.
    state.update(30, 10);
    assert!(state.follow_tail);
    state.scroll_page(-1);
    assert!(!state.follow_tail);
    state.scroll_page(-1);
    assert_eq!(state.scroll, 0);
    state.scroll_line(1);
    assert_eq!(state.scroll, 1);
    state.scroll_page(1);
    assert_eq!(state.scroll, 11);

    let mut short = LiveTranscriptScroll::default();
    short.update(3, 12);
    assert!(short.follow_tail);
    short.scroll_line(-1);
    assert!(short.follow_tail);
    assert_eq!(short.scroll, 0);
  }

  #[test]
  fn wrap_display_rows_splits_long_lines_and_tracks_line_starts() {
    let lines = vec![
      "── 01-mic ──".to_string(),
      "14:05:09  01·S1  one two three four five six seven eight nine ten".to_string(),
    ];
    let (rows, starts) = wrap_review_rows(&lines, &[None, None], 20);
    let texts: Vec<String> = rows
      .iter()
      .map(|row| row.spans.iter().map(|span| span.content.as_ref()).collect())
      .collect();
    assert!(
      texts.len() > lines.len(),
      "the long line must wrap: {texts:?}"
    );
    assert!(
      texts.iter().all(|row| row.chars().count() <= 20),
      "no row may exceed the pane width: {texts:?}"
    );
    assert_eq!(starts, vec![0, 1], "one start per logical line");
    let rejoined = texts.join(" ");
    assert!(
      rejoined.contains("one") && rejoined.contains("ten"),
      "wrapping must not drop text: {texts:?}"
    );
    let (empty_rows, empty_starts) = wrap_review_rows(&[String::new()], &[None], 10);
    assert_eq!(empty_rows.len(), 1);
    assert_eq!(empty_starts, vec![0]);
    assert!(
      empty_rows[0]
        .spans
        .iter()
        .all(|span| span.content.is_empty()),
      "an empty line stays one empty display row"
    );
  }

  #[test]
  fn review_groups_lines_per_track_with_track_qualified_labels() {
    let dir = transcript_dir("review-lines");
    let state = review_state(
      &dir,
      &["01-mic", "02-out"],
      &[
        entry("01-mic", 0, "S1", None, "first"),
        entry("01-mic", 1_200, "S2", Some("Ada Q"), "second"),
        entry("02-out", 600, "U", None, "third"),
      ],
    );
    assert_eq!(state.entries, 3);
    assert_eq!(
      state.lines,
      vec![
        "── 01-mic ──".to_string(),
        "14:05:09 01·S1".to_string(),
        "first".to_string(),
        "14:05:10 01·S2".to_string(),
        "second".to_string(),
        "── 02-out ──".to_string(),
        "14:05:09 02·U".to_string(),
        "third".to_string(),
      ]
    );
    let _ = std::fs::remove_dir_all(dir);
  }

  #[test]
  fn review_shows_placeholders_and_tolerates_missing_or_corrupt_files() {
    let dir = transcript_dir("review-empty");
    let state = ReviewState::new(
      dir.clone(),
      started_time(),
      vec!["01-mic".to_string(), "02-out".to_string()],
      Vec::new(),
      Vec::new(),
      0,
      None,
      "Recording saved".to_string(),
    );
    assert_eq!(state.entries, 0);
    assert!(state.read_error.is_none(), "a missing file is not an error");
    assert_eq!(
      state.lines,
      vec![
        "── 01-mic ──".to_string(),
        "  (no transcript lines)".to_string(),
        "── 02-out ──".to_string(),
        "  (no transcript lines)".to_string(),
      ]
    );

    std::fs::write(dir.join("transcript.jsonl"), "not json\n{oops\n").unwrap();
    let broken = ReviewState::new(
      dir.clone(),
      started_time(),
      vec!["01-mic".to_string()],
      Vec::new(),
      Vec::new(),
      0,
      None,
      "Recording saved".to_string(),
    );
    assert_eq!(broken.entries, 0);
    assert!(
      broken
        .read_error
        .as_deref()
        .unwrap_or("")
        .contains("corrupt"),
      "{:?}",
      broken.read_error
    );
    let _ = std::fs::remove_dir_all(dir);
  }

  #[test]
  fn review_scrolls_by_whole_lines_and_stops_at_the_last_page() {
    let dir = transcript_dir("review-scroll");
    let entries: Vec<TranscriptEntry> = (0..40)
      .map(|index| entry("01-mic", index as u64 * 1_000, "S1", None, "line"))
      .collect();
    // A 12-row inner pane over 81 single-row lines (track header + two lines per entry):
    // the last reachable offset is 69, so no scroll position can leave blank rows under
    // the transcript.
    let mut state = measured_state(&dir, &["01-mic"], &entries, 120, 12);
    assert_eq!(state.rows.len(), 81);
    assert_eq!(state.page, 12);
    state.scroll_line(1);
    assert_eq!(state.scroll, 1);
    state.scroll_page(1);
    assert_eq!(state.scroll, 13);
    state.scroll_to_end();
    assert_eq!(state.scroll, 69, "End shows the last page, never past it");
    state.scroll_line(1);
    assert_eq!(state.scroll, 69, "scrolling further must not overshoot");
    state.scroll_page(-1);
    assert_eq!(state.scroll, 57);
    state.scroll = 5;
    state.scroll_page(-1);
    assert_eq!(state.scroll, 0);
    state.scroll_line(-1);
    assert_eq!(state.scroll, 0);
    let _ = std::fs::remove_dir_all(dir);
  }

  #[test]
  fn review_end_reveals_the_tail_of_wrapped_lines() {
    let dir = transcript_dir("review-wrap-scroll");
    let long = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima";
    let entries: Vec<TranscriptEntry> = (0..6)
      .map(|index| entry("01-mic", index as u64 * 1_000, "S1", None, long))
      .collect();
    // 60 columns and 6 rows: each entry is a one-row header plus a 72-column text line
    // that wraps to 2 rows, so every entry takes 3 rows. Wrapping must keep the tail
    // reachable through the display-row scroll offset.
    let mut state = measured_state(&dir, &["01-mic"], &entries, 60, 6);
    assert_eq!(
      state.lines.len(),
      13,
      "track header + six entries x 2 lines"
    );
    assert_eq!(state.rows.len(), 19, "track header + 6 x 3 wrapped rows");
    assert_eq!(
      state.row_starts,
      vec![0, 1, 2, 4, 5, 7, 8, 10, 11, 13, 14, 16, 17]
    );

    state.scroll_page(1);
    assert_eq!(
      state.scroll, 5,
      "paging snaps to the start of a transcript line"
    );
    state.scroll_to_end();
    assert!(
      state.scroll + state.page >= state.rows.len(),
      "the last wrapped row must be on screen: scroll {} page {} rows {}",
      state.scroll,
      state.page,
      state.rows.len()
    );
    let last_line_start = *state.row_starts.last().unwrap();
    assert!(
      last_line_start >= state.scroll,
      "the final transcript line must be reachable: start {last_line_start}, scroll {}",
      state.scroll
    );
    let _ = std::fs::remove_dir_all(dir);
  }

  #[test]
  fn review_keys_scroll_then_return_to_picker_or_quit() {
    let (pulse, _calls) = fake_pulse();
    let mut app = App::with_pulse(pulse, test_notes_root()).unwrap();
    let dir = transcript_dir("review-keys");
    let entries: Vec<TranscriptEntry> = (0..40)
      .map(|index| entry("01-mic", index as u64 * 1_000, "S1", None, "line"))
      .collect();
    let state = measured_state(&dir, &["01-mic"], &entries, 120, 12);
    app.mode = Mode::Review(state);
    let press = |code| KeyEvent::new(code, KeyModifiers::NONE);

    app.handle_key(press(KeyCode::Down)).unwrap();
    assert_eq!(app.mode_scroll(), Some(1));
    app.handle_key(press(KeyCode::PageDown)).unwrap();
    assert_eq!(app.mode_scroll(), Some(13));
    app.handle_key(press(KeyCode::PageUp)).unwrap();
    assert_eq!(app.mode_scroll(), Some(1));
    app.handle_key(press(KeyCode::End)).unwrap();
    assert_eq!(app.mode_scroll(), Some(69));
    app.handle_key(press(KeyCode::Home)).unwrap();
    assert_eq!(app.mode_scroll(), Some(0));
    assert!(!app.should_quit);

    app.handle_key(press(KeyCode::Esc)).unwrap();
    assert!(matches!(app.mode, Mode::Picker));
    assert!(
      app
        .message
        .as_deref()
        .unwrap_or("")
        .contains("Recording saved"),
      "{:?}",
      app.message
    );
    assert!(!app.should_quit);

    app.mode = Mode::Review(review_state(&dir, &["01-mic"], &entries));
    app.handle_key(press(KeyCode::Char('q'))).unwrap();
    assert!(app.should_quit);
    assert!(matches!(app.mode, Mode::Picker));
    let _ = std::fs::remove_dir_all(dir);
  }

  /// The live pane names the queued recogniser audio only while there is any, so the
  /// operator sees the backlog the stop budget must drain before it drops the newest turns.
  #[test]
  fn backlog_notice_shows_queued_audio_and_stays_silent_at_zero() {
    assert_eq!(
      transcript_backlog_notice(0),
      None,
      "an empty queue adds no line"
    );
    assert_eq!(
      transcript_backlog_notice(3 * 1024 * 1024 + 1024),
      Some("recogniser backlog: 3.0 MiB queued".to_string()),
      "the gauge reports native-format queued bytes"
    );
    let small = transcript_backlog_notice(1024).unwrap();
    assert!(small.contains("1.0 KiB"), "{small}");
  }

  #[test]
  fn transcript_warning_surfaces_dropped_lines() {
    assert_eq!(transcript_warning(0, None), None);
    let warning = transcript_warning(3, Some("transcript queue byte cap reached")).unwrap();
    assert!(warning.contains("3 transcript lines dropped"), "{warning}");
    assert!(warning.contains("byte cap"), "{warning}");
    let only_problem = transcript_warning(0, Some("transcription disabled")).unwrap();
    assert!(
      only_problem.contains("transcription disabled"),
      "{only_problem}"
    );
    assert!(
      !warning.contains("dropped transcript line"),
      "the stored reason must not repeat the dropped wording: {warning}"
    );
  }

  #[test]
  fn transcription_off_hint_names_the_recorder_reason() {
    let notes = vec![
      "speaker names off: no speakers.json in speakers".to_string(),
      "transcript off: no parakeet-ultra-Q8_0.gguf model found in models".to_string(),
    ];
    assert_eq!(
      transcript_off_reason(&notes),
      "no parakeet-ultra-Q8_0.gguf model found in models"
    );
    assert!(transcript_off_reason(&[]).contains("parakeet-ultra"));
  }

  #[test]
  fn termination_signals_set_shutdown_flag() {
    fn wait_for_flag(flag: &AtomicBool) -> bool {
      for _ in 0..100 {
        if flag.load(Ordering::SeqCst) {
          return true;
        }
        std::thread::sleep(Duration::from_millis(2));
      }
      false
    }

    for signal in [SIGINT, SIGTERM, SIGHUP] {
      let signals = install_shutdown_signals().unwrap();
      let shutdown = signals.flag();
      assert!(!shutdown.load(Ordering::SeqCst));
      signal_hook::low_level::raise(signal).unwrap();
      assert!(
        wait_for_flag(&shutdown),
        "signal {signal} did not set the shutdown flag"
      );
      drop(signals);
    }
  }
  #[test]
  fn live_split_checkbox_defaults_on_and_toggles_with_tab_space() {
    let (pulse, _calls) = fake_pulse();
    let mut app = App::with_pulse(pulse, test_notes_root()).unwrap();
    assert!(app.live_split);
    assert_eq!(app.focus, PickerFocus::Sources);
    app
      .handle_key(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE))
      .unwrap();
    assert_eq!(app.focus, PickerFocus::LiveSplit);
    app
      .handle_key(KeyEvent::new(KeyCode::Char(' '), KeyModifiers::NONE))
      .unwrap();
    assert!(!app.live_split);
    assert!(app.message.as_deref().unwrap_or("").contains("disabled"));
    app
      .handle_key(KeyEvent::new(KeyCode::Char(' '), KeyModifiers::NONE))
      .unwrap();
    assert!(app.live_split);
    assert!(app.message.as_deref().unwrap_or("").contains("enabled"));
  }
}
