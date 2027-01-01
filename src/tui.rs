use crate::pulse::{Device, Pulse, VIRTUAL_SINK_NAME, VirtualSink};
use crate::recorder::{Recorder, RecorderOptions, TrackInfo, TrackState};
use crate::transcript::{TranscriptEntry, read_transcript};
use crate::vad::VadConfig;
use anyhow::{Context, Result};
use chrono::Local;
use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use ratatui::layout::{Constraint, Layout};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, List, ListItem, ListState, Paragraph};
use ratatui::{DefaultTerminal, Frame};
use signal_hook::SigId;
use signal_hook::consts::signal::{SIGHUP, SIGINT, SIGTERM};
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
  session_dir: PathBuf,
  tracks: Vec<TrackInfo>,
  live_split: bool,
  transcript_available: bool,
  transcript: Vec<TranscriptEntry>,
  transcript_dropped: u64,
  transcript_problem: Option<String>,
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
  /// Start-time notes carried over from the session that just ended.
  notes: Vec<String>,
  lines: Vec<String>,
  /// `lines` wrapped to the measured pane width. The paragraph is rendered without its own
  /// wrapping so a scroll offset in this list is exactly one terminal row per entry:
  /// `Paragraph::scroll` with `Wrap` offsets rendered rows, not logical lines, so a
  /// logical-line offset can never reach the tail of a wrapped transcript.
  rows: Vec<String>,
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
  stop_message: String,
}

impl ReviewState {
  fn new(
    session_dir: PathBuf,
    transcript_file: PathBuf,
    tracks: Vec<String>,
    notes: Vec<String>,
    dropped: u64,
    problem: Option<String>,
    stop_message: String,
  ) -> Self {
    let (entries, read_error) = match read_transcript(&transcript_file) {
      Ok(entries) => (entries, None),
      Err(error) => (Vec::new(), Some(format!("{error:#}"))),
    };
    let count = entries.len();
    let lines = build_review_lines(&tracks, &entries);
    Self {
      session_dir,
      transcript_file,
      tracks,
      notes,
      lines,
      rows: Vec::new(),
      row_starts: Vec::new(),
      width: 0,
      entries: count,
      scroll: 0,
      page: REVIEW_PAGE_FALLBACK,
      dropped,
      problem,
      read_error,
      stop_message,
    }
  }

  /// Measures the pane: re-wraps only when the width changed (a terminal resize) and then
  /// re-snaps the scroll offset, so a resize never leaves the offset past the last row.
  fn measure(&mut self, inner_width: usize, inner_height: usize) {
    let width = inner_width.max(20);
    if self.width != width {
      let (rows, row_starts) = wrap_display_rows(&self.lines, width);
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

fn format_clock(ms: u64) -> String {
  let hours = ms / 3_600_000;
  let minutes = (ms / 60_000) % 60;
  let seconds = (ms / 1_000) % 60;
  format!("{hours:02}:{minutes:02}:{seconds:02}")
}

/// One transcript line: `00:01:02  01·Ada Q  text` (enrolled name when matched).
fn transcript_line(entry: &TranscriptEntry) -> String {
  format!(
    "{}  {}·{}  {}",
    format_clock(entry.start_ms),
    track_qualifier(&entry.track_id),
    entry.display_name(),
    entry.text
  )
}

/// Review lines grouped per track, in track order, each entry in session time order.
fn build_review_lines(tracks: &[String], entries: &[TranscriptEntry]) -> Vec<String> {
  let mut lines = Vec::new();
  for track in tracks {
    lines.push(format!("── {track} ──"));
    let mut shown = 0usize;
    for entry in entries.iter().filter(|entry| &entry.track_id == track) {
      lines.push(transcript_line(entry));
      shown += 1;
    }
    if shown == 0 {
      lines.push("  (no transcript lines)".to_string());
    }
  }
  lines
}

/// Greedy word wrap of review lines into display rows no wider than `width`, returning the
/// rows plus the row each logical line starts on. The review screen renders these rows
/// directly (no widget wrapping), which is what keeps `↑`/`↓`, paging and `End` honest when
/// transcript sentences are longer than the terminal.
fn wrap_display_rows(lines: &[String], width: usize) -> (Vec<String>, Vec<usize>) {
  let width = width.max(1);
  let mut rows: Vec<String> = Vec::new();
  let mut starts: Vec<usize> = Vec::with_capacity(lines.len());
  for line in lines {
    starts.push(rows.len());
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
  }
  (rows, starts)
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
    let warning = recorder.warning().map(str::to_string);
    let tracks: Vec<String> = recorder
      .tracks()
      .iter()
      .map(|track| track.id.clone())
      .collect();
    let transcript_file = recorder.transcript_path();
    let transcription_on = recorder.transcription_enabled();
    let notes: Vec<String> = recorder.notes().to_vec();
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
    self.mode = Mode::Review(ReviewState::new(
      session_dir,
      transcript_file,
      tracks,
      notes,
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
    self.mode = Mode::Picker;
  }

  fn handle_key(&mut self, key: KeyEvent) -> Result<()> {
    if key.kind != KeyEventKind::Press {
      return Ok(());
    }
    let ctrl_c = key.modifiers.contains(KeyModifiers::CONTROL)
      && matches!(key.code, KeyCode::Char('c') | KeyCode::Char('C'));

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

  fn render_recording(&self, frame: &mut Frame, snapshot: &RecordingSnapshot) {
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
    let tracks_height =
      (snapshot.tracks.len() as u16 + 2).clamp(4, main_area.height.saturating_sub(4).max(4));
    let [tracks_area, transcript_area] =
      Layout::vertical([Constraint::Length(tracks_height), Constraint::Min(3)]).areas(main_area);
    frame.render_widget(
      Paragraph::new(lines).block(Block::bordered().title("Tracks (locked)")),
      tracks_area,
    );

    let mut transcript_lines: Vec<Line> = Vec::new();
    if let Some(warning) = transcript_warning(
      snapshot.transcript_dropped,
      snapshot.transcript_problem.as_deref(),
    ) {
      transcript_lines.push(Line::from(Span::styled(
        format!("! {warning}"),
        Style::default().fg(Color::Red),
      )));
    }
    if !snapshot.transcript_available {
      // Prefer the recorder's own reason (missing pinned model, live splitting off) over
      // the generic hint so the operator learns what to install.
      transcript_lines.push(Line::from(Span::styled(
        format!(
          "Transcription off: {}",
          transcript_off_reason(&snapshot.notes)
        ),
        Style::default().fg(Color::DarkGray),
      )));
    }
    let visible = transcript_area.height.saturating_sub(2) as usize;
    let budget = visible.saturating_sub(transcript_lines.len()).max(1);
    let start = snapshot.transcript.len().saturating_sub(budget);
    for entry in &snapshot.transcript[start..] {
      transcript_lines.push(Line::from(transcript_line(entry)));
    }
    frame.render_widget(
      Paragraph::new(transcript_lines).block(Block::bordered().title("Transcript")),
      transcript_area,
    );

    if let Some(message) = &self.message {
      frame.render_widget(
        Paragraph::new(message.clone()).style(Style::default().fg(Color::Yellow)),
        message_area,
      );
    }
    frame.render_widget(
      Paragraph::new("s / Enter stop & review transcript   ·   q stop & quit")
        .style(Style::default().fg(Color::DarkGray)),
      footer_area,
    );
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
        Some(RecordingSnapshot {
          elapsed: recorder.elapsed(),
          session_dir: recorder.session_dir().to_path_buf(),
          tracks: recorder.tracks().to_vec(),
          live_split: recorder.live_split_enabled(),
          transcript_available: recorder.transcription_enabled(),
          transcript: shared
            .as_ref()
            .map(|shared| shared.snapshot())
            .unwrap_or_default(),
          transcript_dropped: shared.as_ref().map(|shared| shared.dropped()).unwrap_or(0),
          transcript_problem: shared.as_ref().and_then(|shared| shared.problem()),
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
    if let Mode::Review(state) = &mut self.mode {
      state.measure(
        (main_area.width as usize).saturating_sub(2),
        (main_area.height as usize).saturating_sub(2),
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
      let rows: Vec<Line> = state.rows.iter().cloned().map(Line::from).collect();
      let paragraph = Paragraph::new(rows)
        .block(Block::bordered().title("Transcript (per track)"))
        .scroll((state.scroll as u16, 0));
      frame.render_widget(paragraph, main_area);
    }
    if let Some(message) = message {
      frame.render_widget(
        Paragraph::new(message).style(Style::default().fg(Color::Yellow)),
        message_area,
      );
    }
    frame.render_widget(
      Paragraph::new("↑/↓ PgUp/PgDn scroll · Enter/Esc back to picker · q quit")
        .style(Style::default().fg(Color::DarkGray)),
      footer_area,
    );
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
  use std::path::Path;
  use std::sync::{Arc, Mutex};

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

  fn write_transcript(dir: &Path, entries: &[TranscriptEntry]) -> PathBuf {
    let path = dir.join("transcript.jsonl");
    let mut writer = crate::transcript::TranscriptWriter::new(&path);
    for entry in entries {
      writer.append(entry).unwrap();
    }
    writer.sync_to_disk().unwrap();
    path
  }

  fn review_state(dir: &Path, tracks: &[&str], entries: &[TranscriptEntry]) -> ReviewState {
    ReviewState::new(
      dir.to_path_buf(),
      write_transcript(dir, entries),
      tracks.iter().map(|track| track.to_string()).collect(),
      vec![
        "speaker names off: no speakers.json in speakers".to_string(),
        "transcript off: no parakeet-ultra-Q8_0.gguf model found".to_string(),
      ],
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
  fn wrap_display_rows_splits_long_lines_and_tracks_line_starts() {
    let lines = vec![
      "── 01-mic ──".to_string(),
      "00:00:00  01·S1  one two three four five six seven eight nine ten".to_string(),
    ];
    let (rows, starts) = wrap_display_rows(&lines, 20);
    assert!(
      rows.len() > lines.len(),
      "the long line must wrap: {rows:?}"
    );
    assert!(
      rows.iter().all(|row| row.chars().count() <= 20),
      "no row may exceed the pane width: {rows:?}"
    );
    assert_eq!(starts, vec![0, 1], "one start per logical line");
    let rejoined = rows.join(" ");
    assert!(
      rejoined.contains("one") && rejoined.contains("ten"),
      "wrapping must not drop text: {rows:?}"
    );
    let (empty_rows, empty_starts) = wrap_display_rows(&[String::new()], 10);
    assert_eq!(empty_rows, vec![String::new()]);
    assert_eq!(empty_starts, vec![0]);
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
        "00:00:00  01·S1  first".to_string(),
        "00:00:01  01·Ada Q  second".to_string(),
        "── 02-out ──".to_string(),
        "00:00:00  02·U  third".to_string(),
      ]
    );
    let _ = std::fs::remove_dir_all(dir);
  }

  #[test]
  fn review_shows_placeholders_and_tolerates_missing_or_corrupt_files() {
    let dir = transcript_dir("review-empty");
    let state = ReviewState::new(
      dir.clone(),
      dir.join("transcript.jsonl"),
      vec!["01-mic".to_string(), "02-out".to_string()],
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

    std::fs::write(dir.join("broken.jsonl"), "not json\n{oops\n").unwrap();
    let broken = ReviewState::new(
      dir.clone(),
      dir.join("broken.jsonl"),
      vec!["01-mic".to_string()],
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
    // A 12-row inner pane over 41 single-row lines: the last reachable offset is 29, so no
    // scroll position can leave blank rows under the transcript.
    let mut state = measured_state(&dir, &["01-mic"], &entries, 120, 12);
    assert_eq!(state.rows.len(), 41);
    assert_eq!(state.page, 12);
    state.scroll_line(1);
    assert_eq!(state.scroll, 1);
    state.scroll_page(1);
    assert_eq!(state.scroll, 13);
    state.scroll_to_end();
    assert_eq!(state.scroll, 29, "End shows the last page, never past it");
    state.scroll_line(1);
    assert_eq!(state.scroll, 29, "scrolling further must not overshoot");
    state.scroll_page(-1);
    assert_eq!(state.scroll, 17);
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
    // 60 columns and 6 rows: each 89-column transcript line wraps to 2 rows, so the tail was
    // unreachable while the offset was counted in logical lines (the old bug: `End` landed at
    // row 6 of 13).
    let mut state = measured_state(&dir, &["01-mic"], &entries, 60, 6);
    assert_eq!(state.lines.len(), 7, "one header + six entries");
    assert_eq!(state.rows.len(), 13, "header + 6 x 2 wrapped rows");
    assert_eq!(state.row_starts, vec![0, 1, 3, 5, 7, 9, 11]);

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
    assert_eq!(app.mode_scroll(), Some(29));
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
