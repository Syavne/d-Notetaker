use crate::pulse::{Device, Pulse, VIRTUAL_SINK_NAME, VirtualSink};
use crate::recorder::{Recorder, RecorderOptions, TrackInfo, TrackState};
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
}

struct RecordingSnapshot {
  elapsed: Duration,
  session_dir: PathBuf,
  tracks: Vec<TrackInfo>,
  live_split: bool,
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
      speaker_model_path: None,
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

  fn stop_recording(&mut self) {
    let previous = std::mem::replace(&mut self.mode, Mode::Picker);
    if let Mode::Recording(mut recorder) = previous {
      let session_dir = recorder.session_dir().display().to_string();
      let warning = recorder.warning().map(str::to_string);
      let mut message = match recorder.stop() {
        Ok(()) => format!("Recording saved to {session_dir}"),
        Err(error) => format!("Stopped with errors ({session_dir}): {error:#}"),
      };
      if let Some(warning) = warning {
        message.push_str(&format!(" · {warning}"));
      }
      self.message = Some(message);
    }
  }

  fn handle_key(&mut self, key: KeyEvent) -> Result<()> {
    if key.kind != KeyEventKind::Press {
      return Ok(());
    }
    let ctrl_c = key.modifiers.contains(KeyModifiers::CONTROL)
      && matches!(key.code, KeyCode::Char('c') | KeyCode::Char('C'));

    match &self.mode {
      Mode::Recording(_) => {
        if ctrl_c || matches!(key.code, KeyCode::Char('q')) {
          self.stop_recording();
          self.should_quit = true;
        } else if matches!(key.code, KeyCode::Char('s') | KeyCode::Enter) {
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
    let checkbox_text =
      format!(" {checkbox_marker} Live speaker splitting (intervention files + raw chunks backup)");
    let checkbox_style = if self.focus == PickerFocus::LiveSplit {
      Style::default()
        .bg(Color::Blue)
        .fg(Color::White)
        .add_modifier(Modifier::BOLD)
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
    frame.render_widget(
      Paragraph::new(format!(
        "Sources locked — stopping finalizes chunks · Live speaker splitting: {live_label}"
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
    let tracks = Paragraph::new(lines).block(Block::bordered().title("Tracks (locked)"));
    frame.render_widget(tracks, main_area);

    if let Some(message) = &self.message {
      frame.render_widget(
        Paragraph::new(message.clone()).style(Style::default().fg(Color::Yellow)),
        message_area,
      );
    }
    frame.render_widget(
      Paragraph::new("s / Enter stop & return to picker   ·   q stop & quit")
        .style(Style::default().fg(Color::DarkGray)),
      footer_area,
    );
  }

  fn render(&mut self, frame: &mut Frame) {
    let snapshot = match &self.mode {
      Mode::Picker => None,
      Mode::Recording(recorder) => Some(RecordingSnapshot {
        elapsed: recorder.elapsed(),
        session_dir: recorder.session_dir().to_path_buf(),
        tracks: recorder.tracks().to_vec(),
        live_split: recorder.live_split_enabled(),
      }),
    };
    match snapshot {
      None => self.render_picker(frame),
      Some(snapshot) => self.render_recording(frame, &snapshot),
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
