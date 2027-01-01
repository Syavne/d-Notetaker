//! Native ASR / ggml diagnostics, captured to a per-session file.
//!
//! `transcribe-cpp` and the ggml it links route every load and run diagnostic
//! (backend selection, memory-mapping, weight promotion, scheduler buffers,
//! per-decode timings) through one process-global C log sink. Left unconfigured
//! that sink is stderr, which scribbles over the ratatui alternate screen in the
//! middle of a recording. [`install`] replaces the sink once per process, and
//! [`attach`] points it at `native.log` inside one session directory for the
//! duration of that recording. With the sink installed and no session attached,
//! messages are held in a small bounded preview (then replayed into the next
//! session's file) and never reach the terminal.
//!
//! Some dependency paths bypass `transcribe_log_set()` and write directly to file
//! descriptor 2 (`transcribe-debug`, geometry errors, ggml backtraces). A
//! recording session holds [`capture_stderr`] alongside its [`attach`] guard; it
//! redirects fd 2 through a pipe and routes every line through the same bus as
//! `raw` / `[stderr]`, so those diagnostics still land in `native.log` instead
//! of corrupting the screen. Stopping the session restores the original stderr
//! only after the reader has drained into the still-attached log.
//!
//! The C contract is `transcribe_log_set()` exactly once at process startup,
//! before any model load or native worker thread exists. [`attach`] calls
//! [`install`] on first use so a caller cannot record with the sink
//! unconfigured, which is why the first recording must still precede any model
//! load of its own (including the speaker embedder).
//!
//! Routing itself lives in [`Bus`] so it is unit-testable without touching the
//! process-global sink; the statics here only hold one instance of it.

use anyhow::{Context, Result};
use chrono::Utc;
use std::ffi::CStr;
use std::fs::{File, OpenOptions};
use std::io::{self, LineWriter, Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::raw::{c_char, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use transcribe_cpp::sys::transcribe_log_level;

/// Session-level file holding native diagnostics, beside `manifest.json` and
/// `transcript.jsonl`.
pub const NATIVE_LOG_FILE: &str = "native.log";

/// Hard ceiling on one session's log; writing stops with a truncation note so a
/// chatty native library can never fill the disk or block an inference thread.
const MAX_SESSION_BYTES: u64 = 4 << 20;
/// Bounds on messages buffered while no session is attached.
const PREVIEW_MAX_LINES: usize = 256;
const PREVIEW_MAX_BYTES: usize = 64 << 10;
/// Longest stderr fragment buffered while waiting for a newline before it is emitted anyway.
const STDERR_PENDING_MAX_BYTES: usize = 64 << 10;

/// Native log level, mapped from the C enum (`CONT` is a continuation fragment).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Level {
  Info,
  Warn,
  Error,
  Debug,
  Continue,
  /// Bytes read from direct file-descriptor 2 writes rather than the C callback.
  Raw,
  None,
}

impl Level {
  fn from_c(raw: u32) -> Self {
    match raw {
      raw if raw == transcribe_log_level::TRANSCRIBE_LOG_LEVEL_INFO.0 => Self::Info,
      raw if raw == transcribe_log_level::TRANSCRIBE_LOG_LEVEL_WARN.0 => Self::Warn,
      raw if raw == transcribe_log_level::TRANSCRIBE_LOG_LEVEL_ERROR.0 => Self::Error,
      raw if raw == transcribe_log_level::TRANSCRIBE_LOG_LEVEL_DEBUG.0 => Self::Debug,
      raw if raw == transcribe_log_level::TRANSCRIBE_LOG_LEVEL_CONT.0 => Self::Continue,
      _ => Self::None,
    }
  }

  fn as_str(self) -> &'static str {
    match self {
      Self::Info => "info",
      Self::Warn => "warn",
      Self::Error => "error",
      Self::Debug => "debug",
      Self::Continue => "cont",
      Self::Raw => "raw",
      Self::None => "none",
    }
  }
}

struct Sink {
  id: u64,
  file: LineWriter<File>,
  written: u64,
  /// Set once the byte cap is hit or the file fails: the rest of the session drops.
  stopped: bool,
}

/// Where native messages go: the attached session file, or a bounded preview
/// until some session attaches.
#[derive(Default)]
struct Bus {
  sink: Mutex<Option<Sink>>,
  preview: Mutex<Vec<String>>,
  next_id: AtomicU64,
}

impl Bus {
  /// Points this bus at `path` until the returned guard is dropped.
  fn attach(self: &Arc<Self>, path: &Path) -> Result<NativeLogGuard> {
    let file = OpenOptions::new()
      .create(true)
      .append(true)
      .open(path)
      .with_context(|| format!("open native log {}", path.display()))?;
    let id = self.next_id.fetch_add(1, Ordering::Relaxed);
    {
      let mut sink = locked(&self.sink);
      *sink = Some(Sink {
        id,
        file: LineWriter::new(file),
        written: 0,
        stopped: false,
      });
    }
    self.write_line("# d-notetaker native diagnostics (transcribe-cpp + ggml), timestamps UTC");
    let preview = std::mem::take(&mut *locked(&self.preview));
    if !preview.is_empty() {
      self.write_line(&format!(
        "# {} line(s) emitted before this session started",
        preview.len()
      ));
      for line in preview {
        self.write_line(&line);
      }
    }
    Ok(NativeLogGuard {
      bus: Arc::clone(self),
      id,
    })
  }

  /// Formats one native message and routes it to the session file or preview.
  fn emit(&self, level: Level, text: &str) {
    let thread = thread::current().name().unwrap_or("unnamed").to_string();
    self.emit_labeled(level, &thread, text);
  }

  /// Emits one stamped physical line per embedded line break; raw stderr uses
  /// the synthetic `[stderr]` source because the originating thread is lost at fd 2.
  fn emit_labeled(&self, level: Level, source: &str, text: &str) {
    for part in text.split(['\n', '\r']) {
      if part.is_empty() {
        continue;
      }
      self.write_line(&format!(
        "{} {:<5} [{source}] {part}",
        Utc::now().format("%Y-%m-%dT%H:%M:%S%.3fZ"),
        level.as_str(),
      ));
    }
  }

  /// Appends `line` to the attached file, or previews it while none is attached.
  fn write_line(&self, line: &str) {
    let mut sink = locked(&self.sink);
    let Some(current) = sink.as_mut() else {
      self.push_preview(line);
      return;
    };
    if current.stopped {
      return;
    }
    let bytes = line.len() as u64 + 1;
    if current.written + bytes > MAX_SESSION_BYTES {
      let note = format!("# native log truncated at {MAX_SESSION_BYTES} bytes");
      if current.file.write_all(note.as_bytes()).is_ok() {
        let _ = current.file.write_all(b"\n");
      }
      let _ = current.file.flush();
      current.stopped = true;
      return;
    }
    if current.file.write_all(line.as_bytes()).is_err() || current.file.write_all(b"\n").is_err() {
      current.stopped = true;
      return;
    }
    current.written += bytes;
  }

  fn push_preview(&self, line: &str) {
    let line_bytes = line.len() + 1;
    if line_bytes > PREVIEW_MAX_BYTES {
      return;
    }
    let mut preview = locked(&self.preview);
    let mut bytes: usize = preview.iter().map(|held| held.len() + 1).sum();
    while !preview.is_empty()
      && (preview.len() >= PREVIEW_MAX_LINES || bytes + line_bytes > PREVIEW_MAX_BYTES)
    {
      let removed = preview.remove(0);
      bytes -= removed.len() + 1;
    }
    preview.push(line.to_string());
  }

  fn is_attached(&self) -> bool {
    locked(&self.sink).is_some()
  }
}

fn locked<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
  mutex
    .lock()
    .unwrap_or_else(|poisoned| poisoned.into_inner())
}

static BUS: OnceLock<Arc<Bus>> = OnceLock::new();
static INSTALLED: OnceLock<()> = OnceLock::new();

fn bus() -> Arc<Bus> {
  Arc::clone(BUS.get_or_init(|| Arc::new(Bus::default())))
}

/// Replace the process-global native log sink with ours. Idempotent; call once
/// at process startup, before any model load.
pub fn install() {
  INSTALLED.get_or_init(|| {
    // SAFETY: the supported once-at-startup install. The `None` userdata is
    // unused by the trampoline and the callback never unwinds into C.
    unsafe {
      transcribe_cpp::sys::transcribe_log_set(Some(trampoline), std::ptr::null_mut());
    }
  });
}

/// True once the sink is installed, i.e. nothing native can reach the terminal.
pub fn is_installed() -> bool {
  INSTALLED.get().is_some()
}

/// Attach the process-global bus to `path` until the returned guard is dropped.
pub fn attach(path: &Path) -> Result<NativeLogGuard> {
  install();
  bus().attach(path)
}

/// True while a session file is attached to the process-global bus.
pub fn is_attached() -> bool {
  bus().is_attached()
}

/// Restores the original stderr and drains the reader thread when dropped.
pub struct StderrCaptureGuard {
  saved: OwnedFd,
  reader: Option<JoinHandle<()>>,
}

impl Drop for StderrCaptureGuard {
  fn drop(&mut self) {
    if restore_fd(libc::STDERR_FILENO, self.saved.as_raw_fd())
      && let Some(reader) = self.reader.take()
    {
      let _ = reader.join();
    }
  }
}

/// Routes direct writes to file descriptor 2 into the global native log bus
/// until the returned guard is dropped.
///
/// Some `transcribe-cpp`/ggml diagnostics bypass `transcribe_log_set` and write
/// straight to stderr (`transcribe-debug`, geometry errors, ggml backtraces).
/// A recording session holds this guard until its transcript drain finishes, so
/// those bytes land in that session's `native.log` (or the bounded preview)
/// instead of corrupting the alternate screen. Each physical line is emitted as
/// level `raw`, source `[stderr]`, with a UTC millisecond stamp.
///
/// # Errors
/// Returns an error if the pipe cannot be created, stderr cannot be duplicated or
/// redirected, or the reader thread cannot be spawned; stderr is restored on failure.
pub fn capture_stderr() -> Result<StderrCaptureGuard> {
  let bus = bus();
  let mut fds = [0; 2];
  // SAFETY: pipe2 writes two owned descriptors into the array on success.
  if unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) } != 0 {
    return Err(io::Error::last_os_error()).context("create native stderr pipe");
  }
  // SAFETY: both descriptors were just created by pipe2 and are uniquely owned here.
  let read_fd = unsafe { OwnedFd::from_raw_fd(fds[0]) };
  let write_fd = unsafe { OwnedFd::from_raw_fd(fds[1]) };

  // SAFETY: dup duplicates the process's valid stderr descriptor.
  let saved_raw = unsafe { libc::dup(libc::STDERR_FILENO) };
  if saved_raw < 0 {
    return Err(io::Error::last_os_error()).context("duplicate stderr");
  }
  // SAFETY: saved_raw is a fresh owned descriptor from dup.
  let saved = unsafe { OwnedFd::from_raw_fd(saved_raw) };
  set_cloexec(saved.as_raw_fd()).context("mark saved stderr close-on-exec")?;

  // SAFETY: both descriptors are open; dup2 atomically points stderr at the pipe writer.
  if unsafe { libc::dup2(write_fd.as_raw_fd(), libc::STDERR_FILENO) } < 0 {
    return Err(io::Error::last_os_error()).context("redirect stderr to native log");
  }
  drop(write_fd);
  if let Err(error) = set_cloexec(libc::STDERR_FILENO) {
    restore_fd(libc::STDERR_FILENO, saved.as_raw_fd());
    return Err(error).context("mark redirected stderr close-on-exec");
  }

  let reader = File::from(read_fd);
  let reader_bus = Arc::clone(&bus);
  let handle = match thread::Builder::new()
    .name("native-stderr".to_string())
    .spawn(move || read_stderr_pipe(reader, reader_bus))
  {
    Ok(handle) => handle,
    Err(error) => {
      restore_fd(libc::STDERR_FILENO, saved.as_raw_fd());
      return Err(error).context("spawn native stderr reader");
    }
  };
  Ok(StderrCaptureGuard {
    saved,
    reader: Some(handle),
  })
}

fn set_cloexec(fd: RawFd) -> io::Result<()> {
  // SAFETY: fcntl operates on the supplied open descriptor.
  let flags = unsafe { libc::fcntl(fd, libc::F_GETFD) };
  if flags < 0 {
    return Err(io::Error::last_os_error());
  }
  // SAFETY: same descriptor, setting its descriptor flags.
  if unsafe { libc::fcntl(fd, libc::F_SETFD, flags | libc::FD_CLOEXEC) } < 0 {
    return Err(io::Error::last_os_error());
  }
  Ok(())
}

fn restore_fd(target: RawFd, source: RawFd) -> bool {
  loop {
    // SAFETY: source is an open owned descriptor and target is the descriptor to replace.
    let rc = unsafe { libc::dup2(source, target) };
    if rc >= 0 {
      return true;
    }
    if io::Error::last_os_error().kind() != io::ErrorKind::Interrupted {
      return false;
    }
  }
}

fn read_stderr_pipe(mut reader: File, bus: Arc<Bus>) {
  let mut chunk = [0u8; 8192];
  let mut pending = Vec::new();
  loop {
    match reader.read(&mut chunk) {
      Ok(0) => break,
      Ok(count) => {
        let mut rest = &chunk[..count];
        while let Some(index) = rest.iter().position(|byte| *byte == b'\n') {
          pending.extend_from_slice(&rest[..index]);
          emit_stderr_bytes(&bus, &pending);
          pending.clear();
          rest = &rest[index + 1..];
        }
        pending.extend_from_slice(rest);
        while pending.len() >= STDERR_PENDING_MAX_BYTES {
          let tail = pending.split_off(STDERR_PENDING_MAX_BYTES);
          emit_stderr_bytes(&bus, &pending);
          pending = tail;
        }
      }
      Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
      Err(_) => break,
    }
  }
  if !pending.is_empty() {
    emit_stderr_bytes(&bus, &pending);
  }
}

fn emit_stderr_bytes(bus: &Bus, bytes: &[u8]) {
  let bytes = bytes.strip_suffix(b"\r").unwrap_or(bytes);
  if bytes.is_empty() {
    return;
  }
  let text = String::from_utf8_lossy(bytes);
  bus.emit_labeled(Level::Raw, "stderr", &text);
}

/// Closes the current session's native log; messages after that are previewed
/// until the next [`attach`].
pub struct NativeLogGuard {
  bus: Arc<Bus>,
  id: u64,
}

impl Drop for NativeLogGuard {
  fn drop(&mut self) {
    let mut sink = locked(&self.bus.sink);
    if sink.as_ref().is_some_and(|current| current.id == self.id)
      && let Some(mut closed) = sink.take()
    {
      let _ = closed.file.flush();
    }
  }
}

/// The C log callback. A panic unwinding into C aborts the process and the sink
/// can fail, so a bad line is dropped instead.
extern "C" fn trampoline(level: transcribe_log_level, msg: *const c_char, _userdata: *mut c_void) {
  let _ = catch_unwind(AssertUnwindSafe(|| {
    if msg.is_null() {
      return;
    }
    // SAFETY: `msg` is a NUL-terminated C string valid for this call.
    let text = unsafe { CStr::from_ptr(msg) }.to_string_lossy();
    bus().emit(Level::from_c(level.0), &text);
  }));
}

#[cfg(test)]
mod tests {
  use super::*;
  use std::fs;
  use std::path::PathBuf;

  fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
      "dnt-native-log-{tag}-{}-{}",
      std::process::id(),
      std::thread::current()
        .name()
        .unwrap_or("thread")
        .rsplit("::")
        .next()
        .unwrap_or("x")
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
  }

  fn read(path: &Path) -> String {
    fs::read_to_string(path).unwrap_or_default()
  }

  /// `2026-02-06T12:34:56.789Z debug [thread] message`
  fn assert_utc_timestamp(line: &str) {
    let stamp: String = line.chars().take(24).collect();
    let bytes = stamp.as_bytes();
    assert!(
      bytes.len() == 24 && bytes[10] == b'T' && bytes[19] == b'.' && bytes[23] == b'Z',
      "{line}"
    );
  }

  #[test]
  fn attached_session_gets_timestamped_levelled_lines() {
    let bus = Arc::new(Bus::default());
    let root = temp_dir("attached");
    let path = root.join(NATIVE_LOG_FILE);
    let session = bus.attach(&path).expect("attach native log");
    assert!(bus.is_attached());
    bus.emit(Level::Info, "parakeet: using cpu backend (strict)");
    bus.emit(Level::Debug, "decoder: 54 iters, 47 tokens");
    bus.emit(Level::Continue, "ecapa_tdnn: weights memory-mapped");
    let text = read(&path);
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 4, "{text}");
    assert!(lines[0].starts_with('#'), "{text}");
    assert!(
      lines[1].contains("info ") && lines[1].contains("parakeet: using cpu backend (strict)"),
      "{text}"
    );
    assert!(
      lines[2].contains("debug ") && lines[2].contains("decoder:"),
      "{text}"
    );
    assert!(lines[3].contains("cont "), "{text}");
    assert_utc_timestamp(lines[1]);
    assert_utc_timestamp(lines[2]);
    drop(session);
    assert!(!bus.is_attached());
  }

  #[test]
  fn detached_bus_previews_and_does_not_reopen_the_file() {
    let bus = Arc::new(Bus::default());
    let root = temp_dir("detached");
    let path = root.join(NATIVE_LOG_FILE);
    let session = bus.attach(&path).expect("attach");
    bus.emit(Level::Warn, "first");
    drop(session);
    bus.emit(Level::Error, "after detach");
    let text = read(&path);
    assert!(text.contains("first"), "{text}");
    assert!(!text.contains("after detach"), "{text}");
    let replay = root.join("next.log");
    let session = bus.attach(&replay).expect("re-attach");
    assert!(read(&replay).contains("after detach"), "{}", read(&replay));
    drop(session);
  }

  #[test]
  fn pre_session_preview_is_replayed_into_the_next_session() {
    let bus = Arc::new(Bus::default());
    let root = temp_dir("replay");
    bus.emit(Level::Info, "before any session");
    let first = root.join("a.log");
    let second = root.join("b.log");
    let session = bus.attach(&first).expect("attach first");
    let first_text = read(&first);
    assert!(
      first_text.contains("emitted before this session started")
        && first_text.contains("before any session"),
      "{first_text}"
    );
    assert_eq!(first_text.lines().count(), 3, "{first_text}");
    bus.emit(Level::Info, "during first session");
    drop(session);
    let session = bus.attach(&second).expect("attach second");
    let second_text = read(&second);
    assert!(!second_text.contains("before any session"), "{second_text}");
    assert!(
      !second_text.contains("during first session"),
      "{second_text}"
    );
    drop(session);
  }

  #[test]
  fn preview_drops_oldest_lines_beyond_its_cap() {
    let bus = Arc::new(Bus::default());
    let root = temp_dir("bounded");
    for index in 0..(PREVIEW_MAX_LINES + 40) {
      bus.emit(Level::Debug, &format!("line-{index}"));
    }
    let path = root.join(NATIVE_LOG_FILE);
    let session = bus.attach(&path).expect("attach");
    let text = read(&path);
    assert_eq!(
      text.lines().count(),
      1 + 1 + PREVIEW_MAX_LINES,
      "preview must stay bounded at {PREVIEW_MAX_LINES} lines"
    );
    assert!(!text.contains("line-0\n"), "the oldest line was kept");
    assert!(
      text.contains(&format!("line-{}", PREVIEW_MAX_LINES + 39)),
      "{text}"
    );
    drop(session);
  }

  #[test]
  fn embedded_line_breaks_become_separate_stamped_lines() {
    let bus = Arc::new(Bus::default());
    let root = temp_dir("multiline");
    let path = root.join(NATIVE_LOG_FILE);
    let session = bus.attach(&path).expect("attach");
    bus.emit(Level::Debug, "first line\nsecond line\rthird line\r\n");
    let text = read(&path);
    let emitted: Vec<&str> = text.lines().skip(1).collect();
    assert_eq!(emitted.len(), 3, "{text}");
    for (line, expected) in emitted
      .iter()
      .zip(["first line", "second line", "third line"])
    {
      assert_utc_timestamp(line);
      assert!(line.contains("debug"), "{line}");
      assert!(line.ends_with(expected), "{line}");
    }
    drop(session);
  }

  #[test]
  fn preview_byte_cap_evicts_oldest_to_admit_newer_lines() {
    let bus = Arc::new(Bus::default());
    let root = temp_dir("preview-bytes");
    let filler = "x".repeat(30_000);
    for index in 0..3 {
      bus.emit(Level::Debug, &format!("line-{index} {filler}"));
    }
    let path = root.join(NATIVE_LOG_FILE);
    let session = bus.attach(&path).expect("attach");
    let text = read(&path);
    assert!(
      !text.contains("line-0 "),
      "oldest preview line should have been evicted ({} bytes)",
      text.len()
    );
    assert!(text.contains("line-1 "), "second preview line missing");
    assert!(text.contains("line-2 "), "newest preview line missing");
    drop(session);
  }

  #[test]
  fn byte_cap_stops_writing_with_a_truncation_note() {
    let bus = Arc::new(Bus::default());
    let root = temp_dir("cap");
    let path = root.join(NATIVE_LOG_FILE);
    let session = bus.attach(&path).expect("attach");
    let filler = "x".repeat(1024);
    for _ in 0..(MAX_SESSION_BYTES as usize / filler.len() + 64) {
      bus.emit(Level::Debug, &filler);
    }
    let text = read(&path);
    assert!(text.contains("native log truncated at"), "{text}");
    assert!(
      text.len() <= MAX_SESSION_BYTES as usize + 512,
      "log exceeded its cap: {} bytes",
      text.len()
    );
    drop(session);
  }

  #[test]
  fn levels_map_onto_the_c_enum_and_unknown_levels_drop_to_none() {
    assert_eq!(
      Level::from_c(transcribe_log_level::TRANSCRIBE_LOG_LEVEL_DEBUG.0),
      Level::Debug
    );
    assert_eq!(
      Level::from_c(transcribe_log_level::TRANSCRIBE_LOG_LEVEL_CONT.0),
      Level::Continue
    );
    assert_eq!(
      Level::from_c(transcribe_log_level::TRANSCRIBE_LOG_LEVEL_ERROR.0),
      Level::Error
    );
    assert_eq!(Level::from_c(99), Level::None);
    assert_eq!(Level::None.as_str(), "none");
    assert_eq!(Level::Raw.as_str(), "raw");
  }

  #[test]
  fn attaching_installs_the_global_sink_and_returns_a_working_guard() {
    let root = temp_dir("global");
    let path = root.join(NATIVE_LOG_FILE);
    let session = attach(&path).expect("attach global bus");
    assert!(is_installed());
    assert!(is_attached());
    drop(session);
    assert!(!is_attached());
    assert!(path.exists(), "{}", path.display());
  }
}
