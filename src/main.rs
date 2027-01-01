use anyhow::{Context, Result};
use std::panic;

fn main() -> Result<()> {
  // First: the native ASR/ggml log sink is a once-at-startup global and its default
  // is stderr, which would scribble over the alternate screen. Diagnostics land in
  // each session's `native.log` instead.
  d_notetaker::native_log::install();
  let signals = d_notetaker::tui::install_shutdown_signals()?;
  let shutdown = signals.flag();
  let mut terminal = match ratatui::try_init() {
    Ok(terminal) => terminal,
    Err(error) => {
      let _ = ratatui::try_restore();
      return Err(error).context("initialize terminal");
    }
  };
  install_worker_panic_filter();
  let result = d_notetaker::tui::run_tui(&mut terminal, &shutdown);
  ratatui::restore();
  if let Err(error) = result {
    eprintln!("d-notetaker: {error:#}");
    std::process::exit(1);
  }
  Ok(())
}

fn install_worker_panic_filter() {
  let previous = panic::take_hook();
  panic::set_hook(Box::new(move |info| {
    let is_track_worker = std::thread::current()
      .name()
      .is_some_and(|name| name.starts_with("track-"));
    if !is_track_worker {
      previous(info);
    }
  }));
}

#[cfg(test)]
mod tests {
  use super::*;
  use std::sync::Arc;
  use std::sync::atomic::{AtomicUsize, Ordering};

  #[test]
  fn worker_panic_filter_suppresses_only_track_threads() {
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_clone = calls.clone();
    let previous = panic::take_hook();
    panic::set_hook(Box::new(move |_| {
      calls_clone.fetch_add(1, Ordering::SeqCst);
    }));
    install_worker_panic_filter();

    let _ = std::thread::Builder::new()
      .name("track-7".to_string())
      .spawn(|| panic!("synthetic worker panic"))
      .unwrap()
      .join();
    assert_eq!(calls.load(Ordering::SeqCst), 0);

    let _ = std::thread::Builder::new()
      .name("main-other".to_string())
      .spawn(|| panic!("synthetic main panic"))
      .unwrap()
      .join();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    panic::set_hook(previous);
  }
}
