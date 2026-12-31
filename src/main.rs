use anyhow::{Context, Result};

fn main() -> Result<()> {
  let mut terminal = ratatui::try_init().context("initialize terminal")?;
  let result = d_notetaker::tui::run_tui(&mut terminal);
  ratatui::restore();
  if let Err(error) = result {
    eprintln!("d-notetaker: {error:#}");
    std::process::exit(1);
  }
  Ok(())
}
