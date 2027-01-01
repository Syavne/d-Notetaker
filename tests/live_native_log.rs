//! Ignored real-model gate for the native diagnostic channel: the pinned
//! parakeet-ultra GGUF is loud on stderr by default (backend choice, mmap
//! accounting, weight promotion, per-decode timings), and that chatter used to
//! scribble over the recording TUI. The `native_log` sink must instead land every
//! one of those lines, timestamped, in the session-level `native.log`, while
//! direct fd 2 writes are captured through the `raw`/[stderr] channel too.
//!
//! Run with: `cargo test --test live_native_log -- --ignored --nocapture`
//! Model resolution is the normal one (`DNOTETAKER_ASR_MODEL`/`DNOTETAKER_LANGID_MODEL`,
//! then `models/*.gguf`, then the Hugging Face cache). Nothing is downloaded.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use d_notetaker::native_log::{NATIVE_LOG_FILE, attach, capture_stderr};
use d_notetaker::transcribe::{
  LANG_ID_VOXLINGUA107, ModelOverrides, PARAKEET_ULTRA, ParakeetTranscriber, Transcriber,
  resolve_model, verify_model,
};

/// `YYYY-MM-DDTHH:MM:SS.mmmZ level [source] message`
fn has_stamp_and_tag(line: &str) -> bool {
  let bytes = line.as_bytes();
  if bytes.len() < 30 {
    return false;
  }
  let stamp_ok = bytes[..24]
    .iter()
    .enumerate()
    .all(|(index, byte)| match index {
      4 | 7 => *byte == b'-',
      10 => *byte == b'T',
      13 | 16 => *byte == b':',
      19 => *byte == b'.',
      23 => *byte == b'Z',
      _ => byte.is_ascii_digit(),
    });
  if !stamp_ok {
    return false;
  }
  let rest = &line[24..];
  rest.starts_with(' ') && rest.contains(" [") && rest.contains("] ")
}

fn scratch_dir(tag: &str) -> PathBuf {
  let dir = std::env::temp_dir().join(format!("dnt-live-native-log-{tag}-{}", std::process::id()));
  let _ = fs::remove_dir_all(&dir);
  fs::create_dir_all(&dir).expect("scratch dir");
  dir
}

#[test]
#[ignore = "loads the 740 MB pinned parakeet-ultra GGUF and runs real inference"]
fn pinned_model_diagnostics_land_in_native_log_not_the_terminal() {
  let repo = Path::new(env!("CARGO_MANIFEST_DIR"));
  let models_dir = repo.join("models");
  let overrides = ModelOverrides::from_env();
  let asr_path = resolve_model(&PARAKEET_ULTRA, overrides.asr.as_deref(), &models_dir)
    .expect("resolve pinned ASR GGUF");
  verify_model(&asr_path, &PARAKEET_ULTRA).expect("pinned ASR GGUF size and sha256");
  let langid_path = resolve_model(
    &LANG_ID_VOXLINGUA107,
    overrides.langid.as_deref(),
    &models_dir,
  )
  .expect("resolve pinned langid GGUF");
  verify_model(&langid_path, &LANG_ID_VOXLINGUA107).expect("pinned langid GGUF size and sha256");

  let root = scratch_dir("ignored");
  let path = root.join(NATIVE_LOG_FILE);
  let session = attach(&path).expect("attach native log");
  let stderr_capture = capture_stderr().expect("capture direct stderr");
  assert!(
    d_notetaker::native_log::is_installed(),
    "the native sink must be installed before any model load"
  );
  let raw_marker = "dnt-direct-stderr-marker";
  std::io::stderr()
    .write_all(format!("{raw_marker}\n").as_bytes())
    .expect("write raw stderr marker");

  // Model load is what emitted the lines that broke the TUI.
  let mut transcriber = ParakeetTranscriber::open(&asr_path, Some(&langid_path))
    .expect("open pinned parakeet transcriber");
  let loaded = fs::read_to_string(&path).expect("native log while loading");
  println!("native_log_lines_after_load={}", loaded.lines().count());
  assert!(
    loaded
      .lines()
      .next()
      .is_some_and(|line| line.starts_with('#'))
  );
  let loaded_lines: Vec<&str> = loaded
    .lines()
    .filter(|line| !line.starts_with('#'))
    .collect();
  assert!(
    loaded_lines
      .iter()
      .any(|line| line.contains("parakeet") && line.contains("using cpu backend")),
    "parakeet backend selection chatter missing:\n{loaded}"
  );
  assert!(
    loaded_lines
      .iter()
      .any(|line| line.contains("ecapa_tdnn") && line.contains("using cpu backend")),
    "ecapa language-ID load chatter missing:\n{loaded}"
  );
  assert!(
    loaded_lines
      .iter()
      .any(|line| line.contains("weights memory-mapped")),
    "weight accounting chatter missing:\n{loaded}"
  );

  // A real run must add its per-decode timing diagnostics, tagged with the calling thread.
  let samples = vec![0.0f32; 16_000 * 2];
  transcriber
    .transcribe(&samples)
    .expect("transcribe two seconds of silence");
  drop(transcriber);
  drop(stderr_capture);
  drop(session);

  let after_run = fs::read_to_string(&path).expect("native log after run");
  let _ = fs::remove_dir_all(&root);
  let grew = after_run.lines().count() > loaded.lines().count();
  println!("native_log_lines_after_run={}", after_run.lines().count());
  assert!(grew, "the run added no native diagnostics:\n{after_run}");

  let chatter: Vec<&str> = after_run
    .lines()
    .filter(|line| !line.starts_with('#'))
    .collect();
  assert!(
    chatter.iter().all(|line| has_stamp_and_tag(line)),
    "every native.log line must carry UTC ms, level, and source tag:\n{after_run}"
  );
  let caller = format!("[{}]", std::thread::current().name().unwrap_or("unnamed"));
  assert!(
    chatter.iter().any(|line| line.contains(&caller)),
    "callback lines must carry the calling thread name {caller}:\n{after_run}"
  );
  assert!(
    chatter
      .iter()
      .any(|line| line.contains("decoder:") && line.contains("total=")),
    "per-decode timing diagnostics missing:\n{after_run}"
  );
  assert!(
    chatter.iter().any(|line| {
      line.contains("raw") && line.contains("[stderr]") && line.ends_with(raw_marker)
    }),
    "direct fd 2 writes must land in native.log as raw [stderr] lines:\n{after_run}"
  );
  assert!(
    !d_notetaker::native_log::is_attached(),
    "dropping the session guard must detach the sink"
  );
}
