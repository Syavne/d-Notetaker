//! Offline regression for direct file-descriptor 2 capture: native libraries
//! that bypass `transcribe_log_set` must still land in `native.log`.

use d_notetaker::native_log::{NATIVE_LOG_FILE, attach, capture_stderr, is_attached};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

fn scratch_dir() -> PathBuf {
  let dir = std::env::temp_dir().join(format!("dnt-native-stderr-{}", std::process::id()));
  let _ = fs::remove_dir_all(&dir);
  fs::create_dir_all(&dir).expect("scratch dir");
  dir
}

fn read(path: &Path) -> String {
  fs::read_to_string(path).expect("read native log")
}

#[test]
fn direct_stderr_is_captured_into_native_log_and_restored() {
  let root = scratch_dir();
  let first_path = root.join(NATIVE_LOG_FILE);
  let second_path = root.join("second.log");

  let first = attach(&first_path).expect("attach first native log");
  let capture = capture_stderr().expect("capture stderr");
  let first_marker = "dnt-raw-stderr-first";
  std::io::stderr()
    .write_all(format!("{first_marker}\n").as_bytes())
    .expect("write first raw stderr marker");
  drop(capture);
  drop(first);
  assert!(!is_attached(), "first session must detach");
  let first_text = read(&first_path);
  assert!(
    first_text.lines().any(|line| {
      !line.starts_with('#')
        && line.contains(" raw")
        && line.contains("[stderr]")
        && line.ends_with(first_marker)
    }),
    "direct stderr missing from first native.log:\n{first_text}"
  );

  let second = attach(&second_path).expect("attach second native log");
  let capture = capture_stderr().expect("capture stderr again after restore");
  let second_marker = "dnt-raw-stderr-second";
  std::io::stderr()
    .write_all(format!("{second_marker}\n").as_bytes())
    .expect("write second raw stderr marker");
  drop(capture);
  drop(second);
  let second_text = read(&second_path);
  let _ = fs::remove_dir_all(&root);
  assert!(
    second_text.lines().any(|line| {
      !line.starts_with('#')
        && line.contains(" raw")
        && line.contains("[stderr]")
        && line.ends_with(second_marker)
    }),
    "direct stderr missing from second native.log after restore:\n{second_text}"
  );
  assert!(
    !second_text.contains(first_marker),
    "first session's stderr leaked into second native.log:\n{second_text}"
  );
  assert!(
    !first_text.contains(second_marker),
    "second session's stderr leaked into first native.log:\n{first_text}"
  );
}
