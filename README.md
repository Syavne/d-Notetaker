# d-Notetaker

A Linux-only Rust TUI for recording long video conferences from multiple PulseAudio /
PipeWire-Pulse sources at once. Pick microphones and output monitors, record each as a
separate native-format track, skip long silences while preserving speech edges, and
survive crashes with chunked, header-synced WAV files plus an atomically rewritten
manifest.

## Requirements

- Linux with PulseAudio or PipeWire-Pulse and the `pactl` / `parec` tools
  (`pulseaudio-utils` on Debian/Ubuntu, or the `pipewire-pulse` tools).
- Rust toolchain with edition 2024 support (tested with Rust 1.100) and a C compiler
  for the `webrtc-vad` build dependency via `cc`.
- `paplay` is needed only for the optional ignored live test.
- `pavucontrol` (optional) makes it easy to route a conference app's output to the
  virtual sink.
- No `libpulse-dev` or native PulseAudio development headers are required.

## Build and run

```sh
cargo build --release
./target/release/d-notetaker
```

Run from the directory where you want `notes/` to live; recordings are written to
`<current directory>/notes/`. The TUI has no command-line flags.

On startup it automatically creates a virtual output named `DNotetakerSink` and loops
its monitor back to the current default output, so a conference app can play into it
while you still hear the call. A green status line confirms the sink is ready; a setup
failure is shown as a warning and the TUI stays open for physical sources. On normal
exit the virtual sink and loopback are unloaded.

## Using the TUI

Select sources in the picker (inputs are marked `IN`, output monitors `OUT`, and the
virtual sink `(virtual output)`; unsupported formats are `[!]` and cannot be selected):

| Key | Picker action |
|---|---|
| `↑` / `↓` | Move selection |
| `Space` | Toggle selected source |
| `a` | Toggle all supported sources |
| `Enter` / `r` | Start recording selected sources |
| `f` | Refresh source list |
| `q` / `Esc` / `Ctrl-C` | Quit |

While recording, sources are locked and the screen shows elapsed time, track state,
chunk counts, and bytes saved:

| Key | Recording action |
|---|---|
| `s` / `Enter` | Stop and return to picker |
| `q` / `Ctrl-C` | Stop, finalize, and quit |

### Routing call audio

To record conference output through the virtual sink, route the app's playback stream
to `DNotetakerSink` (for example from `pavucontrol`, or with
`pactl move-sink-input <stream-index> DNotetakerSink`). You will still hear it through
the monitor loopback to the default output. Alternatively, select a physical output's
monitor directly. Mics are captured directly from their input sources.

## Output layout

Each recording starts a timestamped session directory:

```text
notes/
└── 2026-12-31_14-05-09/
    ├── manifest.json
    ├── 01-camera-mono/
    │   ├── 000001_000000000ms.wav
    │   └── 000002_000000420ms.wav
    └── 02-notetaker-virtual-sink/
        └── 000001_000000000ms.wav
```

- Chunk names are `<sequence:06>_<start_ms:09>ms.wav`; `start_ms` is the chunk start
  offset in that track's captured timeline.
- Collisions in the same second get a `-2`, `-3`, ... suffix.
- `manifest.json` (schema version 2) records the app version, local and UTC start
  timestamps, VAD settings (`frame_ms`, `aggressiveness`, `pre_roll_ms`,
  `speech_start_ms`, `silence_ms`, `min_utterance_ms`, `rms_floor`, `trailing_trim_ms`),
  and per-track metadata (`id`, `kind`, `source_name`, `description`, `sample_rate`,
  `channels`, `sample_format`, and chunks with `file`, `start_ms`, `duration_ms`,
  `data_bytes`, and `finalized`).
- `notes/` is ignored by git.

## Audio behavior

- **Native formats only:** each source is captured at its own sample format, rate, and
  channel count; nothing is resampled or remixed. Supported WAV-mapped formats:
  `s16le`, `s24le`, `s32le`, `float32le`. Sample specs are bounded to 1–384 kHz and
  1–32 channels; unsupported or out-of-range sources are listed but disabled.
- **Separate tracks:** each selected source gets its own `parec` process and worker
  thread; tracks are never mixed.
- **Speech detection:** WebRTC VAD (`webrtc-vad`, aggressiveness 2) classifies each
  20 ms source frame. Detection runs on an in-memory mono 16 kHz copy of the frame; the
  saved PCM stays byte-for-byte native. Defaults mirror STT-TTS: up to 400 ms
  pre-speech pre-roll, 100 ms consecutive speech to confirm start (5 frames), 300 ms
  minimum speech (15 speech frames, cumulative within a candidate whose pauses stay
  under the 700 ms silence window), 700 ms silence to end a segment, only the first
  200 ms of trailing silence kept, and a speech-frame RMS floor of 0.008 (~−42 dBFS).
  Background noise, silence, short blips, and quiet low-RMS candidates do not create
  files. Pending frames stay in memory until an utterance qualifies (candidate buffers
  are capped at 30 s per track); trailing silence is trimmed on close/stop.
- **Chunking and crash safety:** WAV chunks rotate at 300 s or 256 MiB. Data is flushed
  and the WAV header patched on every 64 KiB buffer flush, with `sync_data` every 2 s.
  `manifest.json` is written atomically and updates open-chunk progress every 2 s, so a
  crash or forced kill leaves playable chunks and up-to-date metadata (at most the last
  unflushed buffer and < 2 s of manifest progress are at risk).
- **No conversion/compression:** files are uncompressed PCM WAV (or IEEE float WAV for
  `float32le`). Storage for a long call is roughly `rate × channels × bytes/sample ×
  duration`; check free space before multi-hour sessions.

## Testing

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
cargo build
cargo test --test live_pulse -- --ignored   # needs a working PulseAudio/PipeWire-Pulse session
```

The live test creates an isolated pid-named null sink (no loopback, so no audible
playback), plays steady background noise followed by a generated 440 Hz tone with
`paplay`, and checks that noise opens no chunk while the tone produces one valid WAV
chunk with expected duration and RMS level. All other tests are offline: synthetic PCM
with injected speech detectors exercises the VAD gate (noise, blips, RMS floor,
pre-roll, trailing trim), chunk rotation, partial final frames, manifest updates,
Pulse parsing/provisioning with a fake runner, and TUI state with a fake Pulse backend;
the WebRTC detector is also unit-tested across supported formats/rates, silence, and
noise.

## Project layout

| Path | Purpose |
|---|---|
| `src/main.rs` | Terminal setup/restore and entry point |
| `src/pulse.rs` | PulseAudio CLI wrapper, devices/sample specs, virtual sink lifecycle |
| `src/session.rs` | Session directory, track ids, manifest serialization/atomic writes |
| `src/wav.rs` | Chunked WAV writer with header patching and syncs |
| `src/vad.rs` | WebRTC VAD detector (native-format 16 kHz mono copy), speech gate, pre-roll/pending buffers, RMS floor |
| `src/recorder.rs` | Recorder orchestration, `parec` workers, chunk rotation, status |
| `src/tui.rs` | Ratatui picker/recording UI and key handling |
| `tests/live_pulse.rs` | Ignored live PulseAudio smoke test |
| `.omo/` | Local plan, evidence, and notepads (gitignored) |

## Limitations

- Linux-only, PulseAudio/PipeWire-Pulse via `pactl`/`parec`.
- No live playback/monitoring of selected sources while recording.
- No pause/resume, chapter marks, compressed codecs, or STT transcription in this
  version; the manifest and separate tracks are structured for later STT consumption.
- Fixed VAD parameters and chunk limits; SIGINT/SIGTERM/SIGHUP trigger graceful
  shutdown (stop/join workers, finalize chunks, unload the virtual sink, restore the
  terminal). SIGQUIT/SIGKILL and power loss still rely on periodic flushes and next-open
  sink cleanup.
- Track workers are supervised: a worker panic marks that track `error`, finalizes its
  open chunk, and keeps the TUI and other tracks running; main-thread panics restore the
  terminal via Ratatui's panic hook. A second SIGINT/SIGTERM/SIGHUP during cleanup forces
  immediate exit.
- A pending VAD candidate can buffer up to 30 s per track in memory before it is
  discarded; this caps RAM if something continuously passes WebRTC VAD without
  reaching the RMS floor/minimum-speech rules.
- The virtual sink name is shared; run one instance at a time.
- Pulse null-sink monitors only emit frames while the sink has activity, so a track
  selected before call audio starts may begin at `start_ms = 0` with no pre-roll frames.
- `notes/` is resolved from the launch working directory.
- Hard-killed sessions leave the chunks in place but do not automatically merge or
  repair the manifest; readable WAV chunks and the latest atomic manifest are the
  recovery record.

## License

See [LICENSE.md](LICENSE.md).
