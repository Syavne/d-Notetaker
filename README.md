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
  for the `webrtc-vad` build dependency via `cc`. `sherpa-onnx` downloads its prebuilt
  native libraries on first build (network needed unless cached or `SHERPA_ONNX_LIB_DIR`
  is set).
- Speaker model at `models/nemo_en_titanet_small.onnx` (39 MB, gitignored). It is
  required for live speaker splitting; override the path with
  `DNOTETAKER_SPEAKER_MODEL`. If missing, raw recording still works and live splitting
  is disabled with a warning. Download it with:
  `mkdir -p models && curl -L -o models/nemo_en_titanet_small.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/nemo_en_titanet_small.onnx`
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
| `↑` / `↓` | Move source selection |
| `Space` | Toggle focused source or the live-splitting checkbox |
| `Tab` | Move focus between the source list and the checkbox below it |
| `a` | Toggle all supported sources |
| `Enter` / `r` | Start recording selected sources |
| `f` | Refresh source list |
| `q` / `Esc` / `Ctrl-C` | Quit |

The checkbox below the source list controls **live speaker splitting** and is on by
default; it affects the next recording start. While recording, sources are locked and
the screen shows elapsed time, track state, raw chunk/intervention counts, bytes saved,
and whether live splitting is on:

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
    │   ├── 000001_000000000ms.wav          # raw continuous chunk (safety backup)
    │   ├── 000002_000000420ms.wav
    │   └── interventions/
    │       ├── 000001_S1_000001090ms.wav   # live speaker intervention
    │       └── 000002_S2_000003590ms.wav
    └── 02-notetaker-virtual-sink/
        ├── 000001_000000000ms.wav
        └── interventions/
            └── 000001_S1_000000040ms.wav
```

- Raw chunk names are `<sequence:06>_<start_ms:09>ms.wav`; intervention names are
  `<sequence:06>_<speaker>_<start_ms:09>ms.wav`; `start_ms` is the start offset in that
  track's captured timeline. Raw chunks are always written and kept as the mandatory
  safety backup even when interventions are produced.
- Collisions in the same second get a `-2`, `-3`, ... suffix.
- `manifest.json` (schema version 3) records the app version, local and UTC start
  timestamps, VAD settings (`frame_ms`, `aggressiveness`, `pre_roll_ms`,
  `speech_start_ms`, `silence_ms`, `min_utterance_ms`, `rms_floor`, `trailing_trim_ms`),
  and per-track metadata (`id`, `kind`, `source_name`, `description`, `sample_rate`,
  `channels`, `sample_format`, raw chunks with `file`, `start_ms`, `duration_ms`,
  `data_bytes`, `finalized`, and interventions with `file`, `speaker`, `start_ms`,
  `duration_ms`, `data_bytes`, `finalized`, `confidence`, `uncertain`).
- `notes/` and `models/` are ignored by git.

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
- **Live speaker splitting:** when enabled (default), each track gets a separate bounded
  diarizer thread fed `GateFrame`s over a size-bounded channel (target 8 MiB / 16–1024
  frames depending on native frame size); raw chunks are written first and never wait
  for ONNX inference (brief manifest mutex/sync contention with diarizer metadata writes
  is still possible). Speech islands (split at ≥200 ms pauses, minimum turn 300 ms,
  same-speaker gaps ≤1 s merged within a VAD segment, 40 ms padding, 10 s / 16 MiB island
  block cap) are embedded with in-process TitaNet-small via `sherpa-onnx` and assigned
  anonymous per-track speaker labels `S1..Sn` (cosine match ≥0.55, new <0.45, uncertain
  0.45–0.55; `U` with no confidence when embedding fails, the 64-speaker cap is hit,
  or a short unmatched island falls below cosine 0.05; new speakers have no fabricated
  confidence score). New speakers normally require either a ≥3 s single island or two
  similar unknown islands totaling ≥1 s from a bounded pending pool (max 8 candidates,
  cosine ≥0.45 to accumulate). A full pool replaces only its weakest candidate, and only
  with one measurably closer to promotion; a candidate the grown roster already covers
  at ≥0.55 is dropped rather than promoted, and a new speaker folds in the prototypes of
  matching candidates. Shorter unmatched islands are assigned to the nearest existing
  speaker with `uncertain` when cosine ≥0.05, keeping the roster from fragmenting. Up to
  16 prototypes per speaker. An empty VAD gate close (≥700 ms silence) always ends
  the turn, so same-speaker speech after a gate gap gets a new intervention file. One
  shared embedder extractor serializes ONNX calls across tracks. Intervention WAVs rotate
  at 300 s/256 MiB and use the same crash-safe writer. Queue overflow drops diarization
  work with a track problem (first problem retained) while raw chunks remain complete.
  Very long continuous speech is split into ≤10 s/16 MiB blocks and speaker changes
  without pauses inside a block are not detected (best effort). A model failure warning
  is shown while recording, appended to the stop message, and the picker checkbox shows
  `(model unavailable)` until a start succeeds with a working model.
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
DNOTETAKER_DIARIZATION_WAV=path/to/chunk.wav cargo test --test live_diarization -- --ignored
```

Diarization tuning tools live in `tools/diarization/` (anonymized STT-TTS benchmark
export, dry-run Rust runner, DER/boundary/fragmentation metrics); see
`tools/diarization/README.md` for usage and `docs/TUNING.md` for methodology, findings,
and tuned policy details.

The live test creates an isolated pid-named null sink (no loopback, so no audible
playback), plays steady background noise followed by a generated 440 Hz tone with
`paplay`, and checks that noise opens no chunk while the tone produces one valid raw WAV
chunk and a finalized live speaker intervention. The ignored `live_diarization` test
feeds a real WAV chunk through the streaming splitter with the real TitaNet model (e.g.
chunk 344 produces three speaker interventions). All other tests are offline: synthetic
PCM and fake embedders exercise the VAD gate (noise, blips, RMS floor, pre-roll, trailing
trim), live splitting (clusters, speaker bands, merge/rotation/failure), chunk rotation,
partial final frames, manifest updates, Pulse parsing/provisioning, and TUI state
including the live-split checkbox; the WebRTC detector is unit-tested across supported
formats/rates, silence, and noise.

## Project layout

| Path | Purpose |
|---|---|
| `src/main.rs` | Terminal setup/restore and entry point |
| `src/pulse.rs` | PulseAudio CLI wrapper, devices/sample specs, virtual sink lifecycle |
| `src/session.rs` | Session directory, track ids, manifest serialization/atomic writes |
| `src/wav.rs` | Chunked WAV writer with header patching and syncs |
| `src/vad.rs` | WebRTC VAD detector (native-format 16 kHz mono copy), speech gate, pre-roll/pending buffers, RMS floor |
| `src/diarization.rs` | In-process TitaNet/sherpa-onnx embedder, online speaker clusters, streaming island splitter, live intervention writer |
| `src/recorder.rs` | Recorder orchestration, `parec` workers, supervised diarizer threads/bounded queue, chunk rotation, status |
| `src/tui.rs` | Ratatui picker/recording UI, live-split checkbox, key handling |
| `tests/live_pulse.rs` | Ignored live PulseAudio smoke test (raw chunk + finalized intervention) |
| `tests/live_diarization.rs` | Ignored real-model streaming check on a WAV chunk (`DNOTETAKER_DIARIZATION_WAV`) |
| `.omo/` | Local plan, evidence, and notepads (gitignored) |

## Limitations

- Linux-only, PulseAudio/PipeWire-Pulse via `pactl`/`parec`.
- No live playback/monitoring of selected sources while recording.
- No pause/resume, chapter marks, compressed codecs, or STT transcription in this
  version; the manifest and separate tracks are structured for later STT consumption.
- Live speaker labels are anonymous and local to each track (`S1..Sn`, capped at 64);
  matching names against the STT-TTS speaker store is a future step. Overlapping
  speakers, very short interjections (<300 ms), same-speaker merging across a VAD gate
  close, and speaker changes inside a pause-free island block are not reliably split.
  Model loading failure disables interventions with a warning while raw chunks continue.
- Raw workers can briefly contend with diarizer manifest updates on the shared manifest
  mutex during atomic fsyncs; they never wait for ONNX inference.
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
