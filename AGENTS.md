# d-Notetaker — repository guide

Linux-only Rust TUI that records multiple PulseAudio / PipeWire-Pulse inputs and
output monitors as separate native-format tracks. Audio preservation is the primary
objective; silence gating and crash-safe chunked WAV output are part of that contract.
Global `~/.pi/agent/AGENTS.md` applies; this file adds repo-specific rules.

## Run and verify

Run from the directory where `notes/` should be created:

```sh
cargo run --release
```

| Purpose | Command |
|---|---|
| Format check | `cargo fmt --check` (2-space indent via `rustfmt.toml`) |
| Lint | `cargo clippy --all-targets -- -D warnings` |
| Unit tests | `cargo test` |
| Full build | `cargo build` |
| Live Pulse smoke (ignored by default) | `cargo test --test live_pulse -- --ignored` |
| Real-model streaming check (ignored) | `DNOTETAKER_DIARIZATION_WAV=... cargo test --test live_diarization -- --ignored` |
| Narrow module gates | `cargo test --lib pulse::`, `session::`, `wav::`, `vad::`, `diarization::`, `recorder::`, `tui::` |

The ignored live test needs PulseAudio/PipeWire-Pulse, `pactl`, `parec`, and `paplay`.
It creates an isolated pid-named null sink (no audible loopback) and removes it on
normal exit/panic. Never use real microphones or play audio to physical outputs in
automated tests; use synthetic PCM with the worker functions or isolated null sinks.

## Code map

| File | Responsibility |
|---|---|
| `src/main.rs` | Ratatui terminal init with restore-on-error, track-worker panic hook filter, error exit |
| `src/lib.rs` | Library module exports |
| `src/pulse.rs` | `pactl` runner abstraction, JSON source/sink listing, bounded `SampleSpec`/`SampleFormat` (1–384 kHz, 1–32 channels), `VirtualSink` provisioning and teardown |
| `src/session.rs` | Timestamped session directory allocation, track ids/slugs, manifest schema v3 (`SessionManifest`/`TrackManifest`/`ChunkManifest`/`InterventionManifest`/VAD config), atomic manifest writes |
| `src/wav.rs` | Native-format WAV writer, header patch on flush, `sync_data` every 2 s, 300 s / 256 MiB chunk constants |
| `src/vad.rs` | `WebrtcVad` detector (native PCM → in-memory mono 16 kHz copy), `SpeechDetector` seam, `GateFrame { index, data, is_speech }`, RMS/dBFS per format, and `VadGate` state machine (pre-roll ring, candidate buffering, min utterance, RMS floor, trailing trim, flush) |
| `src/diarization.rs` | `SherpaSpeakerEmbedder` (TitaNet-small ONNX), `SpeakerEmbedder` seam, online per-track speaker clusters, streaming `LiveSplitter` (islands, pauses, padding, intervention rotation), intervention writer |
| `src/recorder.rs` | `Recorder::start_with_options`/`stop`, one `parec` child + supervised raw worker per source, bounded diarizer channel + supervised diarizer thread, raw-first writes, checked frame allocation, VAD wiring, chunk rotation, track status atomics |
| `src/tui.rs` | Picker/recording screens, live-split checkbox under sources, key handling, virtual-sink lifecycle, signal-hook shutdown flag, fake-Pulse state tests |
| `tests/live_pulse.rs` | Ignored end-to-end Pulse test: virtual sink ensure/teardown, noise/tone playback into isolated sink, WebRTC VAD capture, raw chunk + finalized intervention file checks |
| `tests/live_diarization.rs` | Ignored real-model streaming check on a WAV chunk (`DNOTETAKER_DIARIZATION_WAV`), e.g. chunk 344 → 3 speakers |
| `examples/diarize_bench.rs` | Dry-run WAV → turn JSON runner for tuning (`DIAR_*` env overrides) |
| `tools/diarization/` | Local STT-TTS anonymized benchmark exporter + metrics evaluator; artifacts stay in gitignored `notes/`; methodology/findings in `docs/TUNING.md` |

## Non-negotiable invariants

- **Audio first.** Capture workers write directly to disk and never wait on the TUI or
  future STT consumers. Do not add unbounded queues or hold whole recordings in memory.
  Keep chunk files valid while open: flush data and patch the WAV header on every 64 KiB
  buffer flush and `sync_data` every 2 s. Persist open-chunk progress in the manifest
  every 2 s with `finalized: false`.
- **Native fidelity.** Do not resample, remix channels, or request a format/rate/channel
  count different from the source's native `sample_specification`. Supported formats are
  `s16le`, `s24le`, `s32le`, `float32le`; unsupported sources must stay unselectable rather
  than be converted. Adding a format requires updating `rms_dbfs` and WAV header mapping.
- **Separate tracks per source.** Never mix selected sources into one file. Sources are
  frozen for the duration of a recording; selection changes happen only in the picker.
- **Speech gate (STT-TTS-aligned defaults) is part of the behavior:** WebRTC VAD
  (`webrtc-vad`, aggressiveness 2) classifies every 20 ms source frame; detection uses an
  in-memory downmixed/16 kHz-resampled box-filter copy while saved PCM stays native.
  Defaults: ring capacity = pre-roll 400 ms + confirmation 5 frames (100 ms), so up to
  400 ms of pre-speech audio is retained; min utterance 15 speech frames (300 ms);
  silence end 35 frames (700 ms); trailing trim 10 frames (200 ms kept from the start of
  trailing silence); speech-frame RMS floor 0.008 linear (~−42 dBFS), averaged over
  speech frames only. Config windows must be multiples of `frame_ms` and
  `min_utterance_ms >= speech_start_ms`. Background noise, silence, short blips, and
  below-floor candidates must emit no files. Pending/held frames are bounded in memory
  (candidate cap 30 s per track) until qualification; `VadGate::flush` closes an emitted
  active segment with trimmed trailing silence and discards non-qualifying candidates.
  `GateDecision::Start` must never open over an existing chunk. Detector errors
  propagate as `Result` and surface as track errors. Chunk durations are derived from
  bytes written; `start_ms` and gate timing use nominal frame indices × rounded frame
  sample counts.
- **Chunk limits:** 300 s or 256 MiB (`MAX_CHUNK_DURATION_MS`, `MAX_CHUNK_BYTES`), well
  below the classic WAV 4 GiB RIFF limit. Rotation must not lose frames or reset the
  session timeline (`start_ms` stays relative to the session's captured-frame timeline).
- **Manifest is atomic and self-consistent (schema version 3).** `manifest.json` is
  written via `manifest.json.tmp` + rename; mutations happen under the store mutex. VAD
  metadata stores the STT-TTS-style fields (`aggressiveness`, `pre_roll_ms`,
  `speech_start_ms`, `silence_ms`, `min_utterance_ms`, `rms_floor`, `trailing_trim_ms`).
  Raw chunk entries exist from open until close and record `file`, `start_ms`,
  `duration_ms`, `data_bytes`, and `finalized`. Intervention entries record `file`,
  `speaker` (`S1..Sn`/`U`), `start_ms`, `duration_ms`, `data_bytes`, `finalized`,
  `confidence`, and `uncertain`. File layout:
  `notes/<YYYY-MM-DD_HH-MM-SS>[-N]/<NN>-<slug>/<seq:06>_<start_ms:09>ms.wav` and
  `<NN>-<slug>/interventions/<seq:06>_<speaker>_<start_ms:09>ms.wav`. Local and UTC
  session start times are stored in `manifest.json`.
- **Raw chunks are mandatory; live speaker splitting is best effort and asynchronous.**
  Raw workers write raw chunks first and never wait on ONNX inference; manifest updates
  still share a mutex and brief fsync contention with diarizer metadata is possible.
  Live splitting uses a size-bounded `sync_channel` (target 8 MiB, 16–1024 frames) with
  `try_send`, a supervised `track-diarizer-*` thread, and `LiveSplitter` island logic
  (pause split 200 ms, min turn 300 ms, merge gap 1 s within a VAD segment, pad 40 ms,
  island cap 10 s/16 MiB, intervention rotation 300 s/256 MiB, match 0.55/new 0.45,
  uncertain 0.45–0.55, single-island mint ≥3000 ms or two similar unknown islands
  totaling ≥1000 ms via pending pool (max 8 candidates, match ≥0.45; a full pool
  replaces only its weakest member, ranked by progress toward both mint gates
  (`min(islands/min_new_speaker_islands, speech_ms/min_new_speaker_ms)`), and only for
  a strictly closer newcomer; a candidate the grown roster already covers at ≥0.55 is
  dropped instead of promoted; minting folds the prototypes of roster-uncovered
  candidates matching ≥0.55 into the new speaker and keeps one whose prototypes did not
  fit the 16-prototype cap), short unmatched fallback to nearest existing if cosine
  ≥0.05 else `U`, prototypes max 16, clusters max 64, new and `U` speakers confidence
  `None`). A VAD gate close always ends the current intervention; same-speaker merging
  does not cross segments.
  One shared embedder mutex serializes ONNX calls across tracks. Queue overflow/embedding
  failure sets a track problem (first problem retained) but must not interrupt raw
  recording; `LiveSplitter::drop` avoids re-entry while panicking. A missing/broken model
  path (`models/nemo_en_titanet_small.onnx` or `DNOTETAKER_SPEAKER_MODEL`) disables
  splitting with a warning while raw recording continues; the picker checkbox shows
  `(model unavailable)` and the warning survives the stop message. Never remove raw
  chunks when interventions are added.
- **Diarization memory bound:** each track's diarizer queue is sized by frame bytes
  (target 8 MiB, min 16/max 1024 frames), current island is capped at 10 s **and** 16 MiB
  native bytes, gap/trailing buffers are frame-count bounded by merge/pause windows.
- **Virtual sink lifecycle:** `VirtualSink::ensure` owns `DNotetakerSink` (null sink)
  plus its monitor-to-default-sink loopback (20 ms latency), reusing an orphaned
  matching null sink and refreshing the loopback. Load a replacement loopback before
  unloading the old one; unload a newly created sink if loopback loading fails. `Drop`
  tears down modules owned by this instance. The sink name is single-instance only.
- **TUI cleanup:** `App::shutdown`, `VirtualSink::drop`, and `Recorder::drop` clean up on
  normal paths, errors, and panics. Keep `recorder.stop()` idempotent and kill/join all
  `parec` children. Do not add live playback/monitoring without explicit product approval.
- **Crash hardening:** `SampleSpec::parse`/`validate` bounds rate to 1–384 kHz and
  channels to 1–32; recorder frame sizing uses checked math and a 4 MiB cap; `VadGate::new`
  returns `Result` after `VadConfig::validate`; each track worker runs under
  `catch_unwind`, converting panics to `TrackState::Error` and finalizing any open chunk
  in `TrackWorkerState::drop`; the main panic hook filters `track-*` threads so worker
  panics do not restore/corrupt the TUI; `VadConfig` caps windows at 60 s and `VadGate::new`
  uses checked ring capacity; `main` restores the terminal if `try_init` fails; shutdown
  signals are registered before terminal init, SIGINT/SIGTERM/SIGHUP set a shared flag
  polled by the TUI loop so recording stops, chunks finalize, sink modules unload, and the
  terminal restores; a second signal force-exits and the handler guard unregisters on drop.

## TUI contract

- Picker: `↑/↓` move, `Space` toggle focused source or the live-split checkbox,
  `Tab` switch focus between source list and the checkbox (default on), unsupported
  formats refuse with a message, `a` toggle all supported, `Enter`/`r` start recording,
  `f` refresh sources, `q`/`Esc`/`Ctrl-C` quit.
- Recording: sources locked; `s`/`Enter` stop and return to picker;
  `q`/`Ctrl-C` stop and quit. Stopping finalizes all open chunks.
- Empty selection, unsupported source, provisioning failure, and track errors are shown
  in-app; do not panic the TUI for recoverable PulseAudio errors.
- `notes/` is always relative to the launch working directory and is gitignored.

## Boundaries and current limitations

- Linux + PulseAudio/PipeWire-Pulse only; no cross-platform backends, compressed codecs,
  live monitoring, pause/resume, bookmarks, dynamic source changes, or STT pipeline.
- SIGINT/SIGTERM/SIGHUP are handled gracefully via `signal-hook`; SIGQUIT/SIGKILL and
  power loss still rely on periodic chunk flushes and next-open sink refresh.
- Fixed VAD/diarization parameters (no config file yet); external `pactl` calls and
  blocking disk sync still have no timeouts.
- Speaker identification/names (matching STT-TTS enrolled voices) is not implemented;
  live labels are anonymous per-track `S1..Sn` capped at 64. Island splitting is
  pause-based with a 10 s/16 MiB block cap; overlapping speech, mid-block speaker changes
  without pauses, and same-speaker merging across a VAD segment close are missed.
  `sherpa-onnx` downloads prebuilt native libs on first build (network or
  `SHERPA_ONNX_LIB_DIR`); `models/` is gitignored and the model file must be present for
  live splitting. The `live_diarization` ignored test needs `DNOTETAKER_DIARIZATION_WAV`
  (or its local fallback path) and the model.
- `webrtc-vad` is a C-backed crate built through `cc`; a C compiler is a build
  requirement. `SpeechDetector` lets unit tests inject deterministic decisions; keep
  real WebRTC classification covered by the ignored live test (noise negative phase plus
  tone positive phase).
- Add any new native sample format to `decode_sample`/`rms_level` so VAD resampling and
  RMS floor checks stay correct.
- Pulse null-sink monitors only deliver frames while the sink is active; a track may
  start at `start_ms = 0` with no pre-roll if audio begins after recording starts.
- Do not delete or rewrite files under `notes/`; recordings are user data. Keep notes
  and `.omo/` out of git (already ignored). Update this file and `README.md` when
  behavior, keybindings, formats, paths, or limits change.
