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
| Native link gate | `cargo run --release --example asr_link_probe` |
| Live ASR fixture gate (ignored) | `cargo test --test live_transcribe -- --ignored --nocapture` |
| Live speaker-store gate (ignored) | `cargo test --test live_speakers -- --ignored --nocapture` |
| Full build | `cargo build` |
| Live Pulse smoke (ignored by default) | `cargo test --test live_pulse -- --ignored` |
| Real-model streaming check (ignored) | `DNOTETAKER_DIARIZATION_WAV=... cargo test --test live_diarization -- --ignored` |
| Native-diagnostic gate (ignored) | `cargo test --test live_native_log -- --ignored --nocapture` |
| Narrow module gates | `cargo test --lib pulse::`, `session::`, `wav::`, `vad::`, `diarization::`, `recorder::`, `transcribe::`, `speakers::`, `transcript::`, `tui::` |

`transcribe-cpp`, `sherpa-onnx`, `webrtc-vad` and `zip` are pinned with `=` because they
must coexist in one binary: a caret range on any of them lets `cargo update` move native
code underneath the combined link. `examples/asr_link_probe.rs` is that gate — it runs
with defaults (pinned models + EN fixture) and asserts VAD output, non-empty text that
recognizes the EN fixture (`contains("meeting")`), `en` language ID with `en`+`es`
in-scope mass above 0.5, a sub-floor clip rejected unpadded and accepted through
`pad_centered`, and TitaNet drift `< 1e-3` across the ASR model load (an `es-*` override
is also checked for `es` and in-scope mass); it also prints the pinned model's measured
timestamp capability as `TIMING_CAPABILITY timestamp_kind=… max_timestamp_kind=…
token_timings=yes|no` (parakeet-ultra: `Token`/`Token`/`yes`, so word-level timing is
available without a second pass — the basis for the segment-then-label option), and the
verdict line is part of the gate; exact fixture text and language belong to
the ignored `live_transcribe` gate. It must keep building and running. CMake and a C++ compiler are
build requirements (`transcribe-cpp` builds its vendored ggml with CMake, or links a prebuilt
install prefix via `TRANSCRIBE_DIR`; `webrtc-vad` goes through `cc`).

The ignored live test needs PulseAudio/PipeWire-Pulse, `pactl`, `parec`, and `paplay`.
It creates an isolated pid-named null sink (no audible loopback) and removes it on
normal exit/panic, then plays the English speech fixture into that sink in a second
session — twice, stopping 100 ms after the second so that turn is still open at
`Recorder::stop` — and asserts two non-empty `transcript.jsonl` lines whose `split_reason`
proves both line-ends (`segment_close` and the stop flush's `session_end`), with
`turn_seq`/`segment_seq` continuous and `gap_before_ms` equal to the real inter-segment gap —
the only end-to-end proof of the VAD → diarizer → intervention → transcript-worker chain. That transcript phase
is skipped with a printed reason, never failed, when the pinned ASR GGUF cannot be resolved:
the raw chunk and finalized-intervention assertions (the audio contract) never depend on the
ASR assets, so a machine without them must still be able to run the audio gate. Never use real microphones or play audio to physical outputs in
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
| `src/transcribe.rs` | Pinned `GgufSpec`s, env/`models/`/HF-cache model resolution, size-always + cached-sha256 verification (stamp under `$XDG_CACHE_HOME/d-notetaker/model-checks`, keyed by path+size+mtime+a head/tail content fingerprint), WAV decode, in-memory 16 kHz mono `f32` conversion (20 min cap), language-ID session, `Transcriber` seam + `ParakeetTranscriber` (`n_threads` = 4 for ASR, 2 for language ID), `IN_SCOPE_LANGUAGES` mass and `pad_centered` language-ID floor pad |
| `src/speakers.rs` | Read-only STT-TTS store loader (`speakers.json` + `prototypes.npz`: NPY v1/v2 headers, UTF-32 `<U8` ids, version/dim/`confirmed`/declared-count/finite guards, sha256 of both files), max-cosine matcher (`MATCH_THRESHOLD = 0.60`, `MATCH_MARGIN = 0.10`, non-finite never matches), top-K `SpeakerCandidate`s and lightweight `EnrolledProfile` descriptors; `store_dir_from_env` (`DNOTETAKER_SPEAKER_STORE`, default `./speakers`) |
| `src/speaker_map.rs` | Session identity files: manual overrides `speakers.json` (TUI writer, `set_manual_identity`/`clear_manual_identity`), automatic evidence `speakers.auto.json` (worker writer, best match + top candidates), atomic tmp+rename writes, validation, display resolution precedence manual > auto > legacy > local |
| `src/transcript.rs` | `TranscriptEntry`, append+flush-per-line `transcript.jsonl` writer (`sync_all` on stop), truncated-tail-tolerant reader, automatic evidence update from finalized turns, byte-bounded queue + supervised `transcript` worker, bounded live snapshot |
| `src/native_log.rs` | Process-global `transcribe-cpp`/ggml log sink (`transcribe_log_set`) plus fd 2 pipe capture (`capture_stderr`): testable `Bus`, bounded pre-session preview, per-session `native.log`, 4 MiB byte cap |
| `src/diarization.rs` | `SherpaSpeakerEmbedder` (TitaNet-small ONNX), `SpeakerEmbedder` seam, online per-track speaker clusters with rolling centroid identity, streaming `LiveSplitter` (islands, pauses, padding, intervention rotation), intervention writer, top-5 enrolled candidates published on each `FinalizedTurn` |
| `src/recorder.rs` | `Recorder::start_with_options`/`stop`, one `parec` child + supervised raw worker per source, bounded diarizer channel + supervised diarizer thread, raw-first writes, checked frame allocation, VAD wiring, enrolled profile descriptors exposed to the TUI, native log/stderr capture lifecycle, chunk rotation, track status atomics |
| `src/tui.rs` | Picker/recording screens, live-split checkbox under sources, label-only transcript pane, right-side Speakers panel and single identity editor (candidate/profile picker, manual name, restore auto), `Mode::Review`, key handling, virtual-sink lifecycle, signal-hook shutdown flag, fake-Pulse state tests |
| `tests/live_pulse.rs` | Ignored end-to-end Pulse test: virtual sink ensure/teardown, noise/tone playback into isolated sink, WebRTC VAD capture, raw chunk + finalized intervention checks, second session playing two utterances and asserting two `transcript.jsonl` lines whose `split_reason` proves both line-ends (`segment_close` for the utterance that finished before stop, `session_end` for the turn the stop flush closed) |
| `tests/live_transcribe.rs` | Ignored pinned-GGUF ASR check against `tests/fixtures/asr/` (exact EN/ES text and language, in-scope mass, sub-floor padding through `ParakeetTranscriber`) |
| `tests/live_speakers.rs` | Ignored real-store matcher check reporting self/cross score bands and unmatched controls |
| `tests/live_native_log.rs` | Ignored gate: pinned parakeet/ecapa load and decode diagnostics plus direct fd 2 capture land in `native.log` |
| `tests/native_log_stderr.rs` | Offline regression: direct fd 2 writes land in `native.log` and original stderr is restored |
| `examples/asr_link_probe.rs` | Combined sherpa-onnx + `webrtc-vad` + `transcribe-cpp` link gate |
| `tests/fixtures/asr/` | Pinned synthetic EN/ES speech WAVs + provenance manifest for the ASR gates |
| `tests/live_diarization.rs` | Ignored real-model streaming check on a WAV chunk (`DNOTETAKER_DIARIZATION_WAV`), e.g. chunk 344 → 3 speakers |
| `examples/diarize_bench.rs` | Dry-run WAV → turn JSON runner for tuning (`DIAR_*` env overrides) |
| `examples/transcript_bench.rs` | Offline ASR bench on a real session's interventions: per-turn realtime factor (p50/p95) on the production path and a simulated stop-budget drain |
| `tools/diarization/` | Local STT-TTS anonymized benchmark exporter + metrics evaluator (`pad_sweep.py` compares diarization-pad candidates against the guardrail rule); artifacts stay in gitignored `notes/`; methodology/findings in `docs/TUNING.md` |
| `docs/MODELS.md` | Single source for each model asset's size, sha256, license, pinned artifact URL, upstream revision, and attribution/modification notice; `docs/licenses/` (model texts) and `docs/model-notices/` hold the verbatim texts it pins |
| `THIRD_PARTY_NOTICES.md` | Third-party **code** inventory (native components + direct crates) with its own `docs/licenses/` copies; defers all model facts to `docs/MODELS.md` |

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
  `notes/<YYYY-MM-DD_HH-MM-SS>[-N]/<NN>-<slug>/<seq:06>_<start_ms:09>ms.wav`,
  `<NN>-<slug>/interventions/<seq:06>_<speaker>_<start_ms:09>ms.wav`, and the session-level
  `transcript.jsonl` (created on the first recognized turn; one JSON object per line with
  `track_id`, `file`, `speaker` (immutable track-local `S1..Sn`/`U` label), `start_ms`,
  `duration_ms`, `lang`, `lang_prob`, optional `in_scope_prob`, optional provenance
  `turn_seq` (the intervention sequence that names the WAV), `segment_seq` (the VAD segment
  on that track from 1; a jump counts segments that produced no line), `gap_before_ms`
  (post-pad gap to the previous finalized turn on the same track, 0 for the first turn and
  for contiguous files — not necessarily to the previous line, because a turn with empty
  recognition or a queue drop writes none) and `split_reason` (why the line ended:
  `speaker_change`, `pause` (only reachable with a non-default `merge_gap_ms` below the VAD
  silence window), `rotation`, `segment_close`, `session_end`); those four are absent in
  files written before they existed, and lines written now always carry them), and `text`.
  New lines omit `speaker_id`/`speaker_name`/`speaker_score`; those legacy optional fields
  are still read from older files. Identity is split into two session files with one
  writer each: `speakers.json` holds manual overrides (`version: 1`,
  `tracks.<track_id>.<local_label>` entries with optional `speaker_id`/`speaker_name`,
  written atomically via `speakers.json.tmp` + rename by the TUI speaker panel) and
  `speakers.auto.json` holds automatic evidence (`speaker_id`, `speaker_name`,
  `speaker_score` keeping the best approved score, and the latest top-5 `candidates` from
  the enrolled store; written atomically via `speakers.auto.json.tmp` + rename by the
  transcript worker). Resolution precedence is manual > automatic > legacy embedded fields
  > local label; missing files fall back silently and a corrupt file reports its error in
  the panel (or the recording transcript status line when the panel is hidden) and the
  review info line, and clears once fixed. The panel editor is supported during
  active recording and in Review (manual overrides are safe to write live because the
  worker never touches `speakers.json`); direct raw-file hand edits during recording are
  not supported. Also the session-level `native.log` (that session's `transcribe-cpp`/ggml diagnostics and
  captured fd 2 writes, one `UTC-ms stamp level [source] message` physical line per
  message/fragment; diagnostic only and never read back). Local and UTC session start
  times are stored in `manifest.json`.
- **Raw chunks are mandatory; live speaker splitting is best effort and asynchronous.**
  Raw workers write raw chunks first and never wait on ONNX inference; manifest updates
  still share a mutex and brief fsync contention with diarizer metadata is possible.
  Live splitting uses a size-bounded `sync_channel` (target 8 MiB, 16–1024 frames) with
  `try_send`, a supervised `track-diarizer-*` thread, and `LiveSplitter` island logic
  (pause split 200 ms, min turn 300 ms, merge gap 1 s within a VAD segment, pad 40 ms —
  kept by the committed {40,160} sweep as a regression guardrail, not an ASR-quality proof:
  `tools/diarization/pad_sweep.py` measured boundary F1 0.5295 vs 0.5227, DER 0.0323 vs
  0.0299 and an under-500 ms clip share of 0.0131 vs 0.0037 for 40 vs 160 ms, and 160 ms
  failed the strictly-better-F1 rule; on real meeting audio 9/608 interventions (1.5%) stay
  under the 500 ms language-ID floor),
  island cap 10 s/16 MiB, intervention rotation 300 s/256 MiB, match 0.60/new 0.45,
  uncertain 0.45–0.60, single-island mint ≥3000 ms or two similar unknown islands
  totaling ≥1000 ms via pending pool (max 8 candidates, match ≥0.45; a full pool
  replaces only its weakest member, ranked by progress toward both mint gates
  (`min(islands/min_new_speaker_islands, speech_ms/min_new_speaker_ms)`), and only for
  a strictly closer newcomer; a candidate the grown roster already covers at ≥0.60 is
  dropped instead of promoted; minting folds the prototypes of roster-uncovered
  candidates matching ≥0.60 into the new speaker and keeps one whose prototypes did not
  fit the 16-prototype cap), short unmatched fallback to nearest existing if cosine
  ≥0.05 else `U`, prototypes max 16, clusters max 64, new and `U` speakers confidence
  `None`). Each cluster also tracks a rolling centroid sum/count updated on every
  confidently matched embedding (including after the 16-prototype cap), so identity never
  freezes on early prototypes. Each finalized turn also carries the top-5 enrolled-store
  candidates for its cluster centroid (including below-threshold/ambiguous matches) so the
  transcript worker can persist them for the speaker panel. A VAD gate close always ends
  the current intervention; same-speaker merging does not cross segments.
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
- **Transcription is best effort; audio and raw-first ordering stay first-class.** The
  transcript worker consumes only finalized-turn path+metadata events (never PCM) over a
  byte-bounded `sync_channel` (8 MiB of referenced audio, `TRANSCRIPT_QUEUE_MESSAGES = 256`
  valve, plus at most one more turn on an empty queue so a large island is never starved);
  overflow or a closed queue drops that line, increments a visible counter, and
  records the first problem. Raw capture and diarization never wait on ASR. The worker
  thread resolves, verifies (size always, sha256 once per path+size+mtime+fingerprint) and loads the
  pinned GGUFs itself, so `Recorder::start_with_options` never stalls on model I/O. Each
  turn is read from disk, downmixed/resampled in memory to 16 kHz mono `f32` (cap
  `MAX_ASR_INPUT_MS`), language-identified, and recognized with `n_threads = 4` (2 for
  language ID); empty recognition is not a failure and writes no file. Language ID is never
  restricted: `lang`/`lang_prob` stay the model's open-set label, and `in_scope_prob` records
  `IN_SCOPE_LANGUAGES` (`en`, `es`) mass from that same unrestricted run (no extra inference,
  no renormalized over-claiming; restricting the decision instead was measured on the real
  intervention corpus and changed no labelled turn that carried text). A turn whose clip is
  shorter than the language-ID model's `min_audio_ms` (500 ms, above the diarizer's 300 ms
  minimum turn) is centered in silence by `pad_centered` for that call only; saved audio, raw
  chunks and ASR input are never padded. `transcript.jsonl`
  is written as one buffer and `sync_all`ed per line (and again on stop), a failed append
  is rolled back to the last complete line and disables the writer, the reader tolerates a
  missing file and one truncated tail line, and the manifest stays schema v3
  (`src/session.rs` is not part of the transcript path). `Recorder::stop` joins the
  diarizers, then closes the transcript queue and joins that worker. Admission and close
  share one lock and the byte-cap reservation is a CAS, so the 8 MiB target is race-free, queue
  bytes never leak, and no turn can slip in after close returns. After close the worker
  gets at most `TRANSCRIPT_SHUTDOWN_BUDGET` (30 s, measured rather than guessed: ~0.057 ASR
  wall-seconds per audio-second on the 608-intervention reference session — measured idle and
  in isolation, so a lower bound, and the p95 figure is what a slow deployment should budget
  against — so the largest backlog admission allows (262.1 s of audio in 43 turns under the
  8 MiB target) drains in ~15 s — re-measure with `examples/transcript_bench` on slower
  hardware) for turns already queued and then drops
  and counts the rest, so stop never waits on an unbounded ASR backlog (one in-flight turn
  cannot be interrupted); a leaked sender can only delay the poll loop, never hang it. Transcript problems are warnings shown in the TUI, never stop failures, and
  transcription is disabled with a warning when the pinned model, live splitting, or the
  option is off. Speaker identity is read-only against the enrolled store: the diarizer
  thread matches a cluster's rolling normalized centroid against `speakers/` and labels it
  only when top-1 cosine ≥ `0.60` AND top-1 minus top-2 ≥ `0.10` (`MATCH_THRESHOLD` /
  `MATCH_MARGIN`; calibrated on 2,814 corrected STT-TTS clips → 52 session-speaker
  centroids, zero wrong top-1 labels at 98.1% coverage; migrated-store centroid band
  self 0.9181 / cross 0.6244, worst self margin 0.3464, negative controls 0.11–0.14).
  The transcript worker writes automatic evidence and top candidates to
  `speakers.auto.json` for finalized turns (including unmatched labels with candidates);
  manual overrides live in `speakers.json` and always win without being overwritten by auto
  updates. While a manual entry exists for a label, the diarizer skips store matching for
  that label and the transcript worker skips its auto-evidence update (last auto evidence
  stays frozen for restore-auto); clearing the manual entry resumes automatic updates.
  Store loading validates version, dimension, `confirmed` status,
  declared versus loaded prototype counts and finite values, and reports the sha256 of
  both files; a non-finite score never matches. Nothing is written to the enrolled store
  and no enrollment exists. `Recorder::notes` (live splitting, the sha256 of both store
  files, and every "… off: reason") is rendered as the review screen's status line, so a
  disabled feature always reaches the operator with its reason.
- **Native ASR/ggml diagnostics never touch the terminal; they go to the session file.**
  `transcribe-cpp` and ggml route load/run chatter (backend choice, weight mmap/promotion,
  scheduler buffers, per-decode timings) through one process-global C sink whose default is
  stderr — that output scribbles over the ratatui screen mid-recording. `main` calls
  `native_log::install()` as its first statement (the C API is once-at-startup, before any
  model load or native thread). `Recorder::start_with_options` attaches the sink to
  `native.log` and then installs `native_log::capture_stderr()` before `init_live_embedder`
  (so `install` precedes any model load even on library/test paths): fd 2 is redirected
  through a close-on-exec pipe into the same bus as `raw` / `[stderr]` lines, so dependency
  paths that bypass the callback (`TRANSCRIBE_DUMP_DIR` debug output, geometry errors, ggml
  backtraces) are still preserved instead of reaching the terminal. In `stop()`, the stderr
  guard is dropped before the log guard: restoring fd 2 and joining the reader while the log
  is still attached flushes the tail into this session, then the log guard detaches after
  the transcript worker has drained. With the sink installed and no session attached,
  callback messages go to a bounded in-memory preview (256 lines / 64 KiB, oldest evicted
  under both limits) replayed once into the next session's file, never to the terminal.
  Every physical line is `UTC-ms stamp level [source] message` (embedded line breaks split;
  callback lines use the calling thread name, fd 2 lines use `[stderr]`), capped at 4 MiB per
  session with a truncation note; the callback catches panics (unwinding into C aborts) and a
  failed write stops the session's log. Routing is diagnostic only: it never blocks a capture
  path and never affects recording, and failed log or fd 2 attach adds a `Recorder::notes`
  warning (`native log off: …` / `native stderr capture off: …`), never a start failure. Do
  not add `eprintln!`/stdout writes on any capture, diarizer, or transcript path, and never
  call `install`/`transcribe_log_set` after a model has loaded.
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
- Recording: sources locked; a transcript pane under the track list shows the session's
  transcript snapshot (newest kept in view) plus a red dropped-lines warning, and names the
  recorder's own reason when transcription is off; while audio is queued for the recogniser
  it also shows a yellow `recogniser backlog: <size> queued` line (native-format audio bytes
  from `TranscriptQueue::queued_bytes` through `Recorder::transcript_backlog_bytes`, never a
  second accounting, rendered with `format_bytes` in B/KiB/MiB/GiB, and absent at zero) so
  the operator can see the backlog that
  `TRANSCRIPT_SHUTDOWN_BUDGET` has to drain before it drops the newest turns — the drop
  counter, not this gauge, is the loss indicator; each turn renders a local wall-clock
  header line (session local start + `start_ms`, `HH:MM:SS`, cyan) with the immutable
  track-qualified speaker label (yellow, e.g. `01·S2`; names never appear in history rows),
  then the transcript text below it, both wrapped to the pane width so long text is never
  clipped; the pane follows the newest turns until `↑`/`↓` or `PgUp`/`PgDn` scroll the
  history by wrapped row/page, with `↓`/`PgDn` back at the last page resuming auto-follow
  (no mouse support); a right-side Speakers panel (shown when width ≥ 64) lists every
  detected `(track_id, label)` with its resolved identity (`manual`, `auto` + score,
  `legacy`, or `unmatched`) and panel error text, refreshed from
  `speakers.json`/`speakers.auto.json` every frame; `Tab` toggles focus between transcript
  and panel, `↑`/`↓` (`PgUp`/`PgDn` ±5) select a label, `e` opens the single identity editor
  (candidates first, then all enrolled profiles, then a final `✎ Type a name…` row; `Enter`
  saves the picked profile or switches to the manual-name input on that row, `m` is the
  manual-name shortcut, `r` restores automatic by deleting the manual entry, `Esc`
  cancels/backs out; `Ctrl-C` still stops/quits); the picker checkbox keeps showing `(model unavailable)`
  after a start whose speaker model failed to load; `s`/`Enter` stop, finalize, and open the
  transcript review screen; `q`/`Ctrl-C` stop and quit. Stopping finalizes all open chunks
  and `sync_all`s `transcript.jsonl`.
- Review (`Mode::Review`): per-track transcript of the session that just ended with the
  same two-line label-only turn layout (local wall-clock `HH:MM:SS` in cyan +
  track-qualified immutable label in yellow, then text), pre-wrapped into the pane's
  display rows so `↑`/`↓` step one whole transcript line and `End` always lands on the
  newest line; `PgUp`/`PgDn` one page, `Home`/`End` jump, `Tab` focuses the same right-side
  Speakers panel, `e` opens the same identity editor, `Enter`/`Esc` back to the picker,
  `q`/`Ctrl-C` quit. A status line above the list shows `Recorder::notes`. A dropped-lines
  counter, transcript problem, corrupt speaker map, or unreadable/corrupt transcript is
  reported on the review info line instead of failing the stop.
- Empty selection, unsupported source, provisioning failure, and track errors are shown
  in-app; do not panic the TUI for recoverable PulseAudio errors.
- `notes/` is always relative to the launch working directory and is gitignored.

## Boundaries and current limitations

- Linux + PulseAudio/PipeWire-Pulse only; no cross-platform backends, compressed codecs,
  live monitoring, pause/resume, bookmarks, dynamic source changes, or STT pipeline.
- SIGINT/SIGTERM/SIGHUP are handled gracefully via `signal-hook`; SIGQUIT/SIGKILL and
  power loss still rely on periodic chunk flushes and next-open sink refresh.
- Fixed VAD/diarization parameters and a compile-time `IN_SCOPE_LANGUAGES` set (no config file yet); external `pactl` calls and
  blocking disk sync still have no timeouts.
- Enrolled names come from a snapshot copy of the STT-TTS store in `speakers/`
  (`cp -a ../STT-TTS/speakers/. speakers/`; override with `DNOTETAKER_SPEAKER_STORE`);
  there is no STT-TTS runtime, no enrollment, and no cross-session voice matching, so
  unmatched speakers keep anonymous per-track `S1..Sn` labels capped at 64. Transcription
  requires live splitting, and mirrored sources (a mic plus the monitor it feeds) produce
  duplicate transcript lines. Session identity is label-keyed in
  `notes/<session>/speakers.json` (manual) and `speakers.auto.json` (automatic evidence):
  a mixed cluster can only carry one identity, automatic entries keep only the
  best-scoring approved match per label, and manual corrections are made in the Speakers
  panel during recording or Review (no per-turn override, no TUI enrollment, and direct
  raw-file edits during recording are unsupported; the panel lists labels from transcript
  lines, automatic evidence, or manual entries, so with transcription off it stays empty
  until a manual entry exists); there is still no enrollment, no name learning, and no
  cross-session voice matching. The live TUI snapshot is capped at `TRANSCRIPT_SNAPSHOT_TAIL` entries
  (the transcript file keeps everything). Models are never downloaded at runtime; `models/` and
  `speakers/` are gitignored; the native crates stay pinned with `=` because they must link
  in one binary. Model asset facts (file name, size, sha256, license) live only in
  `docs/MODELS.md`; `README.md`, `tests/fixtures/asr/manifest.json`, and
  `THIRD_PARTY_NOTICES.md` link there instead of restating them, and changing a pinned spec
  in `src/transcribe.rs` or `src/diarization.rs` requires updating that file's summary row
  and the matching `docs/model-notices/` notice in the same change. Island splitting is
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
