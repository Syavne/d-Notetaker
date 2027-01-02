# d-Notetaker

A Linux-only Rust TUI for recording long video conferences from multiple PulseAudio /
PipeWire-Pulse sources at once. Pick microphones and output monitors, record each as a
separate native-format track, skip long silences while preserving speech edges, and
survive crashes with chunked, header-synced WAV files plus an atomically rewritten
manifest.

## Models

All inference runs locally and offline. The model files are **not bundled** and are
**not downloaded at runtime**; place them manually in `models/`, point the environment
overrides at them, or populate the Hugging Face cache. Resolution order and the TitaNet
download command are under [Requirements](#requirements); [`docs/MODELS.md`](docs/MODELS.md)
owns each asset's size, sha256, license, pinned artifact URL, upstream revision, and
attribution notices.

| Asset | Used for | Required for | If missing |
|---|---|---|---|
| `nemo_en_titanet_small.onnx` | TitaNet speaker embeddings for live clustering and splitting | Live speaker splitting and transcription | Splitting and transcription are disabled with a warning; raw recording still works |
| `parakeet-ultra-Q8_0.gguf` | Multilingual speech-to-text (25 European languages), producing transcript turns | Live transcript | Transcript is disabled with a warning; raw recording and live splitting still work |
| `lang-id-voxlingua107-ecapa-Q8_0.gguf` | Spoken-language identification (107 languages); records `lang`, `lang_prob`, and the `en`/`es` in-scope mass | Optional language labels | The ASR model's language prediction is used instead, and `lang_prob` / `in_scope_prob` are omitted |

The two GGUF models are only used by the live transcript worker. TitaNet embeddings are
only used for local speaker clustering and splitting; optional speaker names come from
the separate read-only `speakers/` enrollment store, which is user data and is never
shipped. [`docs/MODELS.md`](docs/MODELS.md) is the single source for the three assets'
sizes, sha256 values, licenses, upstream revisions, modifications, and attribution
notices, including the open review note on the TitaNet-S license basis; the pinned specs
in `src/transcribe.rs` and `src/diarization.rs` are kept in step with it. If you
redistribute the model files or build binaries, preserve those notices and see
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for code-dependency notices.

## Requirements

- Linux with PulseAudio or PipeWire-Pulse and the `pactl` / `parec` tools
  (`pulseaudio-utils` on Debian/Ubuntu, or the `pipewire-pulse` tools).
- Rust toolchain with edition 2024 support (tested with Rust 1.100), a C compiler for the
  `webrtc-vad` build dependency via `cc`, and CMake plus a C++ compiler, which
  `transcribe-cpp` needs to build its vendored ggml (set `TRANSCRIBE_DIR` to an install
  prefix of a prebuilt transcribe.cpp — `cmake -DTRANSCRIBE_INSTALL=ON` + `cmake --install`
  — to skip that build). `sherpa-onnx` downloads its prebuilt
  native libraries on first build (network needed unless cached or `SHERPA_ONNX_LIB_DIR`
  is set).
- Speaker model at `models/nemo_en_titanet_small.onnx` (gitignored; its size, sha256, and
  license are in [`docs/MODELS.md`](docs/MODELS.md)), required for live speaker splitting;
  override the path with `DNOTETAKER_SPEAKER_MODEL`. If missing, raw recording still works
  and live splitting is disabled with a warning. Download it with:
  `mkdir -p models && curl -L -o models/nemo_en_titanet_small.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/nemo_en_titanet_small.onnx`
- ASR models for the live transcript (`transcribe-cpp` 0.6.0, CPU only), resolved in this
  order: `DNOTETAKER_ASR_MODEL` / `DNOTETAKER_LANGID_MODEL`, then `models/<file>`, then the
  local Hugging Face cache (`~/.cache/huggingface/hub/models--handy-computer--…`, also
  `HF_HUB_CACHE`, `HUGGINGFACE_HUB_CACHE`, `HF_HOME`, and `XDG_CACHE_HOME/huggingface/hub`).
  Nothing is downloaded at runtime; if the ASR model cannot be resolved
  the transcript is disabled with a warning and recording is unaffected.

  The pinned file names, sizes, and sha256 values for both GGUFs — with their licenses,
  pinned artifact URLs, upstream revisions, and attribution notices — are recorded in
  [`docs/MODELS.md`](docs/MODELS.md), the single source for those values.

  Size is always verified; the sha256 is computed once and cached in
  `$XDG_CACHE_HOME/d-notetaker/model-checks` keyed by path + size + mtime + a head/tail
  content fingerprint, so a replaced or edited file is re-hashed instead of trusted. Expect roughly 0.8 GiB resident while
  transcription is on (the pinned ASR GGUF plus the ASR runtime); the worker uses 4 inference
  threads and the language-ID session 2, always below the capture threads in priority.
- Language ID is reported, never restricted: each transcript line keeps the model's open-set
  `lang`/`lang_prob` and adds `in_scope_prob`, the open-set probability mass on the served
  languages (`IN_SCOPE_LANGUAGES` = `en`, `es`), computed from the same run so it costs no
  extra inference. Near 1.0 means the turn clearly is one of them, near 0.0 that it probably
  is neither; restricting the decision instead would only re-label turns that carry no
  recognizable text while reporting them at inflated confidence. Turns shorter than the
  language-ID model's 500 ms floor are centered in silence for that call only, so a 300 ms
  island still gets a language while saved audio and ASR input stay untouched.
- Optional read-only speaker-name store in `speakers/` (gitignored), copied from the
  STT-TTS enrollment store: `speakers/speakers.json` + `speakers/prototypes.npz`. Refresh
  it with `cp -a ../STT-TTS/speakers/. speakers/` after enrolling or retiring profiles;
  override the directory with `DNOTETAKER_SPEAKER_STORE`. d-Notetaker never writes to it.
  Loading validates the store (version, embedding dimension, `confirmed` status, declared
  versus loaded prototype counts per profile, finite values) and reports the sha256 of both
  `speakers.json` and `prototypes.npz` on the transcript review status line, so a stale or
  half-copied snapshot is visible.
- `paplay` is needed only for the optional ignored live tests.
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
| `↑` / `↓` | Scroll transcript history one wrapped row (or select a speaker when the panel is focused) |
| `PgUp` / `PgDn` | Scroll transcript history one page (or move five speakers in the panel) |
| `Tab` | Toggle focus between the transcript and the right-side Speakers panel |
| `e` | Edit the selected speaker label (choose an enrolled profile, type a manual name, or restore automatic) |
| `s` / `Enter` | Stop, finalize, and open the transcript review screen |
| `q` / `Ctrl-C` | Stop, finalize, and quit |

While recording, a transcript pane under the track list shows the recognized turns of
this session as they land (newest at the bottom, with a red warning line if any turn was
dropped, and the recorder's own reason when transcription is off), and a Speakers panel
on the right lists each detected track/local label with its identity (`manual`, `auto`
with score, `legacy`, or `unmatched`). The transcript history itself shows only the
immutable labels: each turn has a header line with the local wall-clock time in cyan and
the track-qualified label in yellow (`14:05:09 01·S2`), followed by the recognized
transcript text. Identity changes update the panel immediately without rewriting history
or transcript lines. While the recogniser is
behind, a yellow `recogniser backlog: <size> queued` line (rendered in B/KiB/MiB/GiB) shows
how much captured audio is still waiting to be transcribed — that is the backlog the
30-second stop budget has to drain before it starts dropping the newest turns; the
dropped-turn counter stays the loss record. Text wraps to the pane width (long
words are split) so nothing is clipped. The pane follows the newest turns until you scroll
up with `↑`/`PgUp`; scrolling back down to the last page with `↓`/`PgDn` resumes following.
The editor opened with `e` works during recording and in Review: `↑`/`↓` select an
auto candidate (scored), any confirmed enrolled profile, or the final `✎ Type a name…`
row; `Enter` on a profile saves it as a manual override, and `Enter` on `✎ Type a name…`
(or the `m` shortcut) switches to typing a free-form name for an unenrolled or confused
speaker; `r` restores the automatic suggestion by deleting the manual override; `Esc`
cancels/backs out. While a manual override exists, automatic identity matching and
`speakers.auto.json` updates are skipped for that label (the last auto evidence stays
frozen for `r`), and clearing the override resumes automatic updates on later turns.
After `s` / `Enter`, the review screen shows that session's
transcript grouped per track in the same two-line label-only format, with local time derived from
the session's local start and each turn's offset, plus the same right-side Speakers panel.
Long sentences wrap inside the pane while `↑`/`↓` still step whole transcript lines, and
the screen's status line repeats the session's start-time notes (live splitting,
speaker-store hashes, transcript off reason):

| Key | Transcript review action |
|---|---|
| `↑` / `↓` | Scroll one transcript line (wrapped lines included), or select a speaker when the panel is focused |
| `PgUp` / `PgDn` | Scroll one page, or move five speakers in the focused panel |
| `Home` / `End` | Jump to start / last page (the newest line is always reachable) |
| `Tab` | Toggle focus between the transcript and the Speakers panel |
| `e` | Edit the selected speaker label (same editor as during recording) |
| `Enter` / `Esc` | Back to the picker |
| `q` / `Ctrl-C` | Quit |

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
    ├── 02-notetaker-virtual-sink/
    │   ├── 000001_000000000ms.wav
    │   └── interventions/
    │       └── 000001_S1_000000040ms.wav
    ├── transcript.jsonl                      # one JSON object per recognized turn
    ├── speakers.json                         # manual per-track label -> identity overrides
    ├── speakers.auto.json                    # automatic identity evidence + candidates
    └── native.log                            # timestamped transcribe-cpp / ggml diagnostics
```

- Raw chunk names are `<sequence:06>_<start_ms:09>ms.wav`; intervention names are
  `<sequence:06>_<speaker>_<start_ms:09>ms.wav`; `start_ms` is the start offset in that
  track's captured timeline. Raw chunks are always written and kept as the mandatory
  safety backup even when interventions are produced.
- `transcript.jsonl` sits in the session directory, is created on the first recognized
  turn, and holds one JSON object per line: `track_id`, `file` (the intervention WAV),
  `speaker` (`S1..Sn`/`U`, the immutable track-local label), `start_ms`, `duration_ms`,
  `lang`, `lang_prob`, optional `in_scope_prob` (mass on `en`+`es`), and the provenance of the cut:
  `turn_seq` (the intervention sequence that names the WAV), `segment_seq` (the VAD segment
  on that track, counting from 1 — a jump counts segments that produced no line),
  `gap_before_ms` (post-pad gap to the previous finalized turn on the same track, 0 for the
  first turn and for contiguous files, and not necessarily to the previous line because a
  turn with empty recognition or a queue drop writes none) and `split_reason` (why the line
  ended: `speaker_change`, `pause` (only with a non-default `merge_gap_ms`), `rotation`,
  `segment_close`, `session_end`). Those four are absent in transcripts written before they
  existed and are always present in new lines. Then `text`. Each
  line is written in one buffer and `sync_all`ed as it is appended (and again on stop), so a
  crash costs at most the line being written, even against power loss; a truncated final
  line is skipped when reading, and a failed append is rolled back so the file can never
  gain a corrupt mid-file line. New lines omit `speaker_id`/`speaker_name`/`speaker_score`
  (legacy lines with those optional fields still read and act as fallback).
- `speakers.json` is the mutable session-level **manual speaker map** (distinct from the
  enrolled store at `speakers/speakers.json`), written by the TUI speaker panel's editor;
  edits through the panel are safe during an active recording or in Review without racing
  the transcript worker, while direct raw-file edits during recording are not supported:
  ```json
  {
    "version": 1,
    "tracks": {
      "01-radeon-high-definition-audio-controller": {
        "S2": {
          "speaker_id": "spk_0005",
          "speaker_name": "Elvis Avelardo García Rosales"
        }
      }
    }
  }
  ```
  Keys are `track_id` then local label (`S1..Sn`/`U`), so labels on different tracks never
  collide. Entries are manual overrides; `speaker_id` (enrolled store profile) and/or
  `speaker_name` are enough, and the editor removes an entry to restore the automatic
  suggestion. Writes are atomic via `speakers.json.tmp` + rename. The panel is the
  supported editor; direct raw-file edits are still possible for stopped sessions but are
  not needed.
- `speakers.auto.json` is the transcript worker's **automatic evidence** file, also
  written atomically via `speakers.auto.json.tmp` + rename. Each
  `tracks.<track_id>.<local_label>` entry holds the policy-approved automatic match
  (`speaker_id`, `speaker_name`, `speaker_score`; keeps the best score seen) and the latest
  top-5 `candidates` (`profile_id`, `name`, `score`) from the enrolled store, including
  below-threshold or ambiguous matches. It is owned by the transcript worker; do not
  hand-edit it while recording. Display resolution precedence is manual entry, then
  automatic evidence, then legacy embedded identity fields in old transcript lines, then
  the local label. A missing map falls back silently; a corrupt map is reported on the
  Speakers panel (or the recording transcript status line when the panel is hidden) and
  on the review info line, and the error clears once fixed.
- `native.log` sits in the session directory from the moment the recording starts and holds
  the `transcribe-cpp`/ggml diagnostics of that session (backend selection, weight
  memory-mapping and promotion, scheduler buffers, per-decode timings). Every physical line
  is stamped `UTC-ms level [source] message`, for example
  `2026-12-31T14:05:11.482Z info  [transcript] parakeet: using cpu backend (strict)`;
  embedded line breaks are split into separate stamped lines. Messages routed through
  `transcribe_log_set` keep the real level and thread name. Dependency paths that write
  directly to file descriptor 2 (`TRANSCRIBE_DUMP_DIR` debug output, geometry errors, ggml
  backtraces) bypass that callback, so while a recording session is attached the app
  redirects fd 2 through a pipe and records those writes as level `raw`, source `[stderr]`.
  Stop joins the transcript worker, then restores fd 2 and joins the reader while the log is
  still attached, draining every buffered line into the session before the sink detaches, so
  tail errors are not lost. This keeps the terminal clean without discarding error
  diagnostics. A failed fd 2 capture is recorded as a `native stderr capture off` note and
  never fails the recording. The file is capped at 4 MiB per session (a truncation note
  ends the file) and is diagnostic only: nothing in the app reads it back, and it never
  affects recording. While no session is attached, lines go to a bounded in-memory preview
  (256 lines / 64 KiB, oldest evicted under both caps) that is replayed into the next
  session's file.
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
  same-speaker gaps ≤1 s merged within a VAD segment, 40 ms padding (kept by the committed
  40-vs-160 ms sweep in `tools/diarization/pad_sweep.py`, which is a regression guardrail and
  not an ASR-quality proof: boundary F1 0.5295 vs 0.5227, DER 0.0323 vs 0.0299, under-500 ms
  clip share 0.0131 vs 0.0037 for 40 vs 160 ms; on real meeting audio 9 of 608 interventions —
  1.5% — stay under the 500 ms language-ID floor), 10 s / 16 MiB island
  block cap) are embedded with in-process TitaNet-small via `sherpa-onnx` and assigned
  anonymous per-track speaker labels `S1..Sn` (cosine match ≥0.60, new <0.45, uncertain
  0.45–0.60; `U` with no confidence when embedding fails, the 64-speaker cap is hit,
  or a short unmatched island falls below cosine 0.05; new speakers have no fabricated
  confidence score). New speakers normally require either a ≥3 s single island or two
  similar unknown islands totaling ≥1 s from a bounded pending pool (max 8 candidates,
  cosine ≥0.45 to accumulate). A full pool replaces only its weakest candidate, and only
  with one measurably closer to promotion; a candidate the grown roster already covers
  at ≥0.60 is dropped rather than promoted, and a new speaker folds in the prototypes of
  matching candidates. Shorter unmatched islands are assigned to the nearest existing
  speaker with `uncertain` when cosine ≥0.05, keeping the roster from fragmenting. Up to
  16 prototypes per speaker; each cluster also keeps a rolling normalized centroid updated
  on every confident match, including after the prototype cap, and identity queries that
  centroid. An empty VAD gate close (≥700 ms silence) always ends
  the turn, so same-speaker speech after a gate gap gets a new intervention file. One
  shared embedder extractor serializes ONNX calls across tracks. Intervention WAVs rotate
  at 300 s/256 MiB and use the same crash-safe writer. Queue overflow drops diarization
  work with a track problem (first problem retained) while raw chunks remain complete.
  Very long continuous speech is split into ≤10 s/16 MiB blocks and speaker changes
  without pauses inside a block are not detected (best effort). A model failure warning
  is shown while recording, appended to the stop message, and the picker checkbox shows
  `(model unavailable)` until a start succeeds with a working model.
- **Live transcription:** with live speaker splitting on (default) and the pinned ASR
  GGUF present, each finalized intervention WAV is queued by path + metadata (never PCM)
  to one supervised `transcript` thread per session over a byte-bounded channel (8 MiB of
  referenced audio plus at most one more turn, so a large island is never starved, and a
  256-message valve). The worker reads the finished WAV from disk,
  downmixes/resamples it in memory to 16 kHz mono `f32` (capped at 20 minutes per turn),
  identifies the language, and recognizes it with parakeet-ultra; results are appended to
  `transcript.jsonl`. Raw workers never wait on ASR, queue overflow drops transcript
  lines with a visible counter and warning (never audio), a missing model or store
  disables only transcription/names, and a session with no recognizable speech writes no
  transcript file. Pressing stop gives the worker up to 30 s for the turns already queued
  (30 s is measured, not guessed: ~0.057 ASR wall-seconds per audio-second on the reference
  session, measured idle and in isolation so it is a lower bound — budget a slow machine at
  the measured p95 — so the largest backlog admission allows, 262.1 s of real meeting audio
  in 43 turns under the 8 MiB target, drains in about 15 s, and `examples/transcript_bench`
  re-measures it anywhere) and then drops and counts the rest, so the UI never waits on an
  unbounded ASR backlog
  (raw audio is complete and synced before that point). Transcription is off whenever live splitting is off, because turns
  come from the diarizer. Names come from the read-only STT-TTS store: the diarizer thread
  compares a cluster's rolling normalized centroid against the enrolled prototypes and
  labels it only when top-1 cosine ≥0.60 AND top-1 minus top-2 ≥0.10 (`MATCH_THRESHOLD` /
  `MATCH_MARGIN`). The policy was calibrated on 2,814 corrected matched STT-TTS clips
  (26,613 s; session-summary speaker corrections applied) grouped into 52 session-speaker
  cluster centroids: zero wrong top-1 labels and 98.1% coverage at threshold 0.60 + margin
  0.10. The migrated-store centroid band measures worst self 0.9181 / best cross 0.6244,
  worst self margin 0.3464, and non-speech controls 0.11–0.14 (the ignored
  `live_speakers` gate asserts every profile centroid matches under the policy and controls
  do not). The worker writes automatic identity evidence and top candidates to the
  mutable session `speakers.auto.json` rather than embedding identity in new transcript
  lines; manual overrides live in `speakers.json` and win over auto matching (see above),
  and an unnamed enrolled profile labels by its profile id. Duplicated sources (a mic plus
  the monitor it feeds) are transcribed separately; duplicates are not collapsed.
- **No conversion/compression:** files are uncompressed PCM WAV (or IEEE float WAV for
  `float32le`). Storage for a long call is roughly `rate × channels × bytes/sample ×
  duration`; check free space before multi-hour sessions.

## Testing

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
cargo build
cargo run --release --example asr_link_probe   # sherpa-onnx + webrtc-vad + transcribe-cpp link gate
cargo test --test live_pulse -- --ignored   # needs a working PulseAudio/PipeWire-Pulse session
cargo test --test live_transcribe -- --ignored   # pinned GGUFs reproduce the EN/ES fixture text
cargo test --test live_speakers -- --ignored     # real STT-TTS store: match and non-match scores
cargo test --test live_native_log -- --ignored   # pinned-model + raw fd2 diagnostics land in native.log
DNOTETAKER_DIARIZATION_WAV=path/to/chunk.wav cargo test --test live_diarization -- --ignored
```

`examples/asr_link_probe.rs` exists to keep the three native crates linked into one
binary, which is where the sherpa-onnx / `webrtc-vad` / `transcribe-cpp` symbol clashes
would reappear. It runs with defaults (pinned models, EN fixture, positional overrides
allowed) and **asserts**: the VAD classifies the fixture as speech, parakeet-ultra produces
non-empty text that recognizes the known English fixture (`contains("meeting")`), the
language ID says `en` with an `en`+`es` in-scope mass above 0.5, a clip under the
language-ID 500 ms floor yields a language only through `pad_centered` (and is rejected
unpadded), and the TitaNet embedding of the same audio drifts by less than
`1e-3` before and after the ASR model loads. It also prints the measured timestamp
capability of the pinned recogniser (`TIMING_CAPABILITY timestamp_kind=Token
max_timestamp_kind=Token token_timings=yes` for parakeet-ultra: word/token timing comes
out of the normal run, so recognising a whole speech segment and labelling its timed spans
later is technically open). Exact fixture text and language (plus
in-scope mass and a sub-floor clip through `ParakeetTranscriber`) are asserted by the
ignored `live_transcribe` gate against the fixture manifest. Run it after
any dependency change; `transcribe-cpp`, `sherpa-onnx`, `webrtc-vad` and `zip` are all
pinned with `=` because a silent version move in one of them is what breaks the combined
link. The pinned ASR fixtures live in `tests/fixtures/asr/` (synthetic TTS only, with a
provenance manifest).

The ignored `live_native_log` gate is the console-cleanliness and diagnostic-capture check:
it attaches the native sink to a scratch `native.log`, installs `capture_stderr`, loads both
pinned GGUFs, writes a raw stderr marker and runs a decode. It asserts that the parakeet and
ecapa_tdnn load lines, a per-decode timing line and the raw-fd2 marker land in that file with
a UTC millisecond stamp, level and source tag; that callback lines carry the calling thread
name; and that dropping the guard detaches the sink. The offline `native_log_stderr` test
covers raw fd 2 capture and restoration between sessions without loading a model. Run the
ignored gate after any `transcribe-cpp` upgrade, whose releases have moved these messages
before.

Diarization tuning tools live in `tools/diarization/` (anonymized STT-TTS benchmark
export, dry-run Rust runner, DER/boundary/fragmentation metrics); see
`tools/diarization/README.md` for usage and `docs/TUNING.md` for methodology, findings,
and tuned policy details.

The live test creates an isolated pid-named null sink (no loopback, so no audible
playback), plays steady background noise followed by a generated 440 Hz tone with
`paplay`, and checks that noise opens no chunk while the tone produces one valid raw WAV
chunk and a finalized live speaker intervention. The ignored `live_diarization` test
feeds a real WAV chunk through the streaming splitter with the real TitaNet model (e.g.
chunk 344 produces three speaker interventions). The ignored `live_pulse` run also plays
the English speech fixture into the isolated sink twice in a second session — stopping 100 ms
after the second utterance, inside the 700 ms silence window — and asserts that two non-empty
`transcript.jsonl` lines come out of the full VAD → diarizer → intervention → transcript-worker
chain, one closed by `segment_close` and one by the stop flush as `session_end`. That phase is skipped with a
printed reason (never failed) when the pinned ASR GGUF cannot be resolved: the raw chunk and
finalized-intervention assertions — the audio contract — do not depend on the ASR assets.
All other tests are offline: synthetic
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
| `src/transcribe.rs` | Pinned GGUF specs, model resolution/verification (size + cached sha256), WAV decode, 16 kHz mono conversion, language ID with `IN_SCOPE_LANGUAGES` mass and `pad_centered` floor pad, `Transcriber` seam over `transcribe-cpp` |
| `src/speakers.rs` | Read-only STT-TTS speaker store loader (`speakers.json` + `prototypes.npz`), centroid/threshold/margin cosine matcher, top candidates, enrolled profile descriptors |
| `src/speaker_map.rs` | Session identity: manual `speakers.json` overrides, worker-owned `speakers.auto.json` evidence/candidates, atomic writes, resolution precedence |
| `src/transcript.rs` | `TranscriptEntry`, crash-safe `transcript.jsonl` writer/reader, automatic evidence update, byte-bounded supervised transcript worker |
| `src/native_log.rs` | Process-global `transcribe-cpp`/ggml log sink plus fd 2 pipe capture: bounded preview, per-session `native.log`, byte cap |
| `src/recorder.rs` | Recorder orchestration, `parec` workers, supervised diarizer threads/bounded queue, transcript worker wiring, native log/stderr capture lifecycle, chunk rotation, status |
| `src/tui.rs` | Ratatui picker/recording UI, live-split checkbox, label-only transcript pane, right-side Speakers panel and identity editor, review screen, key handling |
| `examples/asr_link_probe.rs` | Build/run gate for the combined native link |
| `tests/live_pulse.rs` | Ignored live PulseAudio smoke test (raw chunk + finalized intervention + end-to-end `transcript.jsonl` + `native.log`) |
| `tests/live_transcribe.rs` | Ignored real-model ASR check against `tests/fixtures/asr/` |
| `tests/live_speakers.rs` | Ignored real STT-TTS store matching check |
| `tests/live_native_log.rs` | Ignored gate that pinned-model and raw-fd2 diagnostics go to `native.log` |
| `tests/native_log_stderr.rs` | Offline regression that direct fd 2 writes land in `native.log` and stderr is restored |
| `tests/live_diarization.rs` | Ignored real-model streaming check on a WAV chunk (`DNOTETAKER_DIARIZATION_WAV`) |
| `.omo/` | Local plan, evidence, and notepads (gitignored) |

## Limitations

- Linux-only, PulseAudio/PipeWire-Pulse via `pactl`/`parec`.
- No live playback/monitoring of selected sources while recording.
- No pause/resume, chapter marks, or compressed codecs. Transcription is live and
  turn-based only: no streaming partials, no re-transcription of raw chunks, and no STT
  pipeline beyond `transcript.jsonl`.
- Live speaker labels are anonymous and local to each track (`S1..Sn`, capped at 64);
  Enrolled names are read from a snapshot of the STT-TTS store and never written back:
  there is no enrollment, no name learning, and no voice matching across sessions.
  Identity is keyed by local label in `notes/<session>/speakers.json` (manual) and
  `speakers.auto.json` (automatic evidence), so a mixed cluster can only carry one
  identity, automatic entries keep the best-scoring approved match per label, and manual
  corrections are made in the Speakers panel during recording or in Review (no per-turn
  override and no TUI enrollment). The panel lists labels detected from transcript lines,
  automatic evidence, or manual entries, so with transcription off it stays empty until a
  manual entry exists. Transcription
  requires live speaker splitting to be on. Mirrored sources (mic plus the output monitor
  it feeds) produce duplicate transcript lines. Overlapping speakers, very short
  interjections (<300 ms), same-speaker merging across a VAD gate close, and speaker
  changes inside a pause-free island block are not reliably split. Model loading failure
  disables interventions with a warning while raw chunks continue.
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

See [LICENSE.md](LICENSE.md) for the project license (ISC), [`docs/MODELS.md`](docs/MODELS.md)
for model provenance, attribution, and license texts, and
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for third-party code and asset notices.
