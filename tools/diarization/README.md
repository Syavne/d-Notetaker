# Diarization tuning harness

Local, privacy-preserving tools for tuning the live diarization/clustering policy
against already-recorded STT-TTS conversations. Outputs live under `notes/` (gitignored).

## 1. Export an anonymized benchmark

`export_stt_tts.py` selects **matched** STT-TTS records whose audio WAV still exists,
anonymizes speaker IDs per session (`P1`, `P2`, ...), omits transcript text, and
reconstructs a 16 kHz mono WAV per session with silence gaps derived from `ts`,
`transcribe_s`, and `duration_s` (gaps capped by `--max-gap-ms`, default 2 s).

```sh
python3 tools/diarization/export_stt_tts.py --self-test
python3 tools/diarization/export_stt_tts.py \
  --out notes/tuning-benchmark \
  --sessions 2026-10-23-13-15-11,2026-10-27-15-13-24,2026-11-03-13-13-42,2026-11-06-13-11-23,2026-12-11-13-11-00,2026-12-21-09-58-27
```

Output: `notes/tuning-benchmark/benchmark.json` + `audio/bench_*.wav`. Original
sessions and speaker names are never copied into the manifest.

## 2. Run the Rust diarizer dry-run

`examples/diarize_bench.rs` replays a benchmark WAV through the production VAD gate and
`LiveSplitter` in dry-run mode (no intervention files/manifest writes) and prints turn
JSON. Key knobs can be overridden with environment variables:
`DIAR_THRESHOLD_ID`, `DIAR_THRESHOLD_NEW`, `DIAR_MIN_TURN_MS`, `DIAR_PAUSE_SPLIT_MS`,
`DIAR_MERGE_GAP_MS`, `DIAR_PAD_MS`, `DIAR_MAX_SPEAKERS`, `DIAR_MIN_NEW_SPEAKER_MS`, `DIAR_MIN_NEW_SPEAKER_ISLANDS`, `DIAR_SINGLE_ISLAND_MINT_MS`,
`DIAR_PENDING_MATCH_THRESHOLD`, `DIAR_SHORT_ASSIGN_FLOOR`, `DIAR_MAX_PENDING_SPEAKERS`,
`DIAR_MAX_PROTOTYPES`, `DIAR_VAD_AGGRESSIVENESS`, plus the other `DiarizationConfig` fields.

```sh
cargo build --example diarize_bench
```

## 3. Evaluate metrics

`evaluate.py` runs the dry-run example on each benchmark session (or reuses
`--outputs`), maps anonymous clusters to ground-truth labels by majority overlap, and
reports frame-based DER components with a 250 ms collar, speaker accuracy, speaker-change
boundary F1 (500 ms matching collar), turn/cluster counts, uncertain %, and `U` %.

```sh
python3 tools/diarization/evaluate.py --self-test
python3 tools/diarization/evaluate.py \
  --benchmark notes/tuning-benchmark/benchmark.json \
  --runner target/debug/examples/diarize_bench \
  --outputs notes/tuning-outputs/baseline \
  --out notes/tuning-outputs/baseline-metrics.json \
  --collar-ms 250
```

Pass `--env KEY=VALUE` (repeatable) to sweep parameters without rebuilding. `--outputs`
always reruns and overwrites cached JSON; add `--reuse-outputs` only when you are sure the
binary and config are unchanged. Benchmark labels are
approximate (derived from STT-TTS utterance timestamps minus transcribe latency) and
audio channels differ from d-Notetaker native captures, so treat results as relative
tuning signals and validate changes on native recordings (e.g. chunk 344).
