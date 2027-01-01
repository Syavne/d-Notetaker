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

## 4. Sweep the inter-turn pad (`PAD_MS`) against the guardrail rule

`pad_sweep.py` compares two `DIAR_PAD_MS` runs and applies an explicit decision rule, because
the boundary metric cannot prove that more padding improves recognition: boundary F1 uses a
fixed 500 ms collar, DER a 250 ms collar, and for any gap of at least `2 * pad` the trailing
and leading pads are the same size, so the predicted boundary midpoint does not move at all.
The sweep is a regression guardrail: keep the incumbent pad unless a candidate has a strictly
higher boundary F1, a DER at most 0.005 absolute worse than the incumbent, and an
under-500 ms clip share no worse than the incumbent. Ties keep the incumbent (the first pad
listed).

```sh
python3 tools/diarization/evaluate.py \
  --benchmark notes/tuning-benchmark/benchmark.json \
  --runner target/debug/examples/diarize_bench \
  --outputs notes/tuning-outputs/pad-sweep-40 \
  --out notes/tuning-outputs/pad-sweep-40-metrics.json \
  --collar-ms 250 --env DIAR_PAD_MS=40
python3 tools/diarization/evaluate.py \
  --benchmark notes/tuning-benchmark/benchmark.json \
  --runner target/debug/examples/diarize_bench \
  --outputs notes/tuning-outputs/pad-sweep-160 \
  --out notes/tuning-outputs/pad-sweep-160-metrics.json \
  --collar-ms 250 --env DIAR_PAD_MS=160
python3 tools/diarization/pad_sweep.py --metrics-dir notes/tuning-outputs --pads 40,160
```

It reads `<prefix>-<pad>-metrics.json` (the `--out` file, whose recorded `env` pad must match
its file name) plus `<prefix>-<pad>/*.json` (the `--outputs` per-session turns, which give the
share of turns shorter than `--clip-floor-ms`, default 500 ms, i.e. the clips below the
language-ID floor). Missing metrics, a mismatched recorded pad, or an incomplete `--pads` list
exit non-zero, so a half-run can never be read as a decision. The last line is
`PAD_SWEEP best_pad_ms=<n> boundary_f1=<f> der=<d> under_500_share=<f>`; that value is what
`src/diarization.rs`'s `PAD_MS` must equal.
