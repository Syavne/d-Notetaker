# Diarization Tuning Methodology and Findings

This document records how the live speaker-change splitter in `src/diarization.rs` was
tuned, what data and metrics were used, what changed, and which tradeoffs remain. All
benchmark audio and raw outputs are local under gitignored `notes/`; no speaker names,
transcript text, or original session IDs are copied into benchmark artifacts.

## Goal and constraints

- **Primary objective unchanged:** raw continuous chunks are written before and
  independently of diarization and are never blocked by ONNX inference.
- **Tuning target:** reduce speaker-label fragmentation (too many clusters, uncertain
  and `U` interventions, spurious speaker-change boundaries) without materially hurting
  frame-level speaker coverage/accuracy.
- **Best effort:** overlapping speech, very short interjections, channel mismatch, and
  mid-block speaker changes without pauses remain out of scope for this pass.
- **Live constraint:** labels are written into intervention filenames as interventions
  are created, so later online cluster renames/merges are not available without a format
  change. Tuning therefore biases toward *not minting* fragile new clusters.

## Benchmark corpus

Source: STT-TTS `transcripts/<session>/` records where `speaker_status == "matched"`,
`speaker_id` is present, and the referenced saved WAV exists (older sessions without
saved audio are skipped). Only six representative sessions were exported for the first
pass (204 MB):

| Benchmark id | Labeled turns | True speakers | Timeline |
|---|---:|---:|---:|
| `bench_001` | 85 | 4 | 872 s |
| `bench_002` | 102 | 3 | 1341 s |
| `bench_003` | 22 | 2 | 222 s |
| `bench_004` | 33 | 3 | 347 s |
| `bench_005` | 115 | 3 | 1331 s |
| `bench_006` | 141 | 3 | 2548 s |
| **Total** | **498** | **18** | **6661 s (111 min)** |

Reconstruction (`tools/diarization/export_stt_tts.py`):

- Matched records only; speaker IDs are replaced per session by `P1`, `P2`, ...
- Transcript text is never read into the benchmark.
- Utterance start is approximated as
  `ts - transcribe_s - actual_wav_duration_s`; consecutive records are placed on a
  16 kHz mono s16 timeline.
- Gaps between records are clamped to `[0, 2000]` ms so long idle periods do not bloat
  the corpus. Gaps above the VAD gate's 700 ms close threshold have the same effect on
  splitting, so clamping preserves turn-separation behavior.
- Caveats: timestamps are approximate (transcription/wait latency is not in the JSONL
  record); the source is the STT-TTS virtual-sink 16 kHz mono channel, not a native
  d-Notetaker mic/system-output track; and STT-TTS labels are utterance-level rather
  than sample-accurate diarization ground truth.

## Tooling

| File | Role |
|---|---|
| `tools/diarization/export_stt_tts.py` | Build anonymized benchmark manifest + reconstructed WAVs; includes `--self-test` |
| `examples/diarize_bench.rs` | Replay WAV through production VAD gate + dry-run `LiveSplitter`; prints turn JSON; configurable via `DIAR_*` env vars |
| `tools/diarization/evaluate.py` | Run the example over the benchmark and compute metrics; includes `--self-test` |
| `notes/tuning-benchmark/` | Local benchmark (`benchmark.json`, `audio/bench_*.wav`) |
| `notes/tuning-outputs/` | Cached turn outputs and metrics JSON files |

Reproduce from the repository root:

```sh
cargo build --example diarize_bench
python3 tools/diarization/export_stt_tts.py --self-test
python3 tools/diarization/evaluate.py --self-test
python3 tools/diarization/evaluate.py \
  --benchmark notes/tuning-benchmark/benchmark.json \
  --runner target/debug/examples/diarize_bench \
  --outputs notes/tuning-outputs/tuned \
  --out notes/tuning-outputs/tuned-metrics.json \
  --collar-ms 250
```

`--outputs` overwrites cached outputs by default; use `--reuse-outputs` only when the
binary and all config values are unchanged. Pass `--env KEY=VALUE` (repeatable) to sweep
parameters without rebuilding.

### Tunable policy parameters

`DiarizationConfig` fields (defaults in `src/diarization.rs`):

| Field | Tuned value | Purpose |
|---|---:|---|
| `threshold_id` | 0.60 | Cosine score required to confidently match an existing speaker (restored from 0.55 after native live replay; see below) |
| `threshold_new` | 0.45 | Below this, an island is unmatched and goes to pending/new-speaker logic |
| `short_assign_floor` | 0.05 | Minimum similarity to assign an unmatched short island to the nearest existing speaker |
| `single_island_mint_ms` | 3000 | A single unknown island at least this long may mint a new speaker |
| `min_new_speaker_ms` | 1000 | Cumulative speech required across pending unknown islands before minting |
| `min_new_speaker_islands` | 2 | Pending unknown islands required before minting |
| `pending_match_threshold` | 0.45 | Similarity required to accumulate an unmatched island into a pending candidate |
| `max_pending_speakers` | 8 | Bounded pending-candidate pool (progress-ranked eviction) |
| `max_prototypes` | 16 | Per-speaker prototype cap |
| `max_speakers` | 64 | Hard speaker-cluster cap before `U` fallback |
| `pause_split_ms` | 200 | Speech-island split threshold |
| `min_turn_ms` | 300 | Minimum speech per island to emit an intervention |
| `merge_gap_ms` | 1000 | Merge same-speaker islands within a VAD segment |
| `pad_ms` | 40 | Leading/trailing intervention padding |

The VAD gate (`VadConfig`: 700 ms silence, 300 ms minimum utterance, etc.) was not changed
during this tuning pass; all comparisons used the same VAD gates and chunk boundaries.

## Metrics

`tools/diarization/evaluate.py` uses a 20 ms frame grid over each reconstructed session:

- **Collar:** frames within 250 ms of a ground-truth turn boundary are ignored.
- **DER-like rate:** `(missed + false_alarm + speaker_error) / GT speech`, after mapping
  each predicted cluster to a ground-truth speaker by majority overlap. This mapping
  means over-clustering alone is not penalized by DER; cluster count, boundary F1, and
  uncertain/U rates are reported separately.
- **Speaker accuracy:** `1 - speaker_error / both_speech` on overlapping scored frames.
- **Speaker-change boundary F1:** predicted label-change boundaries matched to
  ground-truth speaker-change boundaries within 500 ms, one-to-one; averaged over
  sessions. This is sensitive to spurious label changes from over-clustering.
- **Fragmentation counters:** predicted turns vs GT turns, predicted clusters vs GT
  speakers, % uncertain interventions, % `U` interventions.
- **Coverage terms:** missed speech, false starts outside GT speech, speaker error.
- **Not measured here:** overlap-aware diarization, named-speaker identification, or
  real-time queue latency (covered by live tests and the full-conversation simulation).

## Tuning process and observations

1. **Baseline (pre-tuning):** `threshold_id=0.60`, `threshold_new=0.45`,
   `single_island_mint_ms` absent (any unmatched island could mint), no pending pool,
   no duration guard on minting, `max_prototypes=8`, `max_speakers=16`.

   Baseline aggregate: DER 3.18%, speaker accuracy 98.0%, boundary F1 40.3%,
   predicted speakers **14.5 avg vs 3.0 true**, uncertain **24.8%**, `U` **11.2%**
   (one session hit the 16-cluster cap and put 36% of turns in `U`), turns/GT 1.23.
   Clear failure mode: single noisy/short islands were minted as one-off clusters.

2. **Blunt minimum island duration alone** (e.g. requiring ≥1.0–4.0 s before minting)
   cut clusters, but either left many 1–5 s outlier clusters (1 s) or increased speaker
   error/uncertainty (4 s) and still minted one-off long outliers. Rejected as the sole
   policy.

3. **Provisional pending-speaker policy (adopted):**
   - unmatched short islands (<3 s) do not mint a cluster; they either join a similar
     pending unknown candidate or fall back to the nearest existing speaker as
     `uncertain` when cosine ≥0.05, otherwise `U`;
   - a pending candidate must accumulate ≥2 islands and ≥1 s total speech before
     promotion; a single ≥3 s unknown island may mint directly;
   - retention rules added after the first tuning pass, then re-benchmarked (see
     *Follow-up: pending-pool retention rules*): a minted speaker folds in the prototypes of pending
     candidates that match it at `threshold_id`, a candidate already covered by a grown
     cluster at `threshold_id` is dropped instead of promoted (drifting speakers were
     still minting duplicate clusters before this), and a full pool replaces only its
     weakest candidate, ranked by progress toward both minting gates
     (`min(islands/min_new_speaker_islands, speech/min_new_speaker_ms)`) so a candidate
     one short island from promotion is not discarded for a fresh 400 ms island;
   - lowering `threshold_id` from 0.60 to 0.55 reduced the uncertain band without
     increasing degradation on this benchmark and was initially adopted; lowering
     `threshold_new` below 0.45 (e.g. 0.35) increased speaker error and DER, so
     `threshold_new` stayed 0.45. Later native-session replay showed 0.55 collapsed two
     voices into one cluster, so the default returned to 0.60 while keeping `threshold_new`
     at 0.45 (see *Native-session cluster purity and identity repair* below);
   - raising `max_prototypes` to 16 slightly improved cluster count and boundary F1 with
     negligible DER change; `max_speakers` raised to 64 removes artificial `U` pressure
     for long meetings;
   - lowering `short_assign_floor` from 0.25 to 0.05 avoided unnecessary `U` labels and
     improved boundary F1 in the subset sweeps; a floor of 0.05 still avoids assigning
     negative-similarity islands.

4. **Validation on native d-Notetaker audio:** chunk 344 (three speakers) still produces
   exactly `S1/S2/S3` interventions at ~1.1 s / 3.6 s / 8.2 s with the tuned defaults
   (`tests/live_diarization.rs`). An earlier variant with `single_island_mint_ms=5000`
   caused the 4.14 s second speaker to sit in `U`; 3000 ms was chosen to preserve this
   case while still filtering short outliers.

5. **Native-session cluster purity and identity repair:** replaying the finalized chunks of
   the live session `notes/2027-01-01_16-33-07` through the production VAD/splitter gave
   159 speech islands; at `threshold_id=0.55` the online clusters placed 150 of them in one
   `S2` cluster. Raising `threshold_id` to `0.60` split the two dominant voices into
   separate clusters (98% nearest-enrolled-profile agreement for the dominant cluster),
   while the 6-session benchmark moved modestly against `threshold_id=0.55` with the same
   retention rules: DER 3.25% vs 3.2%, speaker accuracy 97.6% vs 97.6%, boundary F1 51.4%
   vs 53.0%, predicted clusters 4.5 vs 4.0, uncertain 21.4% vs 15% (see *Results*). The
   tradeoff is a wider uncertain band and a slightly higher cluster count, accepted to stop
   merging distinct voices.

   Identity was separately repaired. `matched_identity` previously used only a cluster's
   last ≤4 prototypes; after `MAX_PROTOTYPES=16` filled early, later evidence could never
   update the name (`S2` froze at 0.7135 < 0.75 while later islands individually scored
   0.80+). Each cluster now keeps a rolling centroid sum/count updated on every confident
   match, including after the prototype cap, and matches that normalized centroid against
   the store with `MATCH_THRESHOLD=0.60` AND `MATCH_MARGIN=0.10`. Calibration used all
   available matched STT-TTS audio with existing WAVs in sessions carrying session-summary
   corrections, applying the corrected speaker ranges recorded in
   `session-summary.svg`/`content.json` and excluding mixed/unresolved or unmapped
   corrected segments (2,814 of 2,909 clips, 26,613 s, 52 session-speaker cluster
   centroids): zero wrong top-1 labels at 98.1% coverage. The
   migrated-store centroid band remains worst self 0.9181 / best cross 0.6244, worst self
   margin 0.3464, and synthetic tone/noise controls 0.11–0.14. Identity is split into two
   per-session files keyed by `(track_id, local_label)`: `speakers.json` holds manual
   overrides written by the TUI Speakers panel (live during recording or in Review), and
   `speakers.auto.json` holds the transcript worker's automatic evidence (best approved
   match plus top-5 candidates). Resolution precedence is manual > automatic > legacy
   embedded fields > local label; new `transcript.jsonl` lines keep only the local
   `speaker` label, legacy embedded identity fields remain readable as fallback, and both
   history panes show labels only with identities listed in the right-side Speakers panel.
   A manual override pauses automatic matching/evidence updates for that label until it is
   cleared (restore auto), keeping the last automatic evidence frozen for that action.

## Results

These numbers compare the pre-tuning Baseline from the pass at `22901d5`/`1c00dec`
(parameters before the pending-pool retention rules) with a Current run using the shipped
defaults (`threshold_id=0.60`, retention rules, rolling-centroid identity) on the same
six sessions (498 turns, 111 min). The earlier `threshold_id=0.55` measurements remain
only as labeled historical columns in *Follow-up: pending-pool retention rules*.

Reproduce the current run:

```sh
cargo build --release --example diarize_bench
python3 tools/diarization/evaluate.py \
  --benchmark notes/tuning-benchmark/benchmark.json \
  --runner target/release/examples/diarize_bench \
  --outputs notes/tuning-outputs/identity-th60-fresh \
  --out notes/tuning-outputs/identity-th60-fresh-metrics.json \
  --collar-ms 250
```

### Aggregate (6 sessions, 498 turns, 111 min timeline)

| Metric | Baseline (pre-tuning) | Current (0.60, shipped defaults) |
|---|---:|---:|
| DER (after majority mapping) | 3.18% | 3.25% |
| Missed speech | 1.19% | 0.84% |
| False alarm | ~0.00% | ~0.00% |
| Speaker error | 1.98% | 2.41% |
| Speaker accuracy | 98.0% | 97.6% |
| Avg. predicted speakers (GT 3.0) | 14.5 | 4.5 |
| Avg. speaker-change boundary F1 | 40.3% | 51.4% |
| Predicted turns / GT turn | 1.23 | 1.09 |
| Uncertain interventions | 24.8% | 21.4% |
| `U` interventions | 11.2% | 0.2% |

### Per session

| Session | GT/Pred speakers | GT/Pred turns | DER base → current | Boundary F1 base → current | Uncertain base → current | `U` base → current |
|---|---|---|---|---|---|---|
| `bench_001` | 4 / 13 → 6 | 85 / 97 → 94 | 4.8% → 5.7% | 66.7% → 69.1% | 15% → 22.3% | 0% → 0% |
| `bench_002` | 3 / 17 → 4 | 102 / 133 → 110 | 2.1% → 1.2% | 23.7% → 53.8% | 47% → 20.9% | 36% → 0% |
| `bench_003` | 2 / 11 → 2 | 22 / 34 → 27 | 4.6% → 5.0% | 35.7% → 55.6% | 9% → 25.9% | 0% → 0% |
| `bench_004` | 3 / 12 → 4 | 33 / 46 → 39 | 5.5% → 6.7% | 53.7% → 62.1% | 22% → 30.8% | 0% → 0% |
| `bench_005` | 3 / 17 → 5 | 115 / 154 → 142 | 7.3% → 8.3% | 41.2% → 43.0% | 23% → 21.8% | 5% → 0% |
| `bench_006` | 3 / 17 → 6 | 141 / 150 → 129 | 1.0% → 0.7% | 20.8% → 25.0% | 17% → 17.1% | 9% → 0.8% |

### Follow-up: pending-pool retention rules

Re-measured at the restored `threshold_id=0.60` with the shipped defaults (same six
sessions, same runner and 250 ms collar) after the retention rules listed in item 3 of
*Tuning process and observations*: mint-time folding of matching candidates, roster
re-check before promotion, and progress-ranked eviction on a full pool. The 0.55 column
is the earlier retention-rules run, kept as history; the 0.60 column is the current run
reproduced above.

| Metric | 0.55 + retention rules (historical) | 0.60 + retention rules (current) |
|---|---:|---:|
| DER (after majority mapping) | 3.2% | 3.25% |
| Missed speech | 0.8% | 0.84% |
| False alarm | ~0.00% | ~0.00% |
| Speaker error | 2.4% | 2.41% |
| Speaker accuracy | 97.6% | 97.6% |
| Avg. predicted speakers (GT 3.0) | 4.0 | 4.5 |
| Avg. speaker-change boundary F1 | 53.0% | 51.4% |
| Predicted turns / GT turn | 1.07 | 1.09 |
| Uncertain interventions | 15% | 21.4% |
| `U` interventions | 0% | 0.2% |

| Session | Pred speakers (GT) 0.55 → 0.60 | Pred turns 0.55 → 0.60 | DER 0.55 → 0.60 | Boundary F1 0.55 → 0.60 |
|---|---|---|---|---|
| `bench_001` | 5 → 6 (4) | 89 → 94 | 5.5% → 5.7% | 73.5% → 69.1% |
| `bench_002` | 4 → 4 (3) | 110 → 110 | 1.2% → 1.2% | 53.8% → 53.8% |
| `bench_003` | 2 → 2 (2) | 27 → 27 | 5.0% → 5.0% | 55.6% → 55.6% |
| `bench_004` | 3 → 4 (3) | 39 → 39 | 6.7% → 6.7% | 64.3% → 62.1% |
| `bench_005` | 4 → 5 (3) | 141 → 142 | 8.3% → 8.3% | 45.6% → 43.0% |
| `bench_006` | 6 → 6 (3) | 129 → 129 | 0.7% → 0.7% | 25.0% → 25.0% |

Net effect of restoring `threshold_id=0.60`: three sessions gain one predicted cluster
(`bench_001`, `bench_004`, `bench_005`), aggregate predicted speakers rise 4.0 → 4.5
against 3.0 true, boundary F1 drops 1.6 points, and uncertain interventions rise 15% →
21.4%, while DER, speaker accuracy, and turn counts stay close. The cost is accepted to
stop merging distinct voices on native recordings. `bench_006` remains the session with
the most spurious label changes around a dominant speaker and is the one to inspect if
the retention rules are tuned further. Chunk 344 (`tests/live_diarization.rs`) still
yields exactly `S1/S2/S3`.

### Interpretation

- The tuned policy largely solves the **cluster explosion**: average predicted speakers
  dropped from 14.5 to 4.5 against 3.0 true, and `U`/uncertain fragmentation dropped
  sharply, improving speaker-change boundary F1 by ~11.1 points with DER essentially
  unchanged overall.
- The cost is a small increase in speaker error (1.98% → 2.41%) because the first short
  turn(s) of a new speaker may be assigned to an existing speaker with `uncertain`
  before a stable new cluster is confirmed. This is an explicit tradeoff for live-only
  labels without retroactive renaming.
- Remaining weaknesses: `bench_004`/`bench_005` DER increased slightly; `bench_006`
  boundary F1 remains low (~26%) because many extra label changes remain around a
  dominant speaker; clusters still number 2–6 vs 2–4 true; short backchannels and
  overlaps remain unsolved; benchmark labels are approximate and come from a different
  capture path (16 kHz mono virtual sink) than native d-Notetaker tracks.

## Next steps

1. Create a held-out benchmark split (sessions not used for parameter selection) and
   validate the tuned defaults there before further changes.
2. Add native d-Notetaker recordings with manually verified turns (including system
   output/stereo and mic tracks) to check channel-transfer and overlap effects.
3. Consider per-turn identity overrides (keyed by intervention file/turn sequence) if
   mixed cluster labels still need correcting before clustering purity improves further;
   the current speaker maps are label-keyed and one label carries one identity.
4. Continue calibration per track/channel with manual confirmation: the 0.60 threshold and
   0.10 runner-up margin were calibrated on STT-TTS matched clips and validated on the
   migrated store, but native monitor/mic channels can still shift scores.

## Findings summary

- `threshold_id=0.60`, `threshold_new=0.45`, pending-confirmation policy with
  `single_island_mint_ms=3000`, `min_new_speaker_ms=1000`,
  `min_new_speaker_islands=2`, `short_assign_floor=0.05`, `max_prototypes=16`,
  `max_speakers=64` are the current tuned defaults.
- The pending pool retains evidence deliberately: progress-ranked eviction, mint-time
  folding of matching candidates, and roster re-checking before promotion. All three are
  pinned by `diarization` unit tests; the historical 0.55 re-run showed their effect
  (4.3 → 4.0 predicted clusters, +2.0 boundary F1, flat DER), while restoring
  `threshold_id=0.60` trades some of that back (4.0 → 4.5 clusters, 53.0% → 51.4%
  boundary F1, uncertain 15% → 21.4%) to keep distinct voices separate.
- Identity uses a rolling cluster centroid with `MATCH_THRESHOLD=0.60` and
  `MATCH_MARGIN=0.10`; identity is mutable in `notes/<session>/speakers.json` (manual
  overrides) and `speakers.auto.json` (automatic evidence + candidates), and no longer
  embedded in new transcript lines.
- Raw chunks and the mandatory safety backup path are unaffected by tuning.
- Chunk 344 remains a clean 3-speaker (`S1/S2/S3`) regression check.
