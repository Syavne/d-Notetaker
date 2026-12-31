#!/usr/bin/env python3
"""Run the Rust dry-run diarizer on an anonymized benchmark and compute metrics.

Metrics are frame-based (20 ms grid) with an optional collar around ground-truth
turn boundaries, plus speaker-change boundary F1 and fragmentation counters.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

FRAME_MS = 20


def _frame_labels(turns, total_frames, label_key="speaker"):
    labels = [None] * total_frames
    uncertain = [False] * total_frames
    for turn in turns:
        start = max(0, int(math.floor(turn.get("start_ms", 0) / FRAME_MS)))
        end = min(total_frames, int(math.ceil(turn.get("end_ms", turn.get("start_ms", 0) + turn.get("duration_ms", 0)) / FRAME_MS)))
        if end <= start:
            continue
        label = turn.get(label_key)
        for idx in range(start, end):
            labels[idx] = label
            if turn.get("uncertain"):
                uncertain[idx] = True
    return labels, uncertain


def evaluate_session(entry, output, collar_ms=250):
    duration_ms = entry.get("duration_ms")
    if duration_ms is None:
        max_end = max((t["end_ms"] for t in entry["turns"]), default=0)
        duration_ms = max_end
    total_frames = max(1, int(math.ceil(duration_ms / FRAME_MS)))
    gt_labels, _ = _frame_labels(entry["turns"], total_frames)
    hyp_turns = output.get("turns", [])
    hyp_labels, hyp_uncertain = _frame_labels(hyp_turns, total_frames)

    ignore = [False] * total_frames
    collar_frames = int(math.ceil(collar_ms / FRAME_MS))
    if collar_frames > 0:
        for turn in entry["turns"]:
            for boundary_ms in (turn["start_ms"], turn["end_ms"]):
                center = int(round(boundary_ms / FRAME_MS))
                for idx in range(max(0, center - collar_frames), min(total_frames, center + collar_frames + 1)):
                    ignore[idx] = True

    scored = [i for i in range(total_frames) if not ignore[i]]
    gt_speech = 0
    hyp_speech = 0
    missed = 0
    false_alarm = 0
    overlap = 0
    uncertainty_frames = 0
    u_frames = 0
    cooccur = defaultdict(Counter)
    for idx in scored:
        gt = gt_labels[idx]
        hyp = hyp_labels[idx]
        if gt is not None:
            gt_speech += 1
        if hyp is not None:
            hyp_speech += 1
            if hyp == "U":
                u_frames += 1
            if hyp_uncertain[idx]:
                uncertainty_frames += 1
        if gt is not None and hyp is None:
            missed += 1
        elif gt is None and hyp is not None:
            false_alarm += 1
        elif gt is not None and hyp is not None:
            overlap += 1
            cooccur[hyp][gt] += 1

    mapping = {}
    for hyp, counts in cooccur.items():
        mapping[hyp] = counts.most_common(1)[0][0]
    speaker_error = 0
    for idx in scored:
        gt = gt_labels[idx]
        hyp = hyp_labels[idx]
        if gt is not None and hyp is not None and mapping.get(hyp) != gt:
            speaker_error += 1
    total_errors = missed + false_alarm + speaker_error
    der = total_errors / gt_speech if gt_speech else 0.0

    # Speaker-change boundary F1 (labels differ between consecutive turns).
    gt_boundaries = []
    for prev, cur in zip(entry["turns"], entry["turns"][1:]):
        if prev["speaker"] != cur["speaker"]:
            gt_boundaries.append((prev["end_ms"] + cur["start_ms"]) / 2.0)
    hyp_boundaries = []
    for prev, cur in zip(hyp_turns, hyp_turns[1:]):
        if prev["speaker"] != cur["speaker"]:
            p_end = prev["start_ms"] + prev["duration_ms"]
            hyp_boundaries.append((p_end + cur["start_ms"]) / 2.0)
    boundary_collar = 500.0
    matched = 0
    used = set()
    for gb in gt_boundaries:
        best = None
        best_dist = None
        for j, hb in enumerate(hyp_boundaries):
            if j in used:
                continue
            dist = abs(hb - gb)
            if dist <= boundary_collar and (best_dist is None or dist < best_dist):
                best = j
                best_dist = dist
        if best is not None:
            used.add(best)
            matched += 1
    bp = matched / len(hyp_boundaries) if hyp_boundaries else (1.0 if not gt_boundaries else 0.0)
    br = matched / len(gt_boundaries) if gt_boundaries else (1.0 if not hyp_boundaries else 0.0)
    bf1 = 2 * bp * br / (bp + br) if (bp + br) else 0.0

    uncertain_turns = sum(1 for t in hyp_turns if t.get("uncertain"))
    u_turns = sum(1 for t in hyp_turns if t.get("speaker") == "U")
    hyp_speakers = len({t["speaker"] for t in hyp_turns})
    return {
        "id": entry["id"],
        "duration_s": duration_ms / 1000.0,
        "gt_turns": len(entry["turns"]),
        "gt_speakers": len(entry["speakers"]),
        "hyp_turns": len(hyp_turns),
        "hyp_speakers": hyp_speakers,
        "uncertain_turns": uncertain_turns,
        "uncertain_pct": 100.0 * uncertain_turns / max(1, len(hyp_turns)),
        "u_turns": u_turns,
        "u_pct": 100.0 * u_turns / max(1, len(hyp_turns)),
        "der": der,
        "missed_rate": missed / gt_speech if gt_speech else 0.0,
        "false_alarm_rate": false_alarm / gt_speech if gt_speech else 0.0,
        "speaker_error_rate": speaker_error / gt_speech if gt_speech else 0.0,
        "speaker_accuracy": 1.0 - speaker_error / overlap if overlap else 0.0,
        "boundary_precision": bp,
        "boundary_recall": br,
        "boundary_f1": bf1,
        "gt_boundaries": len(gt_boundaries),
        "hyp_boundaries": len(hyp_boundaries),
        "mapped_speakers": len(mapping),
        "frames": {"gt_speech": gt_speech, "missed": missed, "false_alarm": false_alarm,
                   "overlap": overlap, "speaker_error": speaker_error,
                   "uncertain_frames": uncertainty_frames, "u_frames": u_frames,
                   "scored_frames": len(scored)},
        "config": output.get("config"),
    }


def run_runner(runner: Path, wav_path: Path, env_overrides: dict[str, str]):
    env = dict(**__import__("os").environ)
    env.update(env_overrides)
    proc = subprocess.run(
        [str(runner), str(wav_path)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"runner failed for {wav_path.name}: {proc.stderr.strip()}")
    return json.loads(proc.stdout)


def aggregate(rows):
    totals = Counter()
    for row in rows:
        for key in ("gt_turns", "gt_speakers", "hyp_turns", "uncertain_turns", "u_turns",
                    "gt_boundaries", "hyp_boundaries"):
            totals[key] += row[key]
        for key in ("gt_speech", "missed", "false_alarm", "overlap", "speaker_error",
                    "uncertain_frames", "u_frames", "scored_frames"):
            totals[key] += row["frames"][key]
        totals["duration_s"] += row["duration_s"]
    # boundary F1 micro approximation: sum matched = (bp*hypb + br*gtb)/2? recompute from per-session not stored.
    gt_speech = totals["gt_speech"]
    der = (totals["missed"] + totals["false_alarm"] + totals["speaker_error"]) / gt_speech if gt_speech else 0.0
    return {
        "sessions": len(rows),
        "duration_s": totals["duration_s"],
        "gt_turns": totals["gt_turns"],
        "gt_speakers": totals["gt_speakers"],
        "hyp_turns": totals["hyp_turns"],
        "uncertain_pct": 100.0 * totals["uncertain_turns"] / max(1, totals["hyp_turns"]),
        "u_pct": 100.0 * totals["u_turns"] / max(1, totals["hyp_turns"]),
        "der": der,
        "missed_rate": totals["missed"] / gt_speech if gt_speech else 0.0,
        "false_alarm_rate": totals["false_alarm"] / gt_speech if gt_speech else 0.0,
        "speaker_error_rate": totals["speaker_error"] / gt_speech if gt_speech else 0.0,
        "speaker_accuracy": 1.0 - totals["speaker_error"] / totals["overlap"] if totals["overlap"] else 0.0,
        "avg_boundary_f1": sum(r["boundary_f1"] for r in rows) / len(rows) if rows else 0.0,
        "avg_hyp_speakers": sum(r["hyp_speakers"] for r in rows) / len(rows) if rows else 0.0,
        "avg_gt_speakers": sum(r["gt_speakers"] for r in rows) / len(rows) if rows else 0.0,
        "avg_hyp_turns_per_gt_turn": totals["hyp_turns"] / max(1, totals["gt_turns"]),
        "frames": dict(totals),
    }


def self_test():
    root = Path(tempfile.mkdtemp(prefix="diar-eval-selftest-"))
    try:
        sr = 16000
        bench = {
            "version": 1,
            "sessions": [
                {
                    "id": "bench_001",
                    "wav": "audio/bench_001.wav",
                    "duration_ms": 6000,
                    "speakers": ["P1", "P2"],
                    "turns": [
                        {"start_ms": 0, "end_ms": 2000, "speaker": "P1"},
                        {"start_ms": 3000, "end_ms": 5000, "speaker": "P2"},
                    ],
                }
            ],
        }
        out = root / "bench"
        (out / "audio").mkdir(parents=True)
        bench_path = out / "benchmark.json"
        bench_path.write_text(json.dumps(bench))
        runner = root / "runner.py"
        runner.write_text(
            "#!/usr/bin/env python3\n"
            "import json\n"
            "print(json.dumps({'turns': ["
            "{'speaker':'A','start_ms':0,'duration_ms':2000},"
            "{'speaker':'B','start_ms':3000,'duration_ms':2000}],"
            "'config': {'test': True}}))\n"
        )
        runner.chmod(0o755)
        output = run_runner(runner, out / "audio" / "bench_001.wav", {})
        row = evaluate_session(bench["sessions"][0], output, collar_ms=250)
        assert row["der"] == 0.0, row
        assert abs(row["boundary_f1"] - 1.0) < 1e-9, row
        assert row["gt_turns"] == 2 and row["hyp_turns"] == 2
        # wrong label + missed second turn
        bad = {"turns": [{"speaker": "A", "start_ms": 0, "duration_ms": 2000},
                         {"speaker": "A", "start_ms": 3000, "duration_ms": 2000}]}
        row2 = evaluate_session(bench["sessions"][0], bad, collar_ms=250)
        assert row2["der"] > 0.2 and row2["boundary_f1"] == 0.0, row2
        print("EVALUATE_SELFTEST_OK")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=Path("notes/tuning-benchmark/benchmark.json"))
    parser.add_argument("--runner", type=Path, default=Path("target/debug/examples/diarize_bench"))
    parser.add_argument("--outputs", type=Path, default=None, help="Optional directory to save per-session JSON outputs")
    parser.add_argument("--reuse-outputs", action="store_true", help="Reuse cached JSON in --outputs instead of rerunning (use only for unchanged code/config)")
    parser.add_argument("--out", type=Path, default=None, help="Optional metrics JSON output path")
    parser.add_argument("--collar-ms", type=int, default=250)
    parser.add_argument("--env", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--sessions", default="", help="Comma-separated benchmark session ids")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    benchmark = json.loads(args.benchmark.read_text())
    base = args.benchmark.parent
    env_overrides = {}
    for item in args.env:
        key, sep, value = item.partition("=")
        if not sep:
            parser.error(f"--env expects KEY=VALUE, got {item!r}")
        env_overrides[key] = value
    selected = None
    if args.sessions.strip():
        selected = {s.strip() for s in args.sessions.split(",") if s.strip()}
    rows = []
    for entry in benchmark["sessions"]:
        if selected is not None and entry["id"] not in selected:
            continue
        wav = base / entry["wav"]
        if args.outputs:
            args.outputs.mkdir(parents=True, exist_ok=True)
            cache = args.outputs / f"{entry['id']}.json"
            if args.reuse_outputs and cache.exists():
                output = json.loads(cache.read_text())
            else:
                output = run_runner(args.runner, wav, env_overrides)
                cache.write_text(json.dumps(output, indent=2) + "\n")
        else:
            output = run_runner(args.runner, wav, env_overrides)
        row = evaluate_session(entry, output, args.collar_ms)
        rows.append(row)
        print(
            f"{row['id']}: dur={row['duration_s']:.0f}s gt_turns={row['gt_turns']} "
            f"hyp_turns={row['hyp_turns']} gt_spk={row['gt_speakers']} hyp_spk={row['hyp_speakers']} "
            f"DER={row['der']*100:.1f}% miss={row['missed_rate']*100:.1f}% "
            f"fa={row['false_alarm_rate']*100:.1f}% spk_err={row['speaker_error_rate']*100:.1f}% "
            f"spk_acc={row['speaker_accuracy']*100:.1f}% bF1={row['boundary_f1']*100:.1f}% "
            f"unc={row['uncertain_pct']:.0f}% U={row['u_pct']:.0f}%"
        )
    agg = aggregate(rows)
    result = {"collar_ms": args.collar_ms, "env": env_overrides, "aggregate": agg, "sessions": rows}
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"AGG sessions={agg['sessions']} dur={agg['duration_s']:.0f}s "
        f"DER={agg['der']*100:.1f}% miss={agg['missed_rate']*100:.1f}% "
        f"fa={agg['false_alarm_rate']*100:.1f}% spk_err={agg['speaker_error_rate']*100:.1f}% "
        f"spk_acc={agg['speaker_accuracy']*100:.1f}% avg_bF1={agg['avg_boundary_f1']*100:.1f}% "
        f"turns/gt={agg['avg_hyp_turns_per_gt_turn']:.2f} "
        f"spk={agg['avg_hyp_speakers']:.1f}/{agg['avg_gt_speakers']:.1f} "
        f"unc={agg['uncertain_pct']:.0f}% U={agg['u_pct']:.0f}%"
    )


if __name__ == "__main__":
    main()
