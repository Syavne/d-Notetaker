#!/usr/bin/env python3
"""Compare diarization `PAD_MS` candidates measured by evaluate.py.

The boundary metric cannot prove that padding improves recognition: the harness scores
speaker-change boundaries with a fixed 500 ms collar and DER with a +/-250 ms collar, and
for any inter-turn gap >= 2*pad the trailing and leading pads are equal, so the predicted
boundary midpoint does not move at all. This summarizer therefore applies an explicit
guardrail rule instead of reading the sweep as a quality proof:

    keep the incumbent pad unless a candidate has a strictly higher boundary F1, a DER no
    worse than incumbent + 0.005 absolute, and an under-floor clip share no worse than the
    incumbent. Ties keep the incumbent (the lowest pad listed first).

Reads `<metrics-dir>/<prefix>-<pad>-metrics.json` (written by evaluate.py --out) plus the
matching per-session outputs in `<metrics-dir>/<prefix>-<pad>/*.json` (written by evaluate.py
--outputs), from which the share of turns shorter than --clip-floor-ms is measured. It exits
non-zero when a metrics file is missing, when its recorded `env` pad disagrees with its file
name, or when a requested pad has no outputs - so an incomplete sweep can never look like a
decision. Prints one line per pad and then:

    PAD_SWEEP best_pad_ms=<n> boundary_f1=<f> der=<d> under_500_share=<f>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DER_TOLERANCE = 0.005


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics-dir", required=True, type=Path)
    parser.add_argument("--pads", required=True, help="comma-separated pad values in ms; the first is the incumbent")
    parser.add_argument("--prefix", default="pad-sweep", help="metrics/output name prefix")
    parser.add_argument("--clip-floor-ms", type=int, default=500, help="the language-ID floor this guards")
    parser.add_argument("--env-key", default="DIAR_PAD_MS")
    return parser.parse_args()


def load_metrics(path: Path, pad: int, env_key: str, prefix: str) -> dict:
    if not path.is_file():
        raise SystemExit(f"{path}: missing metrics file for pad {pad} (run evaluate.py --env {env_key}={pad} --out ...)")
    with path.open() as handle:
        metrics = json.load(handle)
    recorded = (metrics.get("env") or {}).get(env_key)
    if recorded is None:
        raise SystemExit(f"{path}: metrics recorded no {env_key}; it was not a {env_key} sweep")
    if str(recorded) != str(pad):
        raise SystemExit(f"{path}: metrics {env_key}={recorded} disagrees with the pad in its file name")
    return metrics


def under_floor_share(outputs_dir: Path, floor_ms: int, pad: int) -> tuple[float, int]:
    if not outputs_dir.is_dir():
        raise SystemExit(f"{outputs_dir}: missing per-session outputs for pad {pad} (run evaluate.py --outputs ...)")
    files = sorted(outputs_dir.glob("*.json"))
    if not files:
        raise SystemExit(f"{outputs_dir}: no per-session outputs for pad {pad}")
    short = 0
    total = 0
    for path in files:
        with path.open() as handle:
            payload = json.load(handle)
        for turn in payload.get("turns", []):
            total += 1
            if turn.get("duration_ms", 0) < floor_ms:
                short += 1
    if total == 0:
        raise SystemExit(f"{outputs_dir}: zero turns for pad {pad}, cannot measure the clip share")
    return short / total, total


def main() -> int:
    args = parse_args()
    pads = []
    for raw in args.pads.split(","):
        raw = raw.strip()
        if not raw:
            continue
        try:
            pads.append(int(raw))
        except ValueError:
            raise SystemExit(f"--pads wants integers, got {raw!r}")
    if len(pads) < 2:
        raise SystemExit("--pads needs at least an incumbent and one candidate")

    rows = []
    for pad in pads:
        metrics_path = args.metrics_dir / f"{args.prefix}-{pad}-metrics.json"
        metrics = load_metrics(metrics_path, pad, args.env_key, args.prefix)
        aggregate = metrics.get("aggregate") or {}
        if (
            "der" not in aggregate
            or "avg_boundary_f1" not in aggregate
            or "sessions" not in aggregate
            or "duration_s" not in aggregate
        ):
            raise SystemExit(
                f"{metrics_path}: metrics carry no aggregate der/avg_boundary_f1/sessions/duration_s"
            )
        share, turns = under_floor_share(
            args.metrics_dir / f"{args.prefix}-{pad}", args.clip_floor_ms, pad
        )
        rows.append(
            {
                "pad_ms": pad,
                "boundary_f1": float(aggregate["avg_boundary_f1"]),
                "der": float(aggregate["der"]),
                "under_floor_share": share,
                "turns": turns,
                "sessions": aggregate.get("sessions"),
                "audio_s": aggregate.get("duration_s"),
            }
        )

    floor_label = args.clip_floor_ms
    for row in rows:
        print(
            f"pad {row['pad_ms']:>4} ms  sessions={row['sessions']}  audio_s={row['audio_s']:.1f}  "
            f"turns={row['turns']}  boundary_f1={row['boundary_f1']:.4f}  der={row['der']:.4f}  "
            f"under_{floor_label}_share={row['under_floor_share']:.4f}"
        )

    incumbent = rows[0]
    best = incumbent
    for row in rows[1:]:
        # The tolerances anchor on the incumbent, never on a candidate that already won,
        # and F1 must strictly beat the current best so an exact tie keeps the incumbent.
        better_f1 = row["boundary_f1"] > incumbent["boundary_f1"]
        der_ok = row["der"] <= incumbent["der"] + DER_TOLERANCE
        floor_ok = row["under_floor_share"] <= incumbent["under_floor_share"]
        reasons = []
        if not better_f1:
            reasons.append(f"boundary F1 {row['boundary_f1']:.4f} not strictly above incumbent {incumbent['boundary_f1']:.4f}")
        if not der_ok:
            reasons.append(f"DER {row['der']:.4f} more than {DER_TOLERANCE} above incumbent")
        if not floor_ok:
            reasons.append(f"under-{floor_label} share {row['under_floor_share']:.4f} worse than incumbent")
        if reasons:
            print(f"  rule: keep {best['pad_ms']} ms, {row['pad_ms']} ms rejected: {'; '.join(reasons)}")
        else:
            print(
                f"  rule: {row['pad_ms']} ms replaces {best['pad_ms']} ms "
                f"(strictly higher boundary F1, DER within {DER_TOLERANCE} of incumbent, "
                f"under-{floor_label} share not worse)"
            )
            best = row
    print(
        f"PAD_SWEEP best_pad_ms={best['pad_ms']} boundary_f1={best['boundary_f1']:.4f} "
        f"der={best['der']:.4f} under_{floor_label}_share={best['under_floor_share']:.4f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
