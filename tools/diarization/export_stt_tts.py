#!/usr/bin/env python3
"""Build an anonymized diarization tuning benchmark from STT-TTS sessions.

Only matched, existing utterance WAVs are used. Speaker names and session IDs are
replaced by per-benchmark aliases; transcript text is never copied to the output.
Timestamps are approximated from the transcript record timestamp minus transcribe_s,
with gaps clamped to max_gap_ms so sessions stay compact for tuning.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import wave
from datetime import datetime
from pathlib import Path

DEFAULT_STT_ROOT = Path.home() / "Repositories" / "STT-TTS"


def _resolve_audio(stt_root: Path, raw_path: str) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    candidates = [stt_root / path, Path.cwd() / path]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _read_wav(path: Path) -> tuple[bytes, int]:
    with wave.open(str(path), "rb") as wav:
        if wav.getnchannels() != 1 or wav.getsampwidth() != 2 or wav.getframerate() != 16000:
            raise ValueError(
                f"unsupported WAV format in {path.name}: "
                f"{wav.getnchannels()}ch/{wav.getsampwidth() * 8}bit/{wav.getframerate()}Hz"
            )
        frames = wav.readframes(wav.getnframes())
        rate = wav.getframerate()
    return frames, rate


def _matched_records(stt_root: Path, session_dir: Path, min_duration_s: float):
    jsonl = session_dir / "transcripts.jsonl"
    if not jsonl.exists():
        return [], {"missing_audio": 0, "non_matched": 0, "short": 0, "bad": 0}
    records = []
    skipped = {"missing_audio": 0, "non_matched": 0, "short": 0, "bad": 0}
    for order, line in enumerate(jsonl.read_text().splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            skipped["bad"] += 1
            continue
        if rec.get("speaker_status") != "matched":
            skipped["non_matched"] += 1
            continue
        speaker_id = rec.get("speaker_id")
        audio = rec.get("audio")
        duration = rec.get("duration_s")
        ts = rec.get("ts")
        if not speaker_id or not audio or ts is None:
            skipped["non_matched"] += 1
            continue
        audio_path = _resolve_audio(stt_root, audio)
        if not audio_path.exists():
            skipped["missing_audio"] += 1
            continue
        try:
            pcm, rate = _read_wav(audio_path)
            emit = datetime.fromisoformat(ts).timestamp()
            actual_s = len(pcm) / (2.0 * rate)
            if actual_s < min_duration_s:
                skipped["short"] += 1
                continue
            transcribe_s = float(rec.get("transcribe_s") or 0.0)
            inferred_start = emit - transcribe_s - actual_s
        except Exception:
            skipped["bad"] += 1
            continue
        records.append(
            {
                "order": order,
                "speaker_id": str(speaker_id),
                "pcm": pcm,
                "rate": rate,
                "start": inferred_start,
                "duration": actual_s,
            }
        )
    records.sort(key=lambda r: (r["start"], r["order"]))
    return records, skipped


def export_session(stt_root: Path, session_dir: Path, out_audio: Path, out_id: str, max_gap_ms: int, min_duration_s: float):
    records, skipped = _matched_records(stt_root, session_dir, min_duration_s)
    if not records:
        return None
    speaker_alias = {}
    for rec in records:
        key = rec["speaker_id"]
        if key not in speaker_alias:
            speaker_alias[key] = f"P{len(speaker_alias) + 1}"
    sr = 16000
    anchor = records[0]["start"]
    max_gap_s = max_gap_ms / 1000.0
    pcm = bytearray()
    turns = []
    for rec in records:
        desired_s = max(0.0, rec["start"] - anchor)
        gap_s = min(max(0.0, desired_s - len(pcm) / (2.0 * sr)), max_gap_s)
        gap_samples = int(round(gap_s * sr))
        if gap_samples > 0:
            pcm.extend(b"\x00\x00" * gap_samples)
        start_sample = len(pcm) // 2
        pcm.extend(rec["pcm"])
        end_sample = len(pcm) // 2
        turns.append(
            {
                "start_ms": int(round(start_sample * 1000 / sr)),
                "end_ms": int(round(end_sample * 1000 / sr)),
                "speaker": speaker_alias[rec["speaker_id"]],
            }
        )
    out_audio.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_audio), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sr)
        wav.writeframes(bytes(pcm))
    return {
        "id": out_id,
        "wav": f"audio/{out_audio.name}",
        "duration_ms": int(round(len(pcm) / 2 * 1000 / sr)),
        "speakers": sorted(speaker_alias.values()),
        "turns": turns,
        "skipped": skipped,
    }


def build_benchmark(stt_root: Path, out_dir: Path, sessions: list[str], max_gap_ms: int, min_duration_s: float):
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    entries = []
    skipped_sessions = []
    for session_name in sessions:
        session_dir = stt_root / "transcripts" / session_name
        out_id = f"bench_{len(entries) + 1:03d}"
        out_audio = out_dir / "audio" / f"{out_id}.wav"
        entry = export_session(stt_root, session_dir, out_audio, out_id, max_gap_ms, min_duration_s)
        if entry is None or len(entry["turns"]) < 2:
            skipped_sessions.append(session_name)
            if out_audio.exists():
                out_audio.unlink()
            continue
        entries.append(entry)
    manifest = {
        "version": 1,
        "description": "Anonymized STT-TTS matched-speaker benchmark (labels local per session; text omitted)",
        "max_gap_ms": max_gap_ms,
        "min_duration_s": min_duration_s,
        "sessions": entries,
    }
    (out_dir / "benchmark.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest, skipped_sessions


def self_test() -> None:
    root = Path(tempfile.mkdtemp(prefix="diar-export-selftest-"))
    try:
        stt = root / "stt"
        sess = stt / "transcripts" / "secret-session-id"
        audio = sess / "audio"
        audio.mkdir(parents=True)
        sr = 16000

        def write_wav(name: str, samples: int) -> None:
            with wave.open(str(audio / name), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(sr)
                w.writeframes(b"\x01\x00" * samples)

        write_wav("a.wav", sr)       # 1.0 s
        write_wav("b.wav", 2 * sr)   # 2.0 s
        write_wav("c.wav", sr)       # skipped status
        records = [
            {"ts": "2026-01-01T10:00:01.000000", "transcribe_s": 0.1, "duration_s": 1.0,
             "speaker_status": "matched", "speaker_id": "alice", "speaker": "Alice",
             "audio": "transcripts/secret-session-id/audio/a.wav", "text": "secret words"},
            {"ts": "2026-01-01T10:00:10.000000", "transcribe_s": 0.2, "duration_s": 2.0,
             "speaker_status": "matched", "speaker_id": "bob", "speaker": "Bob",
             "audio": "transcripts/secret-session-id/audio/b.wav", "text": "more secret"},
            {"ts": "2026-01-01T10:00:07.000000", "transcribe_s": 0.1, "duration_s": 1.0,
             "speaker_status": "uncertain", "speaker_id": "bob", "speaker": "Bob?",
             "audio": "transcripts/secret-session-id/audio/c.wav", "text": "skip me"},
        ]
        (sess / "transcripts.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n")
        out = root / "bench"
        manifest, _ = build_benchmark(stt, out, ["secret-session-id"], 2000, 0.3)
        assert len(manifest["sessions"]) == 1
        entry = manifest["sessions"][0]
        assert entry["id"] == "bench_001"
        assert entry["speakers"] == ["P1", "P2"]
        assert len(entry["turns"]) == 2
        text = (out / "benchmark.json").read_text()
        for forbidden in ("Alice", "Bob", "alice", "bob", "secret-session-id", "secret words"):
            assert forbidden not in text, forbidden
        with wave.open(str(out / entry["wav"]), "rb") as w:
            assert w.getnframes() == int(entry["duration_ms"] * sr / 1000)
        assert entry["turns"][0]["start_ms"] == 0
        assert entry["turns"][0]["end_ms"] == 1000
        assert entry["turns"][1]["start_ms"] == 3000  # 1 s first turn + capped 2 s gap
        print("EXPORT_SELFTEST_OK")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stt-root", type=Path, default=DEFAULT_STT_ROOT)
    parser.add_argument("--out", type=Path, default=Path("notes/tuning-benchmark"))
    parser.add_argument("--sessions", default="", help="Comma-separated STT-TTS session directory names")
    parser.add_argument("--max-gap-ms", type=int, default=2000)
    parser.add_argument("--min-duration-s", type=float, default=0.3)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.sessions.strip():
        sessions = [s.strip() for s in args.sessions.split(",") if s.strip()]
    else:
        sessions = sorted(
            p.name
            for p in (args.stt_root / "transcripts").iterdir()
            if p.is_dir() and (p / "transcripts.jsonl").exists()
        )
    manifest, skipped = build_benchmark(
        args.stt_root, args.out, sessions, args.max_gap_ms, args.min_duration_s
    )
    turns = sum(len(s["turns"]) for s in manifest["sessions"])
    duration_s = sum(s["duration_ms"] for s in manifest["sessions"]) / 1000.0
    print(
        f"exported sessions={len(manifest['sessions'])} skipped_sessions={len(skipped)} "
        f"turns={turns} timeline_s={duration_s:.1f} out={args.out}"
    )
    for entry in manifest["sessions"]:
        print(
            f"  {entry['id']} turns={len(entry['turns'])} speakers={len(entry['speakers'])} "
            f"duration_s={entry['duration_ms']/1000.0:.1f}"
        )


if __name__ == "__main__":
    main()
