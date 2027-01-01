//! Offline ASR benchmark for one recorded session: how fast the pinned recogniser really
//! runs on real intervention audio, and how much of a queue it can drain inside the fixed
//! stop budget. No microphone and no playback: it only reads the session's own WAVs.
//!
//! ```sh
//! cargo run --release --example transcript_bench -- \
//!   --session notes/simulation-live/2026-12-31_15-37-28 --turns 48 --strata
//! ```
//!
//! Every turn is measured on the production path (`real_transcriber` factory plus
//! `transcribe::transcribe_file`: WAV read, 16 kHz mono conversion, language ID and ASR
//! with the pinned thread counts), so the numbers describe the shipped pipeline rather
//! than a synthetic inner loop. One unmeasured warm-up turn (the earliest finalized
//! intervention in the session) runs before any timing, so first-touch page faults and
//! lazy native initialization are not attributed to a turn.
//!
//! The stop-drain simulation follows `transcript::run_worker` exactly: the first turn
//! received after the queue closes is processed free because the deadline is set after it,
//! each later turn is processed whole and the deadline is checked after it, so the drain
//! can end on one turn that crosses the budget. Turn wall times come from this run, so the
//! simulation is only as good as the machine it ran on (single session, idle machine).

use anyhow::{Context, Result, bail};
use d_notetaker::session::SessionManifest;
use d_notetaker::transcribe;
use d_notetaker::transcribe::{ASR_N_THREADS, LANGID_N_THREADS, ModelOverrides};
use d_notetaker::transcript::{
  TRANSCRIPT_QUEUE_MESSAGES, TRANSCRIPT_QUEUE_TARGET_BYTES, TRANSCRIPT_SHUTDOWN_BUDGET,
  real_transcriber,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// A turn this short is below the language-ID model's floor, so it is the stratum the
/// diarizer's 300 ms minimum turn and the 500 ms padding rule both care about.
const SHORT_CLIP_MS: u64 = 500;

struct Args {
  session: PathBuf,
  turns: usize,
  strata: bool,
  models: PathBuf,
  budget: Duration,
}

fn next_value(args: &mut std::iter::Skip<std::env::Args>, flag: &str) -> Result<String> {
  args.next().with_context(|| format!("{flag} needs a value"))
}

fn parse_args() -> Result<Args> {
  let mut session: Option<PathBuf> = None;
  let mut turns = 48usize;
  let mut strata = false;
  let mut models = PathBuf::from("models");
  let mut budget_ms = TRANSCRIPT_SHUTDOWN_BUDGET.as_millis() as u64;
  let mut args = std::env::args().skip(1);
  while let Some(flag) = args.next() {
    match flag.as_str() {
      "--session" => session = Some(PathBuf::from(next_value(&mut args, "--session")?)),
      "--turns" => {
        let value = next_value(&mut args, "--turns")?;
        turns = value
          .parse()
          .with_context(|| format!("--turns wants a positive integer, got {value}"))?;
      }
      "--models" => models = PathBuf::from(next_value(&mut args, "--models")?),
      "--budget-ms" => {
        let value = next_value(&mut args, "--budget-ms")?;
        budget_ms = value
          .parse()
          .with_context(|| format!("--budget-ms wants a non-negative integer, got {value}"))?;
      }
      "--strata" => strata = true,
      "--help" | "-h" => {
        println!(
          "usage: transcript_bench --session <session-dir> [--turns N] [--strata] \
           [--models <dir>] [--budget-ms N]"
        );
        std::process::exit(0);
      }
      other => bail!("unknown argument: {other}"),
    }
  }
  let session = session.context("--session <session-dir> is required")?;
  if turns == 0 {
    bail!("--turns must be at least 1");
  }
  Ok(Args {
    session,
    turns,
    strata,
    models,
    budget: Duration::from_millis(budget_ms),
  })
}

#[derive(Clone, Debug)]
struct Turn {
  file: String,
  path: PathBuf,
  start_ms: u64,
  duration_ms: u64,
  data_bytes: u64,
}

#[derive(Clone, Debug)]
struct Sample {
  audio_s: f64,
  wall_s: f64,
  data_bytes: u64,
  rtf: f64,
}

fn read_turns(session: &Path) -> Result<Vec<Turn>> {
  let path = session.join("manifest.json");
  let text = fs::read_to_string(&path).with_context(|| format!("read {}", path.display()))?;
  let manifest: SessionManifest =
    serde_json::from_str(&text).with_context(|| format!("parse {}", path.display()))?;
  let mut turns = Vec::new();
  for track in &manifest.tracks {
    for item in &track.interventions {
      let Some(duration_ms) = item.duration_ms else {
        continue;
      };
      if !item.finalized || item.data_bytes == 0 {
        continue;
      }
      let path = session.join(&item.file);
      if !path.is_file() {
        continue;
      }
      turns.push(Turn {
        file: item.file.clone(),
        path,
        start_ms: item.start_ms,
        duration_ms,
        data_bytes: item.data_bytes,
      });
    }
  }
  if turns.is_empty() {
    bail!(
      "no finalized interventions with a duration in {}",
      path.display()
    );
  }
  turns.sort_by_key(|turn| (turn.start_ms, turn.file.clone()));
  Ok(turns)
}

/// Deterministic sample: every clip under [`SHORT_CLIP_MS`] first (truncated in `start_ms`
/// order when the request is smaller than that set), then the remaining slots filled
/// round-robin across the shortest third, the middle third walked outward from the median,
/// and the longest third of the rest. Execution order is always `start_ms`, which is the
/// order a live queue would have delivered the turns in.
fn select(all: &[Turn], n: usize) -> Vec<Turn> {
  let mut chosen: Vec<Turn> = all
    .iter()
    .filter(|turn| turn.duration_ms < SHORT_CLIP_MS)
    .take(n)
    .cloned()
    .collect();
  let fill = n.saturating_sub(chosen.len());
  if fill > 0 {
    let mut rest: Vec<Turn> = all
      .iter()
      .filter(|turn| turn.duration_ms >= SHORT_CLIP_MS)
      .cloned()
      .collect();
    rest.sort_by(|a, b| {
      a.duration_ms
        .cmp(&b.duration_ms)
        .then(a.start_ms.cmp(&b.start_ms))
    });
    let len = rest.len();
    let low_end = len / 3;
    let mid_end = 2 * len / 3;
    let median = (low_end + mid_end) / 2;
    let low: Vec<usize> = (0..low_end).collect();
    let mut middle: Vec<usize> = (low_end..mid_end).collect();
    middle.sort_by_key(|index| (*index as i64 - median as i64).abs());
    let high: Vec<usize> = (mid_end..len).rev().collect();
    let strata = [low, middle, high];
    let mut taken = [0usize; 3];
    let mut total = 0usize;
    let mut round = 0usize;
    while chosen.len() < n && total < len {
      let slot = round % 3;
      round += 1;
      if taken[slot] < strata[slot].len() {
        chosen.push(rest[strata[slot][taken[slot]]].clone());
        taken[slot] += 1;
        total += 1;
      }
    }
  }
  chosen.sort_by_key(|turn| (turn.start_ms, turn.file.clone()));
  chosen
}

/// `run_worker`'s shutdown accounting: the first turn received after close is processed
/// free (the deadline is armed after it), every later turn is processed whole and the
/// deadline is checked after it.
struct Drain {
  backlog_turns: usize,
  backlog_audio_s: f64,
  backlog_bytes: u64,
  drained: usize,
  dropped: usize,
  drained_audio_s: f64,
  stop_wall_s: f64,
}

fn simulate_drain(backlog: &[Sample], budget: Duration) -> Drain {
  let budget_s = budget.as_secs_f64();
  let mut elapsed = 0.0f64;
  let mut deadline = f64::INFINITY;
  let mut drained = 0usize;
  let mut drained_audio = 0.0f64;
  for (index, sample) in backlog.iter().enumerate() {
    elapsed += sample.wall_s;
    drained += 1;
    drained_audio += sample.audio_s;
    if index == 0 {
      deadline = elapsed + budget_s;
    } else if elapsed > deadline {
      break;
    }
  }
  assert!(
    drained <= backlog.len(),
    "drained turns cannot exceed the backlog"
  );
  if drained < backlog.len() {
    assert!(
      elapsed > deadline,
      "turns may be left undrained only after the budget expires"
    );
  }
  assert!(
    drained_audio <= backlog.iter().map(|sample| sample.audio_s).sum::<f64>() + 1e-9,
    "drained audio cannot exceed the backlog"
  );
  Drain {
    backlog_turns: backlog.len(),
    backlog_audio_s: backlog.iter().map(|sample| sample.audio_s).sum(),
    backlog_bytes: backlog.iter().map(|sample| sample.data_bytes).sum(),
    drained,
    dropped: backlog.len() - drained,
    drained_audio_s: drained_audio,
    stop_wall_s: elapsed,
  }
}

/// Production admission (`TranscriptQueue::reserve` + `try_send`): a turn is refused once
/// the queue is non-empty and `queued + bytes > target`, while an empty queue always
/// admits one turn (so a single turn larger than the target is admitted alone);
/// `TranscriptQueue::publish` also rejects the next turn once `TRANSCRIPT_QUEUE_MESSAGES`
/// are queued. So the largest backlog is bounded by `max(target, largest single turn)`
/// bytes and never more than `TRANSCRIPT_QUEUE_MESSAGES` turns. Built by feeding the
/// measured sample cyclically in queue order and skipping turns admission would reject,
/// so the bound is one the real queue can actually hold. Whichever limit binds first is
/// reported, because small turns make the valve bind and long turns make the bytes bind.
fn worst_case_backlog(samples: &[Sample]) -> (Vec<Sample>, &'static str) {
  let mut backlog: Vec<Sample> = Vec::new();
  let mut bytes = 0u64;
  let mut cursor = 0usize;
  let mut skipped = 0usize;
  let mut bound = "measured-sample";
  while !samples.is_empty() {
    if backlog.len() >= TRANSCRIPT_QUEUE_MESSAGES {
      bound = "message-valve";
      break;
    }
    let sample = &samples[cursor % samples.len()];
    cursor += 1;
    if bytes > 0 && bytes.saturating_add(sample.data_bytes) > TRANSCRIPT_QUEUE_TARGET_BYTES {
      skipped += 1;
      if skipped >= samples.len() {
        bound = "byte-target";
        break;
      }
      continue;
    }
    backlog.push(sample.clone());
    bytes += sample.data_bytes;
    skipped = 0;
  }
  (backlog, bound)
}

fn percentile(sorted: &[f64], fraction: f64) -> f64 {
  if sorted.is_empty() {
    return 0.0;
  }
  let rank = (fraction * sorted.len() as f64).ceil() as usize;
  sorted[rank.clamp(1, sorted.len()) - 1]
}

fn cpu_model() -> String {
  fs::read_to_string("/proc/cpuinfo")
    .ok()
    .and_then(|text| {
      text.lines().find_map(|line| {
        let (name, value) = line.split_once(':')?;
        (name.trim() == "model name").then(|| value.trim().to_string())
      })
    })
    .unwrap_or_else(|| "unknown cpu".to_string())
}

fn report_strata(samples: &[Sample]) {
  const BUCKETS: [(&str, u64); 7] = [
    ("<0.5s", 500),
    ("0.5-1s", 1_000),
    ("1-2s", 2_000),
    ("2-5s", 5_000),
    ("5-10s", 10_000),
    ("10-30s", 30_000),
    ("30s+", u64::MAX),
  ];
  println!("duration strata (ms = audio length of the saved intervention)");
  let mut lower = 0u64;
  for (label, upper) in BUCKETS {
    let in_bucket: Vec<&Sample> = samples
      .iter()
      .filter(|sample| {
        let ms = (sample.audio_s * 1_000.0) as u64;
        ms >= lower && ms < upper
      })
      .collect();
    if !in_bucket.is_empty() {
      let audio: f64 = in_bucket.iter().map(|sample| sample.audio_s).sum();
      let wall: f64 = in_bucket.iter().map(|sample| sample.wall_s).sum();
      println!(
        "  {label:>7}  turns={:>3}  audio_s={:>7.2}  wall_s={:>7.2}  agg_rtf={:.4}",
        in_bucket.len(),
        audio,
        wall,
        wall / audio.max(1e-9)
      );
    }
    lower = upper;
  }
}

fn main() -> Result<()> {
  let args = parse_args()?;
  let all = read_turns(&args.session)?;
  let chosen = select(&all, args.turns);
  let short_total = all
    .iter()
    .filter(|turn| turn.duration_ms < SHORT_CLIP_MS)
    .count();
  println!(
    "session {} finalized_interventions={} audio_s={:.1} selected={} (clips<{}ms={} all included: {})",
    args.session.display(),
    all.len(),
    all.iter().map(|turn| turn.duration_ms as f64).sum::<f64>() / 1_000.0,
    chosen.len(),
    SHORT_CLIP_MS,
    short_total,
    short_total <= chosen.len()
  );
  println!(
    "hardware cpu={} logical_cpus={} asr_threads={} langid_threads={}",
    cpu_model(),
    std::thread::available_parallelism()
      .map(|count| count.get())
      .unwrap_or(0),
    ASR_N_THREADS,
    LANGID_N_THREADS
  );
  let mut transcriber = real_transcriber(&args.models, &ModelOverrides::from_env())
    .context("load the pinned ASR + language-ID models")?;

  // One unmeasured warm-up turn: the earliest finalized intervention in the session.
  let warm_up = &all[0];
  let warmed = transcribe::transcribe_file(transcriber.as_mut(), &warm_up.path)
    .with_context(|| format!("warm-up turn {}", warm_up.file))?;
  println!(
    "warm-up (unmeasured) file={} audio_s={:.3} chars={}",
    warm_up.file,
    warm_up.duration_ms as f64 / 1_000.0,
    warmed.text.chars().count()
  );

  // The sample itself has to be the one this harness claims to draw, and the timeline order
  // is what a live queue would have delivered, so both are asserted before any timing.
  assert_eq!(
    chosen.len(),
    args.turns.min(all.len()),
    "selection did not fill the requested number of turns"
  );
  let short_in_sample = chosen
    .iter()
    .filter(|turn| turn.duration_ms < SHORT_CLIP_MS)
    .count();
  assert_eq!(
    short_in_sample,
    short_total.min(args.turns),
    "every clip under {} ms must be in the sample (or as many as the request allows)",
    SHORT_CLIP_MS
  );
  assert!(
    chosen
      .windows(2)
      .all(|pair| pair[0].start_ms <= pair[1].start_ms),
    "turns must run in timeline order"
  );
  let mut samples: Vec<Sample> = Vec::with_capacity(chosen.len());
  for turn in &chosen {
    let started = Instant::now();
    let result = transcribe::transcribe_file(transcriber.as_mut(), &turn.path)
      .with_context(|| format!("transcribe {}", turn.file))?;
    let wall_s = started.elapsed().as_secs_f64();
    let audio_s = turn.duration_ms as f64 / 1_000.0;
    let sample = Sample {
      audio_s,
      wall_s,
      data_bytes: turn.data_bytes,
      rtf: wall_s / audio_s.max(1e-9),
    };
    println!(
      "turn start_ms={:>10} audio_s={:>7.3} wall_s={:>7.3} rtf={:>7.4} bytes={:>8} chars={:>4} {}",
      turn.start_ms,
      sample.audio_s,
      sample.wall_s,
      sample.rtf,
      turn.data_bytes,
      result.text.chars().count(),
      turn.file.rsplit('/').next().unwrap_or(&turn.file)
    );
    samples.push(sample);
  }

  assert_eq!(
    samples.len(),
    chosen.len(),
    "every selected turn was measured"
  );
  assert!(
    samples
      .iter()
      .all(|sample| sample.wall_s > 0.0 && sample.wall_s.is_finite() && sample.audio_s > 0.0),
    "a measured turn must be positive and finite"
  );
  let mut rtfs: Vec<f64> = samples.iter().map(|sample| sample.rtf).collect();
  rtfs.sort_by(f64::total_cmp);
  let audio_total: f64 = samples.iter().map(|sample| sample.audio_s).sum();
  let wall_total: f64 = samples.iter().map(|sample| sample.wall_s).sum();
  println!(
    "REALTIME_FACTOR_AGGREGATE={:.4} (asr wall-seconds per audio-second over {:.2} s of audio)",
    wall_total / audio_total.max(1e-9),
    audio_total
  );
  println!(
    "realtime factor p50={:.4} p95={:.4} min={:.4} max={:.4} over {} measured turns",
    percentile(&rtfs, 0.5),
    percentile(&rtfs, 0.95),
    rtfs[0],
    rtfs[rtfs.len() - 1],
    samples.len()
  );
  if args.strata {
    report_strata(&samples);
  }

  // Whole-sample drain time is what the fixed budget rule compares against: the first
  // measured turn is free, the rest must fit inside the budget.
  let whole_sample_wall_s = wall_total;
  let sampled_required_budget_s = (wall_total - samples[0].wall_s).max(0.0);
  println!(
    "sampled backlog whole_drain_wall_s={whole_sample_wall_s:.2} required_budget_s={sampled_required_budget_s:.2}"
  );

  let sampled = simulate_drain(&samples, args.budget);
  println!(
    "drain budget={}s scenario=sampled backlog_turns={} backlog_audio_s={:.2} drained={} dropped={} drained_audio_s={:.2} stop_wall_s={:.2}",
    args.budget.as_secs(),
    sampled.backlog_turns,
    sampled.backlog_audio_s,
    sampled.drained,
    sampled.dropped,
    sampled.drained_audio_s,
    sampled.stop_wall_s
  );
  let largest = samples
    .iter()
    .map(|sample| sample.data_bytes)
    .max()
    .unwrap_or(0);
  let (worst_backlog, worst_bound) = worst_case_backlog(&samples);
  assert!(
    worst_backlog.len() <= TRANSCRIPT_QUEUE_MESSAGES,
    "the simulated backlog exceeds the queue's message valve"
  );
  assert!(
    worst_backlog
      .iter()
      .map(|sample| sample.data_bytes)
      .sum::<u64>()
      <= TRANSCRIPT_QUEUE_TARGET_BYTES.max(largest),
    "the simulated backlog exceeds the byte target without a single larger turn"
  );
  let worst = simulate_drain(&worst_backlog, args.budget);
  println!(
    "drain budget={}s scenario=worst_case bound_by={worst_bound} backlog_bytes={} (target {}, largest turn {}) backlog_turns={} (message valve {}) backlog_audio_s={:.2} drained={} dropped={} drained_audio_s={:.2} stop_wall_s={:.2}",
    args.budget.as_secs(),
    worst.backlog_bytes,
    TRANSCRIPT_QUEUE_TARGET_BYTES,
    largest,
    worst.backlog_turns,
    TRANSCRIPT_QUEUE_MESSAGES,
    worst.backlog_audio_s,
    worst.drained,
    worst.dropped,
    worst.drained_audio_s,
    worst.stop_wall_s
  );
  let worst_audio = worst.backlog_audio_s;
  println!("DRAINABLE_AUDIO_SECONDS={:.2}", sampled.drained_audio_s);

  println!(
    "BENCH_VERDICT turns={} measured_audio_s={:.2} asr_wall_s={:.2} rtf_p50={:.4} rtf_p95={:.4} \
     aggregate_rtf={:.4} whole_sample_wall_s={:.2} sampled_required_budget_s={:.2} \
     drained_audio_s={:.2} stop_wall_s={:.2} drained={}/{} worst_case_audio_s={:.2} \
     worst_drained={}/{} budget_s={}",
    samples.len(),
    audio_total,
    wall_total,
    percentile(&rtfs, 0.5),
    percentile(&rtfs, 0.95),
    wall_total / audio_total.max(1e-9),
    whole_sample_wall_s,
    sampled_required_budget_s,
    sampled.drained_audio_s,
    sampled.stop_wall_s,
    sampled.drained,
    sampled.backlog_turns,
    worst_audio,
    worst.drained,
    worst.backlog_turns,
    args.budget.as_secs()
  );
  Ok(())
}
