//! Ignored real-store measurement gate: the migrated STT-TTS speaker store must load in
//! this crate with the TitaNet embedding dimension, label each profile's own cluster
//! correctly, keep unrelated audio unmatched, and report the actual match/non-match
//! margins under the production centroid + runner-up margin policy.
//!
//! Run with: `cargo test --test live_speakers -- --ignored`
//! Requires `models/nemo_en_titanet_small.onnx` and the copied store (`speakers/`, or
//! `DNOTETAKER_SPEAKER_STORE`). It hardcodes no enrolled name and plays no audio.

use std::path::Path;

use d_notetaker::diarization::{SherpaSpeakerEmbedder, SpeakerEmbedder};
use d_notetaker::speakers::{MATCH_MARGIN, MATCH_THRESHOLD, SpeakerStore, store_dir_from_env};

fn tone_16k(seconds: f32, hz: f32) -> Vec<f32> {
  let count = (16_000.0 * seconds) as usize;
  (0..count)
    .map(|i| {
      let t = i as f32 / 16_000.0;
      (2.0 * core::f32::consts::PI * hz * t).sin() * 0.5
    })
    .collect()
}

fn noise_16k(seconds: f32) -> Vec<f32> {
  let count = (16_000.0 * seconds) as usize;
  let mut state: u64 = 0x2545_F491_4F6C_DD1D;
  (0..count)
    .map(|_| {
      // xorshift64*: deterministic pseudo-random noise, no external fixture needed.
      state ^= state << 13;
      state ^= state >> 7;
      state ^= state << 17;
      ((state as f64) / (u64::MAX as f64) - 0.5) as f32 * 0.6
    })
    .collect()
}

/// Mean of up to two stored prototypes: a small local cluster centroid.
fn centroid(prototypes: &[Vec<f32>]) -> Vec<f32> {
  let take = prototypes.len().min(2);
  let dim = prototypes[0].len();
  (0..dim)
    .map(|index| {
      (0..take)
        .map(|row| f64::from(prototypes[row][index]))
        .sum::<f64>()
        / take as f64
    })
    .map(|value| value as f32)
    .collect()
}

#[test]
#[ignore = "loads the real TitaNet model and the migrated STT-TTS speaker store"]
fn migrated_speaker_store_matches_clusters_and_reports_margins() {
  let repo = Path::new(env!("CARGO_MANIFEST_DIR"));
  let model_path = repo.join("models/nemo_en_titanet_small.onnx");
  let embedder = SherpaSpeakerEmbedder::load(&model_path, 2)
    .unwrap_or_else(|error| panic!("{}: {error:#}", model_path.display()));

  let probe = embedder
    .embed(&tone_16k(1.0, 220.0))
    .expect("embed a deterministic tone");
  let store_dir = store_dir_from_env();
  let store = SpeakerStore::load(&store_dir, probe.len())
    .unwrap_or_else(|error| panic!("load store {}: {error:#}", store_dir.display()));
  println!(
    "store_dir={} profiles={} dim={} skipped={} speakers_json_sha256={}",
    store_dir.display(),
    store.profiles.len(),
    store.dim,
    store.skipped_profiles,
    store.speakers_json_sha256
  );
  assert_eq!(store.dim, probe.len(), "store dim must equal embedder dim");
  assert!(
    store.profiles.len() >= 10,
    "expected the migrated roster, got {}",
    store.profiles.len()
  );
  for profile in &store.profiles {
    assert!(
      (1..=8).contains(&profile.prototypes.len()),
      "profile {} has {} stored prototypes",
      profile.id,
      profile.prototypes.len()
    );
  }

  // Self-match: every profile's centroid must rank its own profile first and pass the
  // production threshold + runner-up margin policy.
  let mut worst_self = f32::MAX;
  let mut best_cross = 0.0f32;
  let mut worst_margin = f32::MAX;
  let mut named_matched = 0usize;
  let mut unnamed_matched = 0usize;
  for profile in &store.profiles {
    let query = centroid(&profile.prototypes);
    let scores = store.scores(std::slice::from_ref(&query));
    assert_eq!(
      scores[0].0.id, profile.id,
      "{} must rank first for its own centroid (best was {} at {:.4})",
      profile.id, scores[0].0.id, scores[0].1
    );
    let own = scores[0].1;
    let second_score = scores.get(1).map_or(0.0, |(_, score)| *score);
    worst_self = worst_self.min(own);
    worst_margin = worst_margin.min(own - second_score);
    if scores.len() > 1 {
      best_cross = best_cross.max(second_score);
    }
    let matched = store.best_match(&[query]).unwrap_or_else(|| {
      panic!(
        "{} centroid must match at threshold {MATCH_THRESHOLD} with margin {MATCH_MARGIN}",
        profile.id
      )
    });
    assert_eq!(matched.profile_id, profile.id);
    assert!(
      !matched.label().is_empty(),
      "a matched profile always has a non-empty label"
    );
    if matched.name.is_some() {
      named_matched += 1;
    } else {
      unnamed_matched += 1;
    }
    if let Some((second, second_score)) = scores.get(1).map(|(profile, score)| (profile, *score))
      && second_score >= MATCH_THRESHOLD
    {
      println!(
        "cross_profile_note: {} centroid scores {:.4} against {}",
        profile.id, second_score, second.id
      );
    }
  }
  println!(
    "self_match_worst={worst_self:.4} best_cross_second={best_cross:.4} worst_margin={worst_margin:.4} threshold={MATCH_THRESHOLD} margin={MATCH_MARGIN} named_matched={named_matched} unnamed_matched={unnamed_matched}"
  );
  assert!(
    named_matched > 0,
    "at least one enrolled name must be matched"
  );
  assert!(
    worst_self >= MATCH_THRESHOLD,
    "every true match must clear the threshold: worst_self {worst_self:.4} < {MATCH_THRESHOLD}"
  );
  assert!(
    worst_margin >= MATCH_MARGIN,
    "every true match must clear the runner-up margin: worst_margin {worst_margin:.4} < {MATCH_MARGIN}"
  );
  assert!(
    best_cross < worst_self,
    "true matches must separate from non-matches: best_cross {best_cross:.4} >= worst_self {worst_self:.4}"
  );
  println!(
    "measured_band={:.4}..{:.4} worst_margin={:.4}",
    best_cross, worst_self, worst_margin
  );

  // Negative controls: synthetic non-speech must never claim an enrolled identity.
  for (label, samples) in [
    ("tone_220hz", tone_16k(1.6, 220.0)),
    ("white_noise", noise_16k(1.6)),
  ] {
    let embedding = embedder.embed(&samples).expect("embed control audio");
    let scores = store.scores(std::slice::from_ref(&embedding));
    let claimed = store
      .best_match(&[embedding])
      .map(|matched| (matched.profile_id, matched.score));
    println!(
      "control={label} best_score={:.4} best_profile={} matched={:?}",
      scores[0].1, scores[0].0.id, claimed
    );
    assert!(
      claimed.is_none(),
      "control {label} scored {:.4} against {} and was claimed as an enrolled speaker",
      scores[0].1,
      scores[0].0.id
    );
    assert!(
      scores[0].1 < MATCH_THRESHOLD,
      "control {label} score {:.4} must stay below {MATCH_THRESHOLD}",
      scores[0].1
    );
  }
  println!(
    "DNOTETAKER_SPEAKER_MEASUREMENT profiles={} worst_self={worst_self:.4} best_non_match={best_cross:.4} threshold={MATCH_THRESHOLD}",
    store.profiles.len()
  );
}
