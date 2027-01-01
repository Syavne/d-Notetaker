//! Ignored real-model gate (Wave 1 close): the pinned parakeet-ultra + voxlingua107
//! GGUFs, loaded through `d_notetaker::transcribe`, must reproduce the exact expected
//! text and language of the synthetic EN/ES fixtures in `tests/fixtures/asr/`.
//!
//! Run with: `cargo test --test live_transcribe -- --ignored`
//! Model resolution: `DNOTETAKER_ASR_MODEL`/`DNOTETAKER_LANGID_MODEL`, then
//! `models/*.gguf`, then the Hugging Face cache snapshots. Nothing is downloaded.

use std::fs;
use std::path::Path;
use std::time::Instant;

use d_notetaker::transcribe::{
  LANG_ID_VOXLINGUA107, ModelOverrides, PARAKEET_ULTRA, ParakeetTranscriber, Transcriber,
  ms_to_samples, read_wav, resolve_model, sha256_file, to_16k_mono_f32, verify_model,
};

#[derive(serde::Deserialize)]
struct FixtureManifest {
  fixtures: Vec<Fixture>,
}

#[derive(serde::Deserialize)]
struct Fixture {
  file: String,
  sha256: String,
  size_bytes: u64,
  frames: u64,
  sample_rate: u32,
  channels: u16,
  language: String,
  expected_text: String,
}

#[test]
#[ignore = "loads the 740 MB pinned parakeet-ultra GGUF and runs real inference"]
fn pinned_parakeet_ultra_reproduces_expected_fixture_text_and_language() {
  let repo = Path::new(env!("CARGO_MANIFEST_DIR"));
  let fixtures_dir = repo.join("tests/fixtures/asr");
  let manifest_path = fixtures_dir.join("manifest.json");
  let manifest: FixtureManifest =
    serde_json::from_str(&fs::read_to_string(&manifest_path).expect("fixture manifest"))
      .expect("parse fixture manifest");
  assert_eq!(manifest.fixtures.len(), 2, "EN and ES fixtures");

  let models_dir = repo.join("models");
  let overrides = ModelOverrides::from_env();
  let asr_path = resolve_model(&PARAKEET_ULTRA, overrides.asr.as_deref(), &models_dir)
    .expect("resolve pinned ASR GGUF");
  verify_model(&asr_path, &PARAKEET_ULTRA).expect("pinned ASR GGUF size and sha256");
  let langid_path = resolve_model(
    &LANG_ID_VOXLINGUA107,
    overrides.langid.as_deref(),
    &models_dir,
  )
  .expect("resolve pinned language-ID GGUF");
  verify_model(&langid_path, &LANG_ID_VOXLINGUA107).expect("pinned lang-id GGUF size and sha256");
  println!("asr_model={}", asr_path.display());
  println!("langid_model={}", langid_path.display());

  let mut transcriber = ParakeetTranscriber::open(&asr_path, Some(&langid_path))
    .expect("open pinned parakeet transcriber");
  let mut recognized = 0usize;
  let mut checked_sub_floor = false;
  for fixture in &manifest.fixtures {
    let path = fixtures_dir.join(&fixture.file);
    assert_eq!(
      fs::metadata(&path).expect("fixture metadata").len(),
      fixture.size_bytes,
      "{} size",
      fixture.file
    );
    assert_eq!(
      sha256_file(&path).expect("fixture hash"),
      fixture.sha256,
      "{} sha256",
      fixture.file
    );
    let wav = read_wav(&path).expect("read fixture wav");
    assert_eq!(wav.spec.rate, fixture.sample_rate, "{} rate", fixture.file);
    assert_eq!(
      wav.spec.channels, fixture.channels,
      "{} channels",
      fixture.file
    );
    let samples = to_16k_mono_f32(&wav.spec, &wav.pcm).expect("convert fixture");
    assert_eq!(
      samples.len() as u64,
      fixture.frames,
      "{} converted sample count",
      fixture.file
    );

    let started = Instant::now();
    let got = transcriber
      .transcribe(&samples)
      .expect("transcribe fixture");
    let run_s = started.elapsed().as_secs_f64();
    let audio_s = fixture.frames as f64 / f64::from(fixture.sample_rate);
    println!(
      "fixture={} audio_s={audio_s:.3} run_s={run_s:.3} text={:?} lang={:?} lang_p={:?} in_scope_p={:?}",
      fixture.file, got.text, got.language, got.language_probability, got.in_scope_probability
    );
    assert_eq!(
      got.text, fixture.expected_text,
      "{} exact text",
      fixture.file
    );
    assert_eq!(
      got.language.as_deref(),
      Some(fixture.language.as_str()),
      "{} language",
      fixture.file
    );
    assert!(
      got
        .in_scope_probability
        .is_some_and(|p| p.is_finite() && p > 0.5),
      "{} in-scope probability must be recorded and clearly in scope: {:?}",
      fixture.file,
      got.in_scope_probability
    );
    if !checked_sub_floor {
      checked_sub_floor = true;
      // A turn below the language-ID 500 ms floor must still get language metadata
      // through ParakeetTranscriber's internal pad; without it langid fails and the
      // fallback reports no probability/in-scope mass.
      let short = &samples[..samples.len().min(ms_to_samples(300))];
      assert!(
        short.len() < ms_to_samples(500),
        "{} clip too short for the sub-floor check",
        fixture.file
      );
      let short_got = transcriber
        .transcribe(short)
        .expect("transcribe sub-floor clip");
      assert!(
        short_got.language.is_some()
          && short_got.language_probability.is_some()
          && short_got.in_scope_probability.is_some(),
        "{} sub-floor clip lost language metadata: lang={:?} lang_p={:?} in_scope_p={:?}",
        fixture.file,
        short_got.language,
        short_got.language_probability,
        short_got.in_scope_probability
      );
    }
    recognized += 1;
  }
  assert_eq!(
    recognized,
    manifest.fixtures.len(),
    "every fixture transcribed"
  );
  println!("DNOTETAKER_ASR_PARITY fixtures={recognized}");
}
