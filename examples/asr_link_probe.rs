// Combined native-link gate: sherpa-onnx (static C++/onnxruntime) + webrtc-vad (cc-built C)
// + transcribe-cpp (static C++/ggml) in one d-notetaker binary, and runtime coexistence.
//
// Run it (`cargo run --release --example asr_link_probe`) after any dependency change: it
// asserts that each stack still produces sane results in the same process, which a plain
// build cannot prove. Optional positional overrides:
//   <parakeet.gguf> <langid.gguf> <speech.wav>
// Defaults are the pinned models (env / models/ / Hugging Face cache) and the EN fixture.
//
// This gate deliberately leaves the transcribe-cpp log sink at its CLI default (stderr) so
// the load/run diagnostics stay visible on the console. A recording session installs the
// `native_log` sink and redirects fd 2 because that same chatter would corrupt the ratatui
// screen; see `tests/live_native_log.rs` for the gate that asserts both the callback and
// direct-stderr capture.
use std::error::Error;
use std::path::{Path, PathBuf};

use d_notetaker::diarization::{SherpaSpeakerEmbedder, SpeakerEmbedder};
use d_notetaker::pulse::{SampleFormat, SampleSpec};
use d_notetaker::transcribe::{
  IN_SCOPE_LANGUAGES, LANG_ID_VOXLINGUA107, PARAKEET_ULTRA, in_scope_mass, ms_to_samples,
  pad_centered, read_wav, resolve_model, to_16k_mono_f32,
};
use d_notetaker::vad::{SpeechDetector, WebrtcVad};
use transcribe_cpp::{
  Backend, LangIdOptions, LangIdSessionOptions, Model, ModelOptions, RunOptions, SessionOptions,
  TimestampKind,
};

const SPEAKER_MODEL: &str = "models/nemo_en_titanet_small.onnx";

/// TitaNet drift allowed between the pre-ASR and post-ASR embedding of the same audio.
/// Symbol interposition between onnxruntime and ggml shows up as silent embedding damage
/// long before anything fails to link, so this bound is deliberately tight.
const MAX_EMBEDDING_DRIFT: f32 = 1e-3;

fn first_arg(args: &mut impl Iterator<Item = String>) -> Option<PathBuf> {
  args.next().map(PathBuf::from)
}

/// Granularity order, so "the run never reports finer than the model advertises" is a real
/// check rather than a comment. `Auto` is a request, not a level, and ranks lowest.
fn timestamp_rank(kind: TimestampKind) -> u8 {
  match kind {
    TimestampKind::Segment => 1,
    TimestampKind::Word => 2,
    TimestampKind::Token => 3,
    _ => 0,
  }
}

fn main() -> Result<(), Box<dyn Error>> {
  let mut args = std::env::args().skip(1);
  let asr_override = first_arg(&mut args);
  let langid_override = first_arg(&mut args);
  let fixture =
    first_arg(&mut args).unwrap_or_else(|| PathBuf::from("tests/fixtures/asr/en-meeting.wav"));

  let asr_gguf = match asr_override {
    Some(path) => path,
    None => resolve_model(&PARAKEET_ULTRA, None, Path::new("models"))?,
  };
  let lid_gguf = match langid_override {
    Some(path) => path,
    None => resolve_model(&LANG_ID_VOXLINGUA107, None, Path::new("models"))?,
  };
  println!(
    "asr_model={} langid_model={} fixture={}",
    asr_gguf.display(),
    lid_gguf.display(),
    fixture.display()
  );
  let english_fixture = fixture
    .file_name()
    .map(|name| name.to_string_lossy().starts_with("en-"))
    .unwrap_or(false);
  let known_language = if english_fixture {
    Some("en")
  } else if fixture
    .file_name()
    .map(|name| name.to_string_lossy().starts_with("es-"))
    .unwrap_or(false)
  {
    Some("es")
  } else {
    None
  };

  let wav = read_wav(&fixture)?;
  let pcm = to_16k_mono_f32(&wav.spec, &wav.pcm)?;
  assert!(!pcm.is_empty(), "fixture produced no samples");

  // 1. webrtc-vad (C via cc)
  let mut detector = WebrtcVad::new(
    SampleSpec {
      format: SampleFormat::Float32Le,
      channels: 1,
      rate: 16_000,
    },
    20,
    2,
  )?;
  let mut speech_frames = 0usize;
  let mut frames = 0usize;
  for frame in pcm.as_chunks::<320>().0 {
    let bytes: Vec<u8> = frame
      .iter()
      .flat_map(|sample| sample.to_le_bytes())
      .collect();
    if detector.is_speech(&bytes)? {
      speech_frames += 1;
    }
    frames += 1;
  }
  println!("vad_frames={frames} vad_speech_frames={speech_frames}");
  assert!(
    frames > 20,
    "fixture is too short to exercise the VAD: {frames} frames"
  );
  assert!(
    speech_frames > frames / 4,
    "webrtc-vad must classify a majority of clean speech as speech: {speech_frames}/{frames}"
  );

  // 2. sherpa-onnx TitaNet (static C++ + onnxruntime) before the ASR model exists
  let embedder = SherpaSpeakerEmbedder::load(Path::new(SPEAKER_MODEL), 2)?;
  let probe_window = pcm.len().min(16_000);
  let before = embedder.embed(&pcm[..probe_window])?;
  assert_eq!(
    before.len(),
    embedder.dim(),
    "TitaNet returned a wrong-width embedding"
  );
  assert!(
    before.iter().all(|value| value.is_finite()),
    "TitaNet returned non-finite embedding values"
  );
  println!("titanet_before dim={} first={:.5}", before.len(), before[0]);

  // 3. transcribe-cpp (static C++ + ggml)
  let opts = ModelOptions {
    backend: Backend::Cpu,
    ..Default::default()
  };
  let model = Model::load_with(&asr_gguf, &opts)?;
  let mut session = model.session_with(&SessionOptions {
    n_threads: 4,
    ..Default::default()
  })?;
  let t0 = std::time::Instant::now();
  let result = session.run(&pcm, &RunOptions::default())?;
  let text = result.text.trim().to_string();
  println!(
    "parakeet_text={:?} run_s={:.3}",
    text,
    t0.elapsed().as_secs_f64()
  );
  assert!(
    !text.is_empty(),
    "parakeet-ultra produced no text for clean speech: the ASR stack is broken"
  );

  // 3b. Timestamp capability of the pinned parakeet-ultra, measured rather than assumed.
  // This is what decides whether recognition could ever be decoupled from the diarizer's
  // cuts: word/token timings from one recogniser pass over a whole VAD segment would let
  // speaker labels be assigned to timed spans afterwards instead of cutting the audio first.
  let capabilities = model.capabilities()?;
  let max_timestamp_kind = capabilities.max_timestamp_kind;
  // The production request is `RunOptions::default()` (`timestamps: Auto`, resolved to the
  // family maximum), which is what `result` above used. If the model advertises something
  // coarser than Token, ask for its advertised maximum explicitly so the printed verdict is
  // the model's real ceiling instead of an `Unsupported` surprise.
  let timed = if max_timestamp_kind == TimestampKind::Token {
    result
  } else {
    session.run(
      &pcm,
      &RunOptions {
        timestamps: max_timestamp_kind,
        ..Default::default()
      },
    )?
  };
  let token_timings = timed.timestamp_kind == TimestampKind::Token && !timed.tokens.is_empty();
  println!(
    "timed_run requested={:?} populated={:?} segments={} words={} tokens={}",
    if max_timestamp_kind == TimestampKind::Token {
      TimestampKind::Auto
    } else {
      max_timestamp_kind
    },
    timed.timestamp_kind,
    timed.segments.len(),
    timed.words.len(),
    timed.tokens.len()
  );
  println!(
    "TIMING_CAPABILITY timestamp_kind={:?} max_timestamp_kind={:?} token_timings={}",
    timed.timestamp_kind,
    max_timestamp_kind,
    if token_timings { "yes" } else { "no" }
  );
  assert!(
    timestamp_rank(timed.timestamp_kind) <= timestamp_rank(max_timestamp_kind),
    "the run reported {:?}, finer than the model advertises ({:?})",
    timed.timestamp_kind,
    max_timestamp_kind
  );
  assert!(
    timed.timestamp_kind != TimestampKind::Auto,
    "the run must report a resolved granularity, not the Auto request"
  );

  let lid_model = Model::load_with(&lid_gguf, &opts)?;
  let mut lid = lid_model.langid_session_with(&LangIdSessionOptions { n_threads: 2 })?;
  let lang = lid.run(&pcm, &LangIdOptions::default())?;
  let candidate = lang.candidates.first();
  println!(
    "lang={:?} p={:?}",
    candidate.map(|c| c.code.clone()),
    candidate.map(|c| c.p)
  );
  assert!(
    candidate.is_some(),
    "the language-ID stack returned no candidate"
  );

  // The transcript worker records how much of the language-ID confidence belongs to the
  // languages this deployment serves, taken from the same unrestricted run.
  let mass = in_scope_mass(&lang);
  println!("in_scope_mass={mass:.3} in_scope={IN_SCOPE_LANGUAGES:?}");
  if let Some(top) = candidate
    && IN_SCOPE_LANGUAGES.contains(&top.code.as_str())
  {
    assert!(
      mass + 1e-6 >= top.p,
      "in-scope mass must contain the in-scope top-1 probability: mass {mass} < p {}",
      top.p
    );
  }

  // The transcript worker pads clips under the language-ID floor (a diarizer island can be
  // as short as the 300 ms minimum turn, VoxLingua107 refuses anything under `min_audio_ms`).
  let floor_samples = ms_to_samples(lid_model.langid_info()?.min_audio_ms);
  assert!(
    floor_samples > 0,
    "language-ID floor must be a positive window"
  );
  let clip: Vec<f32> = pcm.iter().take(floor_samples / 2).copied().collect();
  assert!(
    clip.len() < floor_samples,
    "fixture too short to exercise the padded path"
  );
  assert!(
    lid.run(&clip, &LangIdOptions::default()).is_err(),
    "the language-ID floor is not real: a {}/{} ms clip ran unpadded",
    clip.len() / 16,
    floor_samples / 16
  );
  let short = lid.run(
    &pad_centered(&clip, floor_samples),
    &LangIdOptions::default(),
  )?;
  println!(
    "padded_clip_lang={:?} clip_ms={} floor_ms={}",
    short.code(),
    clip.len() / 16,
    floor_samples / 16
  );
  assert!(
    short.code().is_some(),
    "a sub-floor clip must still get a language through pad_centered"
  );
  if pcm.len() >= floor_samples {
    assert!(
      matches!(
        pad_centered(&pcm, floor_samples),
        std::borrow::Cow::Borrowed(_)
      ),
      "a clip already at the floor must be borrowed, never copied"
    );
  }

  // Fixture-specific expectations keep the gate honest about the *content*, not just the
  // symbols. Only applied to the known synthetic fixtures.
  if let Some(expected) = known_language {
    assert_eq!(
      candidate.map(|c| c.code.clone()).as_deref(),
      Some(expected),
      "language ID misread the {expected} fixture"
    );
    assert!(
      mass > 0.5,
      "the {expected} fixture must land clearly inside {IN_SCOPE_LANGUAGES:?}: mass {mass:.3}"
    );
  }
  if english_fixture {
    assert!(
      text.to_lowercase().contains("meeting"),
      "parakeet-ultra did not recognize the known English fixture: {text:?}"
    );
  }

  // 4. onnxruntime stack still sane after ggml loaded (symbol interposition check)
  let after = embedder.embed(&pcm[..probe_window])?;
  assert_eq!(
    before.len(),
    after.len(),
    "embedding width changed after ASR load"
  );
  let drift: f32 = before.iter().zip(&after).map(|(a, b)| (a - b).abs()).sum();
  println!("titanet_after dim={} max_drift_sum={drift:.6}", after.len());
  assert!(
    drift < MAX_EMBEDDING_DRIFT,
    "TitaNet embeddings drifted by {drift} after the ASR model loaded: native symbol \
     interposition suspected (limit {MAX_EMBEDDING_DRIFT})"
  );

  println!(
    "ASR_LINK_GATE_OK text_len={} vad_frames={frames}",
    text.len()
  );
  Ok(())
}
