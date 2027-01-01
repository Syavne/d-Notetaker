use chrono::Local;
use d_notetaker::native_log::NATIVE_LOG_FILE;
use d_notetaker::pulse::{
  DeviceKind, Pulse, SampleFormat, SampleSpec, VIRTUAL_SINK_NAME, VirtualSink,
};
use d_notetaker::recorder::Recorder;
use d_notetaker::transcribe::ModelOverrides;
use d_notetaker::transcript::{availability_reason, read_transcript};
use d_notetaker::vad::{VadConfig, rms_dbfs};
use d_notetaker::wav::WavChunkWriter;
use std::f32::consts::PI;
use std::fs;
use std::process::Command;
use std::thread::sleep;
use std::time::{Duration, Instant};

struct ModuleGuard {
  pulse: Pulse,
  id: Option<u32>,
}

impl Drop for ModuleGuard {
  fn drop(&mut self) {
    if let Some(id) = self.id.take() {
      let _ = self.pulse.unload_module(id);
    }
  }
}

fn push_sample(bytes: &mut Vec<u8>, format: SampleFormat, value: f32) {
  match format {
    SampleFormat::S16Le => {
      let sample = (value.clamp(-1.0, 1.0) * 32_767.0).round() as i16;
      bytes.extend_from_slice(&sample.to_le_bytes());
    }
    SampleFormat::S24Le => {
      let sample = (value.clamp(-1.0, 1.0) * 8_388_607.0).round() as i32;
      let raw = sample.to_le_bytes();
      bytes.extend_from_slice(&raw[..3]);
    }
    SampleFormat::S32Le => {
      let sample = (value.clamp(-1.0, 1.0) * 2_147_483_647.0).round() as i32;
      bytes.extend_from_slice(&sample.to_le_bytes());
    }
    SampleFormat::Float32Le => bytes.extend_from_slice(&value.to_le_bytes()),
  }
}

fn encode_tone(spec: &SampleSpec, seconds: f32) -> Vec<u8> {
  let channels = spec.channels as usize;
  let frames = (spec.rate as f32 * seconds).round() as usize;
  let bytes_per_sample = spec.format.bytes_per_sample() as usize;
  let mut bytes = Vec::with_capacity(frames * channels * bytes_per_sample);
  for frame in 0..frames {
    let phase = 2.0 * PI * 440.0 * frame as f32 / spec.rate as f32;
    let value = phase.sin() * 0.25;
    for _ in 0..channels {
      push_sample(&mut bytes, spec.format, value);
    }
  }
  bytes
}

fn encode_noise(spec: &SampleSpec, seconds: f32) -> Vec<u8> {
  let channels = spec.channels as usize;
  let frames = (spec.rate as f32 * seconds).round() as usize;
  let bytes_per_sample = spec.format.bytes_per_sample() as usize;
  let mut bytes = Vec::with_capacity(frames * channels * bytes_per_sample);
  let mut state = 0x1234_5678_9abc_def0u64;
  for _ in 0..frames {
    state = state
      .wrapping_mul(6_364_136_223_846_793_005)
      .wrapping_add(1_442_695_040_888_963_407);
    let unit = ((state >> 33) as f32 / 2_147_483_647.0) * 2.0 - 1.0;
    let value = unit * 0.02;
    for _ in 0..channels {
      push_sample(&mut bytes, spec.format, value);
    }
  }
  bytes
}

#[test]
#[ignore]
fn live_virtual_sink_and_tone_capture() {
  let pulse = Pulse::system();

  {
    let sink = VirtualSink::ensure(&pulse).expect("ensure virtual sink");
    let devices = pulse.list_devices().expect("list devices");
    let virtual_out = devices
      .iter()
      .find(|device| device.is_virtual_sink && device.kind == DeviceKind::Output)
      .expect("virtual sink monitor should be listed as an output");
    assert_eq!(virtual_out.name, format!("{VIRTUAL_SINK_NAME}.monitor"));
    assert!(virtual_out.sample_spec.is_some());

    let modules = pulse.list_modules().expect("list modules");
    assert!(modules.iter().any(|module| {
      module.name == "module-null-sink" && module.has_arg("sink_name", VIRTUAL_SINK_NAME)
    }));
    let monitor_source = format!("{VIRTUAL_SINK_NAME}.monitor");
    assert!(modules.iter().any(|module| {
      module.name == "module-loopback" && module.has_arg("source", &monitor_source)
    }));
    drop(sink);
  }

  let modules = pulse.list_modules().expect("list modules after teardown");
  assert!(
    !modules.iter().any(|module| {
      (module.name == "module-null-sink" && module.has_arg("sink_name", VIRTUAL_SINK_NAME))
        || (module.name == "module-loopback"
          && module.has_arg("source", &format!("{VIRTUAL_SINK_NAME}.monitor")))
    }),
    "virtual sink modules must be unloaded on drop"
  );

  let test_sink_name = format!("DNotetakerLiveTestSink{}", std::process::id());
  let description_arg = format!("sink_properties=device.description={test_sink_name}");
  let sink_module = pulse
    .load_module(
      "module-null-sink",
      &[&format!("sink_name={test_sink_name}"), &description_arg],
    )
    .expect("load isolated test null sink");
  let _guard = ModuleGuard {
    pulse: pulse.clone(),
    id: Some(sink_module),
  };

  let devices = pulse.list_devices().expect("list devices with test sink");
  let monitor_name = format!("{test_sink_name}.monitor");
  let test_device = devices
    .into_iter()
    .find(|device| device.kind == DeviceKind::Output && device.name == monitor_name)
    .expect("test sink monitor should be selectable");
  let spec = test_device.sample_spec().expect("test sink native spec");
  assert!(spec.rate > 0 && spec.channels > 0);

  let work_root = std::env::temp_dir().join(format!("dnotetaker-live-{}", std::process::id()));
  let _ = fs::remove_dir_all(&work_root);
  fs::create_dir_all(&work_root).expect("create live test work dir");
  let tone_path = work_root.join("tone.wav");
  let mut tone_writer = WavChunkWriter::create(&tone_path, spec).expect("create tone WAV");
  let tone_pcm = encode_tone(&spec, 1.0);
  tone_writer.write_pcm(&tone_pcm).expect("write tone PCM");
  let tone_bytes = tone_writer.finish().expect("finalize tone WAV");
  assert_eq!(tone_bytes, tone_pcm.len() as u64);

  let noise_path = work_root.join("noise.wav");
  let mut noise_writer = WavChunkWriter::create(&noise_path, spec).expect("create noise WAV");
  let noise_pcm = encode_noise(&spec, 1.0);
  noise_writer.write_pcm(&noise_pcm).expect("write noise PCM");
  let noise_bytes = noise_writer.finish().expect("finalize noise WAV");
  assert_eq!(noise_bytes, noise_pcm.len() as u64);

  let vad = VadConfig::default();
  let notes_root = work_root.join("notes");
  let capture_started = Instant::now();
  let mut recorder = Recorder::start_with_config(
    &notes_root,
    std::slice::from_ref(&test_device),
    vad,
    Local::now(),
  )
  .expect("start recorder on test sink");

  sleep(Duration::from_millis(300));
  let noise_status = Command::new("paplay")
    .arg(format!("--device={test_sink_name}"))
    .arg(&noise_path)
    .status()
    .expect("run paplay noise");
  assert!(
    noise_status.success(),
    "paplay noise failed with {noise_status}"
  );
  sleep(Duration::from_millis(900));
  let track_shared = &recorder.tracks()[0].shared;
  assert_eq!(
    track_shared.chunks_opened(),
    0,
    "steady background noise must not open a recording chunk"
  );
  assert_eq!(
    track_shared.bytes_saved(),
    0,
    "steady background noise must not write audio bytes"
  );

  let status = Command::new("paplay")
    .arg(format!("--device={test_sink_name}"))
    .arg(&tone_path)
    .status()
    .expect("run paplay tone");
  assert!(status.success(), "paplay tone failed with {status}");
  sleep(Duration::from_millis(500));
  recorder.stop().expect("stop recorder cleanly");
  let elapsed_ms = capture_started.elapsed().as_millis();

  let manifest = recorder.manifest().snapshot();
  let track = &manifest.tracks[0];
  assert_eq!(track.source_name, monitor_name);
  assert!(manifest.version >= 3);
  assert_eq!(track.chunks.len(), 1, "chunks: {:?}", track.chunks);
  let chunk = &track.chunks[0];
  assert!(chunk.finalized, "chunk should be finalized: {:?}", chunk);
  let duration_ms = chunk.duration_ms.expect("chunk duration recorded");
  assert!(
    (1000..=1800).contains(&duration_ms),
    "saved duration should cover the 1 s tone plus 0.2 s pre/post roll without long silence: {duration_ms} ms"
  );
  assert!(
    chunk.start_ms as u128 <= elapsed_ms,
    "chunk start_ms ({}) must be within the session timeline ({elapsed_ms} ms)",
    chunk.start_ms
  );
  assert!(
    duration_ms as u128 + 500 <= elapsed_ms,
    "saved audio ({duration_ms} ms) should be shorter than the wall-clock session ({elapsed_ms} ms) because silence is not saved"
  );

  let chunk_path = recorder.session_dir().join(&chunk.file);
  let bytes = fs::read(&chunk_path).expect("read saved chunk");
  assert_eq!(&bytes[0..4], b"RIFF");
  assert_eq!(&bytes[8..12], b"WAVE");
  assert_eq!(&bytes[36..40], b"data");
  let data_len = u32::from_le_bytes([bytes[40], bytes[41], bytes[42], bytes[43]]) as usize;
  assert_eq!(data_len, chunk.data_bytes as usize);
  assert_eq!(bytes.len(), 44 + data_len);
  let level = rms_dbfs(spec.format, &bytes[44..]);
  assert!(
    level > -35.0,
    "saved chunk should contain the audible tone, RMS {level} dBFS"
  );
  assert_eq!(bytes[22], spec.channels as u8);
  assert_eq!(
    u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]),
    spec.rate
  );
  assert_eq!(
    u16::from_le_bytes([bytes[20], bytes[21]]),
    spec.format.wav_format_tag()
  );

  let speaker_model = std::path::Path::new("models/nemo_en_titanet_small.onnx");
  if speaker_model.is_file() {
    assert!(
      recorder.live_split_enabled(),
      "live splitting should be enabled when the model file is present"
    );
    assert!(
      !track.interventions.is_empty(),
      "tone should produce a live speaker intervention"
    );
    for intervention in &track.interventions {
      assert!(
        intervention.finalized,
        "intervention should be finalized: {intervention:?}"
      );
      assert!(!intervention.speaker.is_empty());
      let path = recorder.session_dir().join(&intervention.file);
      let bytes = fs::read(&path).expect("read intervention wav");
      assert_eq!(&bytes[0..4], b"RIFF");
      assert_eq!(&bytes[8..12], b"WAVE");
      assert_eq!(bytes.len(), 44 + intervention.data_bytes as usize);
    }
  }

  // Every session attaches the native ASR/ggml log sink to its own `native.log`, even when
  // no ASR model loads: native chatter must never reach this process's terminal.
  let native_log = fs::read_to_string(recorder.session_dir().join(NATIVE_LOG_FILE))
    .expect("session native.log exists from the moment recording starts");
  assert!(
    native_log.starts_with("# d-notetaker native diagnostics"),
    "{native_log}"
  );

  drop(recorder);

  // End-to-end transcription gate: real speech played through the isolated sink must
  // produce at least one non-empty `transcript.jsonl` line, proving the whole chain
  // VAD -> diarizer -> finalized intervention -> transcript worker -> crash-safe file.
  //
  // The audio contract (raw chunks + finalized interventions) asserted above never depends
  // on the ASR assets, so this phase is skipped — not failed — when the pinned parakeet
  // GGUF cannot be resolved exactly like the app disables transcription on a real machine.
  let transcript_off =
    availability_reason(std::path::Path::new("models"), &ModelOverrides::from_env());
  if !speaker_model.is_file() {
    println!(
      "skipping the transcript phase: {} is missing (audio assertions above still ran)",
      speaker_model.display()
    );
  } else if let Some(reason) = transcript_off.as_deref() {
    println!(
      "skipping the transcript phase: transcription is disabled ({reason}) \
       (audio assertions above still ran)"
    );
  } else {
    let speech_fixture =
      std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/asr/en-meeting.wav");
    assert!(
      speech_fixture.is_file(),
      "missing ASR fixture {speech_fixture:?}"
    );
    let mut speech = Recorder::start(
      &work_root.join("notes-speech"),
      std::slice::from_ref(&test_device),
    )
    .expect("start second recorder session for the transcript phase");
    sleep(Duration::from_millis(300));
    let speech_status = Command::new("paplay")
      .arg(format!("--device={test_sink_name}"))
      .arg(&speech_fixture)
      .status()
      .expect("run paplay speech");
    assert!(
      speech_status.success(),
      "paplay speech failed with {speech_status}"
    );
    // Past the 700 ms silence gate so the turn is finalized and published before stop.
    sleep(Duration::from_millis(1_200));
    speech.stop().expect("stop transcript session cleanly");

    // The pinned GGUF load chatter (backend choice, mmap, weight promotion) belongs in the
    // session file, never on the terminal the TUI is drawing on.
    let native_log = fs::read_to_string(speech.session_dir().join(NATIVE_LOG_FILE))
      .expect("native.log after the transcript session");
    let chatter: Vec<&str> = native_log
      .lines()
      .filter(|line| !line.starts_with('#'))
      .collect();
    assert!(
      chatter
        .iter()
        .any(|line| line.contains("parakeet") && line.contains("cpu backend")),
      "model-load diagnostics missing from native.log:\n{native_log}"
    );
    assert!(
      chatter.iter().all(|line| {
        let bytes = line.as_bytes();
        bytes.len() > 24 && bytes[10] == b'T' && bytes[19] == b'.' && bytes[23] == b'Z'
      }),
      "every native.log line must carry a UTC millisecond stamp:\n{native_log}"
    );
    println!("native_log_lines={}", native_log.lines().count());

    assert!(
      speech.transcription_enabled(),
      "transcript worker should run when live splitting and the pinned ASR model are \
       available: {:?}",
      speech.notes()
    );
    let speech_track = &speech.manifest().snapshot().tracks[0];
    assert_eq!(
      speech_track.chunks.len(),
      1,
      "speech should produce exactly one chunk"
    );
    assert!(
      !speech_track.interventions.is_empty(),
      "speech should produce a live speaker intervention"
    );

    let transcript_path = speech.transcript_path();
    assert_eq!(
      transcript_path,
      speech.session_dir().join("transcript.jsonl"),
      "transcript.jsonl lives in the session directory"
    );
    let transcript = read_transcript(&transcript_path).expect("read transcript.jsonl");
    assert!(
      !transcript.is_empty(),
      "expected at least one transcript line, notes: {:?}",
      speech.notes()
    );
    let summary = speech
      .transcript_summary()
      .expect("transcript summary after stop");
    assert_eq!(summary.written as usize, transcript.len());
    assert_eq!(
      summary.dropped, 0,
      "no transcript turn may be dropped: {summary:?}"
    );
    assert_eq!(summary.problem, None, "{summary:?}");

    let line = &transcript[0];
    assert!(
      !line.text.trim().is_empty(),
      "transcript text must not be empty: {line:?}"
    );
    assert!(
      line.text.to_lowercase().contains("meeting"),
      "transcribed speech should be recognizable, got {:?}",
      line.text
    );
    assert_eq!(line.track_id, speech_track.id);
    assert!(!line.file.is_empty());
    assert!(line.duration_ms > 0);
    assert!(
      matches!(line.speaker.as_str(), "S1" | "U"),
      "unexpected speaker label {}",
      line.speaker
    );
    let raw = fs::read_to_string(&transcript_path).expect("raw transcript bytes");
    assert_eq!(
      raw.lines().count(),
      transcript.len(),
      "transcript.jsonl must hold one JSON object per line"
    );
    drop(speech);
  }

  let _ = fs::remove_dir_all(&work_root);
}
