use chrono::Local;
use d_notetaker::diarization::{
  DiarizationConfig, LiveSplitter, SherpaSpeakerEmbedder, SpeakerEmbedder, default_model_path,
};
use d_notetaker::pulse::{Device, DeviceKind, SampleFormat, SampleSpec};
use d_notetaker::recorder::TrackShared;
use d_notetaker::session::ManifestStore;
use d_notetaker::vad::{GateFrame, SpeechDetector, VadConfig, WebrtcVad};
use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

#[test]
#[ignore]
fn live_diarization_splits_chunk_344_into_three_speakers() {
  let wav_path = std::env::var("DNOTETAKER_DIARIZATION_WAV")
    .map(PathBuf::from)
    .unwrap_or_else(|_| {
      PathBuf::from(
        "notes/simulation/2026-12-31_14-53-19/01-full-conversation-simulation/000344_003743760ms.wav",
      )
    });
  let data = fs::read(&wav_path).expect("read diarization WAV");
  assert!(data.len() > 44, "WAV must contain PCM data");
  assert_eq!(&data[0..4], b"RIFF");
  assert_eq!(&data[36..40], b"data");
  let pcm = &data[44..];

  let spec = SampleSpec {
    format: SampleFormat::S16Le,
    channels: 1,
    rate: 16_000,
  };
  let device = Device {
    name: wav_path.display().to_string(),
    description: "Chunk 344".to_string(),
    kind: DeviceKind::Input,
    sample_spec: Some(spec),
    raw_sample_spec: "s16le 1ch 16000Hz".to_string(),
    is_virtual_sink: false,
  };
  let root = std::env::temp_dir().join(format!("dnotetaker-live-diar-{}", std::process::id()));
  let _ = fs::remove_dir_all(&root);
  fs::create_dir_all(&root).unwrap();
  let manifest = Arc::new(
    ManifestStore::create(&root, &[device], Local::now(), &VadConfig::default())
      .expect("create manifest"),
  );
  let track_id = manifest.snapshot().tracks[0].id.clone();
  let shared = Arc::new(TrackShared::new());
  let embedder: Arc<dyn SpeakerEmbedder> =
    Arc::new(SherpaSpeakerEmbedder::load(&default_model_path(), 2).expect("load speaker model"));
  let mut splitter = LiveSplitter::new(
    spec,
    20,
    embedder,
    manifest.clone(),
    0,
    track_id,
    shared,
    DiarizationConfig::default(),
  );
  let mut vad = WebrtcVad::new(spec, 20, 2).expect("webrtc vad");
  let frame_bytes = 640;
  for (index, chunk) in pcm.chunks_exact(frame_bytes).enumerate() {
    let is_speech = vad.is_speech(chunk).expect("classify frame");
    splitter
      .push_frame(GateFrame {
        index: index as u64,
        data: chunk.to_vec(),
        is_speech,
      })
      .expect("push frame");
  }
  splitter.end_segment().expect("finish segment");
  drop(splitter);

  let snapshot = manifest.snapshot();
  let interventions = &snapshot.tracks[0].interventions;
  let speakers: HashSet<&str> = interventions.iter().map(|i| i.speaker.as_str()).collect();
  assert_eq!(interventions.len(), 3, "interventions: {interventions:?}");
  assert_eq!(speakers.len(), 3, "speakers: {speakers:?}");
  assert!(
    speakers.iter().all(|label| *label != "U"),
    "speakers: {speakers:?}"
  );
  assert!(interventions.iter().all(|i| i.finalized));
  for intervention in interventions {
    let path = manifest.dir().join(&intervention.file);
    let bytes = fs::read(&path).expect("read intervention");
    assert_eq!(&bytes[0..4], b"RIFF");
    assert_eq!(bytes.len(), 44 + intervention.data_bytes as usize);
    assert!(intervention.confidence.is_none_or(|value| value > 0.0));
  }
  println!(
    "speakers={:?} files={:?}",
    speakers,
    interventions
      .iter()
      .map(|i| i.file.clone())
      .collect::<Vec<_>>()
  );
  let _ = fs::remove_dir_all(root);
}
