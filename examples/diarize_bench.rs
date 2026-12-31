use anyhow::{Context, Result, bail};
use d_notetaker::diarization::{
  DiarizationConfig, LiveSplitter, SherpaSpeakerEmbedder, default_model_path,
};
use d_notetaker::pulse::{SampleFormat, SampleSpec};
use d_notetaker::vad::{GateDecision, SpeechDetector, VadConfig, VadGate, WebrtcVad, rms_level};
use serde_json::json;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn env_u64(name: &str, default: u64) -> Result<u64> {
  match env::var(name) {
    Ok(value) => value
      .parse()
      .with_context(|| format!("invalid {name}={value:?}")),
    Err(_) => Ok(default),
  }
}

fn env_u8(name: &str, default: u8) -> Result<u8> {
  Ok(env_u64(name, default as u64)? as u8)
}

fn env_f32(name: &str, default: f32) -> Result<f32> {
  match env::var(name) {
    Ok(value) => value
      .parse()
      .with_context(|| format!("invalid {name}={value:?}")),
    Err(_) => Ok(default),
  }
}

fn read_wav_pcm(path: &Path) -> Result<(Vec<u8>, u32, u16, u16)> {
  let data = fs::read(path).with_context(|| format!("read {}", path.display()))?;
  if data.len() < 12 || &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
    bail!("not a RIFF/WAVE file: {}", path.display());
  }
  let mut pos = 12usize;
  let mut format = None;
  while pos + 8 <= data.len() {
    let id = &data[pos..pos + 4];
    let size =
      u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]]) as usize;
    let body = pos + 8;
    if body.checked_add(size).is_none_or(|end| end > data.len()) {
      bail!("truncated WAV chunk in {}", path.display());
    }
    if id == b"fmt " && size >= 16 {
      let fmt = &data[body..body + size];
      let format_tag = u16::from_le_bytes([fmt[0], fmt[1]]);
      let channels = u16::from_le_bytes([fmt[2], fmt[3]]);
      let rate = u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]);
      let bits = u16::from_le_bytes([fmt[14], fmt[15]]);
      format = Some((format_tag, channels, rate, bits));
    } else if id == b"data" {
      let (format_tag, channels, rate, bits) = format.context("WAV data chunk before fmt chunk")?;
      if format_tag != 1 || channels != 1 || rate != 16_000 || bits != 16 {
        bail!(
          "bench expects 16 kHz mono s16le PCM WAV, got tag={format_tag} channels={channels} rate={rate} bits={bits}"
        );
      }
      return Ok((data[body..body + size].to_vec(), rate, channels, bits));
    }
    pos = body + size + (size & 1);
  }
  bail!("no data chunk in {}", path.display());
}

fn apply_gate_decision(splitter: &mut LiveSplitter, decision: GateDecision) -> Result<()> {
  match decision {
    GateDecision::Idle | GateDecision::Pending => {}
    GateDecision::Start { frames } | GateDecision::Write { frames } => {
      for frame in frames {
        splitter.push_frame(frame)?;
      }
    }
    GateDecision::Close { frames } => {
      for frame in frames {
        splitter.push_frame(frame)?;
      }
      splitter.end_segment()?;
    }
  }
  Ok(())
}

fn main() -> Result<()> {
  let mut args = env::args().skip(1);
  let wav_path = args.next().context("usage: diarize_bench <wav>")?;
  if args.next().is_some() {
    bail!("usage: diarize_bench <wav>");
  }
  let spec = SampleSpec {
    format: SampleFormat::S16Le,
    channels: 1,
    rate: 16_000,
  };
  let (pcm, rate, channels, bits) = read_wav_pcm(Path::new(&wav_path))?;
  if rate != 16_000 || channels != 1 || bits != 16 {
    bail!("unsupported WAV format");
  }

  let defaults = DiarizationConfig::default();
  let config = DiarizationConfig {
    pause_split_ms: env_u64("DIAR_PAUSE_SPLIT_MS", defaults.pause_split_ms)?,
    min_turn_ms: env_u64("DIAR_MIN_TURN_MS", defaults.min_turn_ms)?,
    merge_gap_ms: env_u64("DIAR_MERGE_GAP_MS", defaults.merge_gap_ms)?,
    pad_ms: env_u64("DIAR_PAD_MS", defaults.pad_ms)?,
    max_island_ms: env_u64("DIAR_MAX_ISLAND_MS", defaults.max_island_ms)?,
    max_intervention_ms: env_u64("DIAR_MAX_INTERVENTION_MS", defaults.max_intervention_ms)?,
    max_intervention_bytes: env_u64(
      "DIAR_MAX_INTERVENTION_BYTES",
      defaults.max_intervention_bytes,
    )?,
    threshold_id: env_f32("DIAR_THRESHOLD_ID", defaults.threshold_id)?,
    threshold_new: env_f32("DIAR_THRESHOLD_NEW", defaults.threshold_new)?,
    min_new_speaker_ms: env_u64("DIAR_MIN_NEW_SPEAKER_MS", defaults.min_new_speaker_ms)?,
    min_new_speaker_islands: env_u64(
      "DIAR_MIN_NEW_SPEAKER_ISLANDS",
      defaults.min_new_speaker_islands as u64,
    )? as usize,
    single_island_mint_ms: env_u64("DIAR_SINGLE_ISLAND_MINT_MS", defaults.single_island_mint_ms)?,
    pending_match_threshold: env_f32(
      "DIAR_PENDING_MATCH_THRESHOLD",
      defaults.pending_match_threshold,
    )?,
    short_assign_floor: env_f32("DIAR_SHORT_ASSIGN_FLOOR", defaults.short_assign_floor)?,
    max_pending_speakers: env_u64(
      "DIAR_MAX_PENDING_SPEAKERS",
      defaults.max_pending_speakers as u64,
    )? as usize,
    max_prototypes: env_u64("DIAR_MAX_PROTOTYPES", defaults.max_prototypes as u64)? as usize,
    max_speakers: env_u64("DIAR_MAX_SPEAKERS", defaults.max_speakers as u64)? as usize,
    max_island_bytes: env_u64("DIAR_MAX_ISLAND_BYTES", defaults.max_island_bytes as u64)? as usize,
  };
  let vad_config = VadConfig {
    aggressiveness: env_u8(
      "DIAR_VAD_AGGRESSIVENESS",
      VadConfig::default().aggressiveness,
    )?,
    ..VadConfig::default()
  };

  let model_path = env::var_os("DNOTETAKER_SPEAKER_MODEL")
    .map(PathBuf::from)
    .unwrap_or_else(default_model_path);
  let embedder: Arc<dyn d_notetaker::diarization::SpeakerEmbedder> =
    Arc::new(SherpaSpeakerEmbedder::load(&model_path, 2)?);
  let mut splitter = LiveSplitter::new_dry_run(spec, vad_config.frame_ms, embedder, config.clone());
  let mut detector = WebrtcVad::new(spec, vad_config.frame_ms, vad_config.aggressiveness)?;
  let mut gate = VadGate::new(vad_config.clone())?;
  let frame_bytes = spec.frame_bytes_for_ms(vad_config.frame_ms);

  let mut pos = 0usize;
  while pos < pcm.len() {
    let end = (pos + frame_bytes).min(pcm.len());
    let mut frame = pcm[pos..end].to_vec();
    if frame.len() < frame_bytes {
      frame.resize(frame_bytes, 0);
    }
    let rms = rms_level(spec.format, &frame);
    let is_speech = detector.is_speech(&frame)?;
    let decision = gate.push(frame, is_speech, rms);
    apply_gate_decision(&mut splitter, decision)?;
    pos = end;
  }
  let flush = gate.flush();
  apply_gate_decision(&mut splitter, flush)?;
  splitter.end_segment()?;

  let output = json!({
    "turns": splitter.completed_turns(),
    "config": {
      "pause_split_ms": config.pause_split_ms,
      "min_turn_ms": config.min_turn_ms,
      "merge_gap_ms": config.merge_gap_ms,
      "pad_ms": config.pad_ms,
      "max_island_ms": config.max_island_ms,
      "threshold_id": config.threshold_id,
      "threshold_new": config.threshold_new,
      "min_new_speaker_ms": config.min_new_speaker_ms,
      "min_new_speaker_islands": config.min_new_speaker_islands,
      "single_island_mint_ms": config.single_island_mint_ms,
      "pending_match_threshold": config.pending_match_threshold,
      "short_assign_floor": config.short_assign_floor,
      "max_pending_speakers": config.max_pending_speakers,
      "max_prototypes": config.max_prototypes,
      "max_speakers": config.max_speakers,
      "vad_aggressiveness": vad_config.aggressiveness,
    },
    "audio_ms": pcm.len() as u64 * 1000 / (16_000u64 * 2)
  });
  println!("{}", serde_json::to_string(&output)?);
  Ok(())
}
