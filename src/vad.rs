use crate::pulse::{SampleFormat, SampleSpec};
use anyhow::{Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use webrtc_vad::{SampleRate, Vad, VadMode};

pub const FRAME_MS: u32 = 20;
pub const AGGRESSIVENESS: u8 = 2;
pub const PRE_ROLL_MS: u32 = 400;
pub const SPEECH_START_MS: u32 = 100;
pub const SILENCE_MS: u32 = 700;
pub const MIN_UTTERANCE_MS: u32 = 300;
pub const TRAILING_TRIM_MS: u32 = 200;
pub const RMS_FLOOR: f64 = 0.008;
pub const VAD_SAMPLE_RATE: u32 = 16_000;
pub const MAX_CANDIDATE_MS: u32 = 30_000;
const MAX_VAD_WINDOW_MS: u32 = 60_000;
pub const SILENCE_FLOOR_DBFS: f64 = -120.0;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VadConfig {
  pub frame_ms: u32,
  pub aggressiveness: u8,
  pub pre_roll_ms: u32,
  pub speech_start_ms: u32,
  pub silence_ms: u32,
  pub min_utterance_ms: u32,
  pub rms_floor: f64,
  pub trailing_trim_ms: u32,
}

impl Default for VadConfig {
  fn default() -> Self {
    Self {
      frame_ms: FRAME_MS,
      aggressiveness: AGGRESSIVENESS,
      pre_roll_ms: PRE_ROLL_MS,
      speech_start_ms: SPEECH_START_MS,
      silence_ms: SILENCE_MS,
      min_utterance_ms: MIN_UTTERANCE_MS,
      rms_floor: RMS_FLOOR,
      trailing_trim_ms: TRAILING_TRIM_MS,
    }
  }
}

impl VadConfig {
  pub fn validate(&self) -> Result<()> {
    if !matches!(self.frame_ms, 10 | 20 | 30) {
      bail!("VAD frame_ms must be 10, 20, or 30 (WebRTC VAD constraint)");
    }
    if self.aggressiveness > 3 {
      bail!("VAD aggressiveness must be 0-3");
    }
    if self.pre_roll_ms == 0 || self.speech_start_ms == 0 || self.silence_ms == 0 {
      bail!("VAD pre-roll, speech-start, and silence windows must be greater than zero");
    }
    if self.min_utterance_ms == 0 {
      bail!("VAD minimum utterance must be greater than zero");
    }
    if self.min_utterance_ms < self.speech_start_ms {
      bail!("VAD minimum utterance must be at least the speech-start window");
    }
    for (name, value) in [
      ("pre_roll_ms", self.pre_roll_ms),
      ("speech_start_ms", self.speech_start_ms),
      ("silence_ms", self.silence_ms),
      ("min_utterance_ms", self.min_utterance_ms),
      ("trailing_trim_ms", self.trailing_trim_ms),
    ] {
      if value > MAX_VAD_WINDOW_MS {
        bail!("VAD {name} must not exceed {MAX_VAD_WINDOW_MS} ms");
      }
    }
    if !self.rms_floor.is_finite() || self.rms_floor < 0.0 {
      bail!("VAD rms_floor must be a finite non-negative value");
    }
    if self.trailing_trim_ms > self.silence_ms {
      bail!("VAD trailing trim must not exceed the silence window");
    }
    for (name, value) in [
      ("pre_roll_ms", self.pre_roll_ms),
      ("speech_start_ms", self.speech_start_ms),
      ("silence_ms", self.silence_ms),
      ("min_utterance_ms", self.min_utterance_ms),
      ("trailing_trim_ms", self.trailing_trim_ms),
    ] {
      if value % self.frame_ms != 0 {
        bail!("VAD {name} must be a multiple of frame_ms");
      }
    }
    Ok(())
  }

  fn frames_for_ms(&self, ms: u32) -> usize {
    (((ms as u64 + self.frame_ms as u64 / 2) / self.frame_ms as u64).max(1)) as usize
  }

  pub fn pre_roll_frames(&self) -> usize {
    self.frames_for_ms(self.pre_roll_ms)
  }

  pub fn speech_start_frames(&self) -> usize {
    self.frames_for_ms(self.speech_start_ms)
  }

  pub fn silence_frames(&self) -> usize {
    self.frames_for_ms(self.silence_ms)
  }

  pub fn min_utterance_frames(&self) -> usize {
    self.frames_for_ms(self.min_utterance_ms)
  }

  pub fn trailing_trim_frames(&self) -> usize {
    ((self.trailing_trim_ms as u64 + self.frame_ms as u64 / 2) / self.frame_ms as u64) as usize
  }

  fn max_candidate_frames(&self) -> usize {
    self.frames_for_ms(MAX_CANDIDATE_MS)
  }
}

pub(crate) fn decode_sample(format: SampleFormat, bytes: &[u8]) -> f64 {
  match format {
    SampleFormat::S16Le => i16::from_le_bytes([bytes[0], bytes[1]]) as f64 / 32_768.0,
    SampleFormat::S24Le => {
      let sign = if bytes[2] & 0x80 != 0 { 0xFF } else { 0x00 };
      let raw = i32::from_le_bytes([bytes[0], bytes[1], bytes[2], sign]);
      raw as f64 / 8_388_608.0
    }
    SampleFormat::S32Le => {
      let raw = i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
      raw as f64 / 2_147_483_648.0
    }
    SampleFormat::Float32Le => {
      let raw = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
      if raw.is_finite() {
        raw.clamp(-1.0, 1.0) as f64
      } else {
        0.0
      }
    }
  }
}

pub fn rms_level(format: SampleFormat, pcm: &[u8]) -> f64 {
  let bytes_per_sample = format.bytes_per_sample() as usize;
  let sample_count = pcm.len() / bytes_per_sample;
  if sample_count == 0 {
    return 0.0;
  }
  let mut sum_squares = 0.0f64;
  for sample in pcm.chunks_exact(bytes_per_sample) {
    let value = decode_sample(format, sample);
    sum_squares += value * value;
  }
  (sum_squares / sample_count as f64).sqrt()
}

pub fn rms_dbfs(format: SampleFormat, pcm: &[u8]) -> f64 {
  let rms = rms_level(format, pcm);
  if rms <= 1e-12 {
    SILENCE_FLOOR_DBFS
  } else {
    (20.0 * rms.log10()).max(SILENCE_FLOOR_DBFS)
  }
}

pub trait SpeechDetector {
  fn is_speech(&mut self, frame: &[u8]) -> Result<bool>;
}

pub fn resample_frame_16k_mono(spec: SampleSpec, frame_ms: u32, frame: &[u8]) -> Result<Vec<i16>> {
  spec.validate()?;
  if !matches!(frame_ms, 10 | 20 | 30) {
    bail!("WebRTC VAD requires 10, 20, or 30 ms frames");
  }
  let channels = spec.channels as usize;
  let bytes_per_sample = spec.format.bytes_per_sample() as usize;
  let frame_stride = channels * bytes_per_sample;
  let actual_frames = frame.len() / frame_stride;
  let expected_frames = spec.frames_for_ms(frame_ms).max(1) as usize;
  let vad_samples = (VAD_SAMPLE_RATE as usize * frame_ms as usize) / 1000;
  let mut mono = vec![0.0f64; expected_frames];
  let copy_frames = actual_frames.min(expected_frames);
  for (frame_index, slot) in mono.iter_mut().enumerate().take(copy_frames) {
    let mut sum = 0.0;
    for channel in 0..channels {
      let offset = frame_index * frame_stride + channel * bytes_per_sample;
      sum += decode_sample(spec.format, &frame[offset..offset + bytes_per_sample]);
    }
    *slot = sum / channels as f64;
  }

  let mut output = Vec::with_capacity(vad_samples);
  for output_index in 0..vad_samples {
    let start = (output_index * expected_frames) / vad_samples;
    let end = (((output_index + 1) * expected_frames) / vad_samples)
      .max(start + 1)
      .min(expected_frames);
    let average = if start < end {
      mono[start..end].iter().sum::<f64>() / (end - start) as f64
    } else {
      0.0
    };
    output.push((average.clamp(-1.0, 1.0) * 32_767.0).round() as i16);
  }
  Ok(output)
}

pub struct WebrtcVad {
  vad: Vad,
  spec: SampleSpec,
  frame_ms: u32,
}

impl WebrtcVad {
  pub fn new(spec: SampleSpec, frame_ms: u32, aggressiveness: u8) -> Result<Self> {
    spec.validate()?;
    if !matches!(frame_ms, 10 | 20 | 30) {
      bail!("WebRTC VAD requires 10, 20, or 30 ms frames");
    }
    if aggressiveness > 3 {
      bail!("WebRTC VAD aggressiveness must be 0-3");
    }
    let mode = match aggressiveness {
      0 => VadMode::Quality,
      1 => VadMode::LowBitrate,
      2 => VadMode::Aggressive,
      _ => VadMode::VeryAggressive,
    };
    let vad = Vad::new_with_rate_and_mode(SampleRate::Rate16kHz, mode);
    Ok(Self {
      vad,
      spec,
      frame_ms,
    })
  }

  #[cfg(test)]
  fn resample_frame(&self, frame: &[u8]) -> Vec<i16> {
    resample_frame_16k_mono(self.spec, self.frame_ms, frame).unwrap_or_default()
  }
}

impl SpeechDetector for WebrtcVad {
  fn is_speech(&mut self, frame: &[u8]) -> Result<bool> {
    let samples = resample_frame_16k_mono(self.spec, self.frame_ms, frame)?;
    self
      .vad
      .is_voice_segment(&samples)
      .map_err(|()| anyhow!("WebRTC VAD rejected a frame of {} samples", samples.len()))
  }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GateFrame {
  pub index: u64,
  pub data: Vec<u8>,
  pub is_speech: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GateDecision {
  Idle,
  Pending,
  Start { frames: Vec<GateFrame> },
  Write { frames: Vec<GateFrame> },
  Close { frames: Vec<GateFrame> },
}

#[derive(Clone)]
struct BufferedFrame {
  index: u64,
  data: Vec<u8>,
  rms_sq: f64,
  is_speech: bool,
}

impl BufferedFrame {
  fn into_gate(self) -> GateFrame {
    GateFrame {
      index: self.index,
      data: self.data,
      is_speech: self.is_speech,
    }
  }
}

enum GateMode {
  Idle {
    ring: VecDeque<BufferedFrame>,
    speech_run: usize,
  },
  Candidate {
    frames: Vec<BufferedFrame>,
    speech_frames: usize,
    silence_run: usize,
    speech_rms_sq_sum: f64,
  },
  Active {
    silence: Vec<BufferedFrame>,
  },
}

pub struct VadGate {
  config: VadConfig,
  ring_capacity: usize,
  speech_start_frames: usize,
  silence_frames: usize,
  min_utterance_frames: usize,
  trailing_trim_frames: usize,
  max_candidate_frames: usize,
  next_frame_index: u64,
  mode: GateMode,
}

impl VadGate {
  pub fn new(config: VadConfig) -> Result<Self> {
    config.validate()?;
    let pre_roll_frames = config.pre_roll_frames();
    let speech_start_frames = config.speech_start_frames();
    let ring_capacity = pre_roll_frames
      .checked_add(speech_start_frames)
      .ok_or_else(|| anyhow!("VAD ring capacity overflow"))?;
    let silence_frames = config.silence_frames();
    let min_utterance_frames = config.min_utterance_frames();
    let trailing_trim_frames = config.trailing_trim_frames();
    let max_candidate_frames = config.max_candidate_frames();
    Ok(Self {
      config,
      ring_capacity,
      speech_start_frames,
      silence_frames,
      min_utterance_frames,
      trailing_trim_frames,
      max_candidate_frames,
      next_frame_index: 0,
      mode: GateMode::Idle {
        ring: VecDeque::with_capacity(ring_capacity),
        speech_run: 0,
      },
    })
  }

  pub fn is_active(&self) -> bool {
    !matches!(self.mode, GateMode::Idle { .. })
  }

  fn take_mode(&mut self) -> GateMode {
    std::mem::replace(
      &mut self.mode,
      GateMode::Idle {
        ring: VecDeque::new(),
        speech_run: 0,
      },
    )
  }

  fn qualify_candidate(
    &mut self,
    frames: Vec<BufferedFrame>,
    speech_frames: usize,
    speech_rms_sq_sum: f64,
  ) -> GateDecision {
    let average_rms = (speech_rms_sq_sum / speech_frames.max(1) as f64).sqrt();
    if average_rms < self.config.rms_floor {
      self.mode = GateMode::Idle {
        ring: VecDeque::new(),
        speech_run: 0,
      };
      return GateDecision::Idle;
    }
    let frames = frames.into_iter().map(BufferedFrame::into_gate).collect();
    self.mode = GateMode::Active {
      silence: Vec::new(),
    };
    GateDecision::Start { frames }
  }

  fn seed_ring(frames: Vec<BufferedFrame>) -> VecDeque<BufferedFrame> {
    let mut ring = VecDeque::new();
    for frame in frames {
      ring.push_back(frame);
    }
    ring
  }

  pub fn push(&mut self, frame: Vec<u8>, is_speech: bool, rms: f64) -> GateDecision {
    let index = self.next_frame_index;
    self.next_frame_index += 1;
    let buffered = BufferedFrame {
      index,
      data: frame,
      rms_sq: rms * rms,
      is_speech,
    };

    match self.take_mode() {
      GateMode::Idle {
        mut ring,
        mut speech_run,
      } => {
        ring.push_back(buffered);
        while ring.len() > self.ring_capacity {
          ring.pop_front();
        }
        if is_speech {
          speech_run += 1;
        } else {
          speech_run = 0;
        }

        if is_speech && speech_run >= self.speech_start_frames {
          let frames: Vec<BufferedFrame> = ring.into_iter().collect();
          let speech_rms_sq_sum: f64 = frames
            .iter()
            .rev()
            .take(speech_run)
            .map(|frame| frame.rms_sq)
            .sum();
          if speech_run >= self.min_utterance_frames {
            return self.qualify_candidate(frames, speech_run, speech_rms_sq_sum);
          }
          self.mode = GateMode::Candidate {
            frames,
            speech_frames: speech_run,
            silence_run: 0,
            speech_rms_sq_sum,
          };
          GateDecision::Pending
        } else {
          self.mode = GateMode::Idle { ring, speech_run };
          GateDecision::Idle
        }
      }
      GateMode::Candidate {
        mut frames,
        mut speech_frames,
        mut silence_run,
        mut speech_rms_sq_sum,
      } => {
        if is_speech {
          silence_run = 0;
          speech_frames += 1;
          speech_rms_sq_sum += buffered.rms_sq;
        } else {
          silence_run += 1;
        }
        frames.push(buffered);

        if speech_frames >= self.min_utterance_frames {
          return self.qualify_candidate(frames, speech_frames, speech_rms_sq_sum);
        }

        if silence_run >= self.silence_frames || frames.len() > self.max_candidate_frames {
          let seed_start = frames.len().saturating_sub(self.ring_capacity);
          let ring = Self::seed_ring(frames.into_iter().skip(seed_start).collect());
          self.mode = GateMode::Idle {
            ring,
            speech_run: 0,
          };
          return GateDecision::Idle;
        }

        self.mode = GateMode::Candidate {
          frames,
          speech_frames,
          silence_run,
          speech_rms_sq_sum,
        };
        GateDecision::Pending
      }
      GateMode::Active { mut silence } => {
        if is_speech {
          let mut frames = Vec::with_capacity(silence.len() + 1);
          for buffered in silence.drain(..) {
            frames.push(buffered.into_gate());
          }
          frames.push(buffered.into_gate());
          self.mode = GateMode::Active { silence };
          GateDecision::Write { frames }
        } else {
          silence.push(buffered);
          if silence.len() >= self.silence_frames {
            let kept_count = self.trailing_trim_frames.min(silence.len());
            let kept: Vec<GateFrame> = silence
              .iter()
              .take(kept_count)
              .map(|frame| GateFrame {
                index: frame.index,
                data: frame.data.clone(),
                is_speech: frame.is_speech,
              })
              .collect();
            let dropped: Vec<BufferedFrame> = silence.split_off(kept_count);
            let seed_start = dropped.len().saturating_sub(self.ring_capacity);
            let ring = Self::seed_ring(dropped.into_iter().skip(seed_start).collect());
            self.mode = GateMode::Idle {
              ring,
              speech_run: 0,
            };
            GateDecision::Close { frames: kept }
          } else {
            self.mode = GateMode::Active { silence };
            GateDecision::Pending
          }
        }
      }
    }
  }

  pub fn flush(&mut self) -> GateDecision {
    match self.take_mode() {
      GateMode::Active { silence } => {
        let kept_count = self.trailing_trim_frames.min(silence.len());
        let kept: Vec<GateFrame> = silence
          .into_iter()
          .take(kept_count)
          .map(BufferedFrame::into_gate)
          .collect();
        self.mode = GateMode::Idle {
          ring: VecDeque::new(),
          speech_run: 0,
        };
        GateDecision::Close { frames: kept }
      }
      _ => {
        self.mode = GateMode::Idle {
          ring: VecDeque::new(),
          speech_run: 0,
        };
        GateDecision::Idle
      }
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  fn frame(marker: u8) -> Vec<u8> {
    vec![marker; 4]
  }

  fn speech_gate() -> VadGate {
    VadGate::new(VadConfig::default()).unwrap()
  }

  fn fast_config() -> VadConfig {
    VadConfig {
      frame_ms: 20,
      aggressiveness: 2,
      pre_roll_ms: 20,
      speech_start_ms: 20,
      silence_ms: 700,
      min_utterance_ms: 20,
      rms_floor: 0.008,
      trailing_trim_ms: 200,
    }
  }

  fn flat_frames(frames: &[GateFrame]) -> Vec<u8> {
    frames.iter().map(|frame| frame.data[0]).collect()
  }

  #[test]
  fn config_defaults_and_validation() {
    let config = VadConfig::default();
    assert_eq!(config.frame_ms, 20);
    assert_eq!(config.aggressiveness, 2);
    assert_eq!(config.pre_roll_frames(), 20);
    assert_eq!(config.speech_start_frames(), 5);
    assert_eq!(config.silence_frames(), 35);
    assert_eq!(config.min_utterance_frames(), 15);
    assert_eq!(config.trailing_trim_frames(), 10);
    assert!(config.validate().is_ok());

    let bad = [
      VadConfig {
        frame_ms: 15,
        ..VadConfig::default()
      },
      VadConfig {
        aggressiveness: 4,
        ..VadConfig::default()
      },
      VadConfig {
        pre_roll_ms: 0,
        ..VadConfig::default()
      },
      VadConfig {
        trailing_trim_ms: 800,
        ..VadConfig::default()
      },
      VadConfig {
        rms_floor: -0.1,
        ..VadConfig::default()
      },
      VadConfig {
        pre_roll_ms: 410,
        ..VadConfig::default()
      },
      VadConfig {
        min_utterance_ms: 80,
        ..VadConfig::default()
      },
      VadConfig {
        pre_roll_ms: 120_000,
        ..VadConfig::default()
      },
    ];
    for config in bad {
      assert!(config.validate().is_err());
    }
  }

  #[test]
  fn rms_level_and_dbfs_handle_all_formats() {
    assert_eq!(
      rms_dbfs(SampleFormat::S16Le, &[0, 0, 0, 0]),
      SILENCE_FLOOR_DBFS
    );
    let half_s16 = 16_384i16.to_le_bytes();
    assert!((rms_level(SampleFormat::S16Le, &half_s16) - 0.5).abs() < 0.001);
    let level = rms_dbfs(SampleFormat::S16Le, &half_s16);
    assert!((level - (-6.0206)).abs() < 0.01, "level={level}");

    let half_s24 = 4_194_304i32.to_le_bytes();
    let level = rms_dbfs(SampleFormat::S24Le, &half_s24[..3]);
    assert!((level - (-6.0206)).abs() < 0.01, "level={level}");

    let half_s32 = 1_073_741_824i32.to_le_bytes();
    let level = rms_dbfs(SampleFormat::S32Le, &half_s32);
    assert!((level - (-6.0206)).abs() < 0.01, "level={level}");

    let half_float = 0.5f32.to_le_bytes();
    let level = rms_dbfs(SampleFormat::Float32Le, &half_float);
    assert!((level - (-6.0206)).abs() < 0.01, "level={level}");
    let nan = f32::NAN.to_le_bytes();
    assert_eq!(rms_dbfs(SampleFormat::Float32Le, &nan), SILENCE_FLOOR_DBFS);
  }

  #[test]
  fn webrtc_detector_box_resamples_native_frames_to_16k_mono() {
    let spec = SampleSpec {
      format: SampleFormat::S16Le,
      channels: 2,
      rate: 44100,
    };
    let detector = WebrtcVad::new(spec, 20, 2).unwrap();
    let mut frame_bytes = Vec::new();
    for _ in 0..(44100 * 20 / 1000) {
      frame_bytes.extend_from_slice(&1000i16.to_le_bytes());
      frame_bytes.extend_from_slice(&1000i16.to_le_bytes());
    }
    let samples = detector.resample_frame(&frame_bytes);
    assert_eq!(samples.len(), 320);
    assert!(samples.iter().all(|sample| (998..=1000).contains(sample)));

    let mono_spec = SampleSpec {
      format: SampleFormat::S16Le,
      channels: 1,
      rate: 16_000,
    };
    let mut mono_detector = WebrtcVad::new(mono_spec, 20, 2).unwrap();
    let silence = vec![0u8; 640];
    assert!(!mono_detector.is_speech(&silence).unwrap());
    let partial = vec![0u8; 200];
    assert_eq!(mono_detector.resample_frame(&partial).len(), 320);

    let up_spec = SampleSpec {
      format: SampleFormat::S16Le,
      channels: 1,
      rate: 8000,
    };
    let upsampler = WebrtcVad::new(up_spec, 20, 2).unwrap();
    let mut eight_k = Vec::new();
    for _ in 0..160 {
      eight_k.extend_from_slice(&1234i16.to_le_bytes());
    }
    let up = upsampler.resample_frame(&eight_k);
    assert_eq!(up.len(), 320);
    assert_eq!(up[0], 1234);
    assert_eq!(up[1], 1234);
    assert_eq!(up[319], 1234);
  }

  #[test]
  fn background_noise_with_high_energy_is_never_saved() {
    let mut gate = speech_gate();
    for marker in 0..500u16 {
      let decision = gate.push(frame((marker % 250) as u8), false, 0.5);
      assert_eq!(decision, GateDecision::Idle);
    }
    assert!(!gate.is_active());
  }

  #[test]
  fn confirmed_speech_emits_pre_roll_and_trims_trailing_silence() {
    let mut gate = speech_gate();
    for index in 0..30u8 {
      assert_eq!(gate.push(frame(index), false, 0.0), GateDecision::Idle);
    }
    for offset in 0..5u8 {
      let expected = if offset < 4 {
        GateDecision::Idle
      } else {
        GateDecision::Pending
      };
      assert_eq!(gate.push(frame(30 + offset), true, 0.25), expected);
    }
    let mut start_frames = Vec::new();
    for offset in 5..15u8 {
      match gate.push(frame(30 + offset), true, 0.25) {
        GateDecision::Pending if offset < 14 => {}
        GateDecision::Start { frames } => start_frames = frames,
        other => panic!("unexpected decision: {other:?}"),
      }
    }
    assert_eq!(start_frames.len(), 35);
    assert_eq!(start_frames.first().unwrap().index, 10);
    assert_eq!(start_frames.last().unwrap().index, 44);
    assert_eq!(flat_frames(&start_frames).len(), 35);

    let mut close_frames = Vec::new();
    for offset in 0..35u8 {
      match gate.push(frame(45 + offset), false, 0.0) {
        GateDecision::Pending if offset < 34 => {}
        GateDecision::Close { frames } => close_frames = frames,
        other => panic!("unexpected decision at offset {offset}: {other:?}"),
      }
    }
    assert_eq!(close_frames.len(), 10);
    assert_eq!(close_frames.first().unwrap().index, 45);
    assert_eq!(close_frames.last().unwrap().index, 54);
    assert_eq!(flat_frames(&close_frames), (45..55).collect::<Vec<u8>>());
    assert!(!gate.is_active());
  }

  #[test]
  fn short_blip_is_discarded_without_start_or_write() {
    let mut gate = speech_gate();
    for offset in 0..5u8 {
      let expected = if offset < 4 {
        GateDecision::Idle
      } else {
        GateDecision::Pending
      };
      assert_eq!(gate.push(frame(offset), true, 0.25), expected);
    }
    let mut saw_start = false;
    for offset in 0..35u8 {
      let decision = gate.push(frame(10 + offset), false, 0.0);
      if matches!(
        decision,
        GateDecision::Start { .. } | GateDecision::Write { .. } | GateDecision::Close { .. }
      ) {
        saw_start = true;
      }
    }
    assert!(!saw_start);
    assert!(!gate.is_active());
  }

  #[test]
  fn quiet_candidate_below_rms_floor_is_discarded() {
    let mut gate = speech_gate();
    for offset in 0..20u8 {
      let decision = gate.push(frame(offset), true, 0.001);
      assert!(
        matches!(decision, GateDecision::Pending | GateDecision::Idle),
        "unexpected decision: {decision:?}"
      );
    }
  }

  #[test]
  fn pause_shorter_than_silence_flushes_held_frames_on_resume() {
    let mut gate = VadGate::new(fast_config()).unwrap();
    assert!(matches!(
      gate.push(frame(0), true, 0.25),
      GateDecision::Start { .. }
    ));
    for offset in 1..4u8 {
      assert_eq!(gate.push(frame(offset), false, 0.0), GateDecision::Pending);
    }
    match gate.push(frame(4), true, 0.25) {
      GateDecision::Write { frames } => {
        assert_eq!(flat_frames(&frames), vec![1, 2, 3, 4]);
        assert_eq!(frames.first().unwrap().index, 1);
        assert_eq!(frames.last().unwrap().index, 4);
      }
      other => panic!("expected write, got {other:?}"),
    }
    match gate.flush() {
      GateDecision::Close { frames } => assert!(frames.is_empty()),
      other => panic!("expected close, got {other:?}"),
    }
  }

  #[test]
  fn flush_keeps_only_trailing_trim_of_held_silence() {
    let mut gate = VadGate::new(fast_config()).unwrap();
    assert!(matches!(
      gate.push(frame(0), true, 0.25),
      GateDecision::Start { .. }
    ));
    for offset in 1..=20u8 {
      assert_eq!(gate.push(frame(offset), false, 0.0), GateDecision::Pending);
    }
    match gate.flush() {
      GateDecision::Close { frames } => {
        assert_eq!(flat_frames(&frames), (1..=10).collect::<Vec<u8>>());
        assert_eq!(frames.first().unwrap().index, 1);
        assert_eq!(frames.last().unwrap().index, 10);
      }
      other => panic!("expected close, got {other:?}"),
    }
    assert!(!gate.is_active());
  }
  #[test]
  fn speech_rms_floor_ignores_silent_pre_roll_frames() {
    let mut gate = speech_gate();
    for marker in 0..25u8 {
      assert_eq!(gate.push(frame(marker), false, 0.0), GateDecision::Idle);
    }
    let mut start = None;
    for offset in 0..15u8 {
      let decision = gate.push(frame(100 + offset), true, 0.010);
      match decision {
        GateDecision::Idle | GateDecision::Pending => {}
        GateDecision::Start { frames } => start = Some(frames),
        other => panic!("unexpected decision: {other:?}"),
      }
    }
    let frames = start.expect("speech at RMS 0.010 should pass the 0.008 floor");
    assert_eq!(frames.len(), 35);
    assert_eq!(frames.first().unwrap().index, 5);
    // 20 pre-roll silence frames plus 15 speech frames = 35 frames.
  }

  #[test]
  fn webrtc_detector_classifies_tone_frames_for_supported_formats_and_rates() {
    fn encode_tone(spec: SampleSpec, frame_ms: u32) -> Vec<u8> {
      let frames = spec.frames_for_ms(frame_ms) as usize;
      let channels = spec.channels as usize;
      let mut bytes = Vec::new();
      for frame_index in 0..frames {
        let phase = 2.0 * std::f32::consts::PI * 440.0 * frame_index as f32 / spec.rate as f32;
        let value = phase.sin() * 0.25;
        for _ in 0..channels {
          match spec.format {
            SampleFormat::S16Le => {
              let sample = (value * 32_767.0) as i16;
              bytes.extend_from_slice(&sample.to_le_bytes());
            }
            SampleFormat::S24Le => {
              let sample = (value * 8_388_607.0) as i32;
              let raw = sample.to_le_bytes();
              bytes.extend_from_slice(&raw[..3]);
            }
            SampleFormat::S32Le => {
              let sample = (value * 2_147_483_647.0) as i32;
              bytes.extend_from_slice(&sample.to_le_bytes());
            }
            SampleFormat::Float32Le => bytes.extend_from_slice(&value.to_le_bytes()),
          }
        }
      }
      bytes
    }

    let specs = [
      SampleSpec {
        format: SampleFormat::S16Le,
        channels: 1,
        rate: 16_000,
      },
      SampleSpec {
        format: SampleFormat::S24Le,
        channels: 1,
        rate: 16_000,
      },
      SampleSpec {
        format: SampleFormat::S32Le,
        channels: 1,
        rate: 16_000,
      },
      SampleSpec {
        format: SampleFormat::Float32Le,
        channels: 2,
        rate: 44_100,
      },
      SampleSpec {
        format: SampleFormat::S16Le,
        channels: 1,
        rate: 48_000,
      },
      SampleSpec {
        format: SampleFormat::S16Le,
        channels: 1,
        rate: 8_000,
      },
    ];
    for spec in specs {
      let mut detector = WebrtcVad::new(spec, 20, 2).unwrap();
      let frame = encode_tone(spec, 20);
      assert!(
        detector.is_speech(&frame).unwrap(),
        "WebRTC VAD should classify 440 Hz tone as speech for {:?}",
        spec
      );
    }
  }

  #[test]
  fn webrtc_detector_rejects_deterministic_background_noise() {
    let spec = SampleSpec {
      format: SampleFormat::S16Le,
      channels: 1,
      rate: 16_000,
    };
    let mut detector = WebrtcVad::new(spec, 20, 2).unwrap();
    let mut gate = speech_gate();
    let mut state = 0x1234_5678_9abc_def0u64;
    for _ in 0..100 {
      let mut bytes = Vec::with_capacity(640);
      for _ in 0..320 {
        state = state
          .wrapping_mul(6_364_136_223_846_793_005)
          .wrapping_add(1_442_695_040_888_963_407);
        let unit = ((state >> 33) as f32 / 2_147_483_647.0) * 2.0 - 1.0;
        let sample = (unit * 0.02 * 32_767.0) as i16;
        bytes.extend_from_slice(&sample.to_le_bytes());
      }
      let rms = rms_level(spec.format, &bytes);
      let speech = detector.is_speech(&bytes).unwrap();
      let decision = gate.push(bytes, speech, rms);
      assert!(
        matches!(decision, GateDecision::Idle | GateDecision::Pending),
        "background noise must not start recording: {decision:?}"
      );
    }
  }
  #[test]
  fn vad_gate_new_rejects_invalid_config_without_panicking() {
    let invalid = VadConfig {
      frame_ms: 0,
      ..VadConfig::default()
    };
    assert!(VadGate::new(invalid).is_err());
  }
}
