use crate::pulse::SampleFormat;
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

pub const FRAME_MS: u32 = 20;
pub const PRE_ROLL_MS: u32 = 1500;
pub const POST_ROLL_MS: u32 = 1500;
pub const TRIGGER_DBFS: f64 = -50.0;
pub const RELEASE_DBFS: f64 = -55.0;
pub const SILENCE_FLOOR_DBFS: f64 = -120.0;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VadConfig {
  pub frame_ms: u32,
  pub pre_roll_ms: u32,
  pub post_roll_ms: u32,
  pub trigger_dbfs: f64,
  pub release_dbfs: f64,
}

impl Default for VadConfig {
  fn default() -> Self {
    Self {
      frame_ms: FRAME_MS,
      pre_roll_ms: PRE_ROLL_MS,
      post_roll_ms: POST_ROLL_MS,
      trigger_dbfs: TRIGGER_DBFS,
      release_dbfs: RELEASE_DBFS,
    }
  }
}

impl VadConfig {
  pub fn validate(&self) -> Result<()> {
    if self.frame_ms == 0 {
      bail!("VAD frame_ms must be greater than zero");
    }
    if self.pre_roll_ms == 0 || self.post_roll_ms == 0 {
      bail!("VAD pre-roll and post-roll must be greater than zero");
    }
    if self.release_dbfs > self.trigger_dbfs {
      bail!("VAD release threshold must not be higher than trigger threshold");
    }
    Ok(())
  }

  pub fn pre_roll_frames(&self) -> usize {
    (((self.pre_roll_ms as u64 + self.frame_ms as u64 / 2) / self.frame_ms as u64).max(1)) as usize
  }

  pub fn post_roll_frames(&self) -> usize {
    (((self.post_roll_ms as u64 + self.frame_ms as u64 / 2) / self.frame_ms as u64).max(1)) as usize
  }
}

pub fn rms_dbfs(format: SampleFormat, pcm: &[u8]) -> f64 {
  let bytes_per_sample = format.bytes_per_sample() as usize;
  let sample_count = pcm.len() / bytes_per_sample;
  if sample_count == 0 {
    return SILENCE_FLOOR_DBFS;
  }

  let mut sum_squares = 0.0f64;
  for sample in pcm.chunks_exact(bytes_per_sample) {
    let value = match format {
      SampleFormat::S16Le => {
        let raw = i16::from_le_bytes([sample[0], sample[1]]);
        raw as f64 / 32_768.0
      }
      SampleFormat::S24Le => {
        let sign = if sample[2] & 0x80 != 0 { 0xFF } else { 0x00 };
        let raw = i32::from_le_bytes([sample[0], sample[1], sample[2], sign]);
        raw as f64 / 8_388_608.0
      }
      SampleFormat::S32Le => {
        let raw = i32::from_le_bytes([sample[0], sample[1], sample[2], sample[3]]);
        raw as f64 / 2_147_483_648.0
      }
      SampleFormat::Float32Le => {
        let raw = f32::from_le_bytes([sample[0], sample[1], sample[2], sample[3]]);
        if raw.is_finite() {
          raw.clamp(-1.0, 1.0) as f64
        } else {
          0.0
        }
      }
    };
    sum_squares += value * value;
  }

  let rms = (sum_squares / sample_count as f64).sqrt();
  if rms <= 1e-12 {
    SILENCE_FLOOR_DBFS
  } else {
    (20.0 * rms.log10()).max(SILENCE_FLOOR_DBFS)
  }
}

#[derive(Debug, PartialEq, Eq)]
pub enum GateDecision {
  Dropped,
  Start {
    first_frame_index: u64,
    frames: Vec<Vec<u8>>,
  },
  Continue {
    frame: Vec<u8>,
  },
  ContinueAndClose {
    frame: Vec<u8>,
  },
}

pub struct VadGate {
  config: VadConfig,
  pre_roll_frames: usize,
  post_roll_frames: usize,
  ring: VecDeque<(u64, Vec<u8>)>,
  active: bool,
  silent_frames: usize,
  next_frame_index: u64,
}

impl VadGate {
  pub fn new(config: VadConfig) -> Self {
    let pre_roll_frames = config.pre_roll_frames();
    let post_roll_frames = config.post_roll_frames();
    Self {
      config,
      pre_roll_frames,
      post_roll_frames,
      ring: VecDeque::with_capacity(pre_roll_frames),
      active: false,
      silent_frames: 0,
      next_frame_index: 0,
    }
  }

  pub fn is_active(&self) -> bool {
    self.active
  }

  pub fn push(&mut self, frame: Vec<u8>, level_dbfs: f64) -> GateDecision {
    let frame_index = self.next_frame_index;
    self.next_frame_index += 1;

    if !self.active {
      if level_dbfs >= self.config.trigger_dbfs {
        let first_frame_index = self
          .ring
          .front()
          .map(|(index, _)| *index)
          .unwrap_or(frame_index);
        let mut frames = Vec::with_capacity(self.ring.len() + 1);
        for (_, buffered) in self.ring.drain(..) {
          frames.push(buffered);
        }
        frames.push(frame);
        self.active = true;
        self.silent_frames = 0;
        GateDecision::Start {
          first_frame_index,
          frames,
        }
      } else {
        self.ring.push_back((frame_index, frame));
        while self.ring.len() > self.pre_roll_frames {
          self.ring.pop_front();
        }
        GateDecision::Dropped
      }
    } else if level_dbfs >= self.config.release_dbfs {
      self.silent_frames = 0;
      GateDecision::Continue { frame }
    } else {
      self.silent_frames += 1;
      if self.silent_frames >= self.post_roll_frames {
        self.active = false;
        self.silent_frames = 0;
        GateDecision::ContinueAndClose { frame }
      } else {
        GateDecision::Continue { frame }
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

  fn gate(pre_roll_frames: u32, post_roll_frames: u32) -> VadGate {
    VadGate::new(VadConfig {
      frame_ms: 20,
      pre_roll_ms: pre_roll_frames * 20,
      post_roll_ms: post_roll_frames * 20,
      trigger_dbfs: -50.0,
      release_dbfs: -55.0,
    })
  }

  #[test]
  fn default_config_uses_expected_window_lengths() {
    let config = VadConfig::default();
    assert_eq!(config.frame_ms, 20);
    assert_eq!(config.pre_roll_frames(), 75);
    assert_eq!(config.post_roll_frames(), 75);
    assert!(config.validate().is_ok());
  }

  #[test]
  fn idle_silence_is_dropped_and_pre_roll_kept() {
    let mut gate = gate(3, 2);
    for marker in 1..=5 {
      assert_eq!(gate.push(frame(marker), -90.0), GateDecision::Dropped);
      assert!(!gate.is_active());
    }
    let decision = gate.push(frame(6), -20.0);
    match decision {
      GateDecision::Start {
        first_frame_index,
        frames,
      } => {
        assert_eq!(first_frame_index, 2);
        let markers: Vec<u8> = frames.iter().map(|f| f[0]).collect();
        assert_eq!(markers, vec![3, 4, 5, 6]);
      }
      other => panic!("expected start, got {other:?}"),
    }
    assert!(gate.is_active());
  }

  #[test]
  fn active_segment_keeps_post_roll_then_closes() {
    let mut gate = gate(1, 2);
    assert!(matches!(
      gate.push(frame(1), -20.0),
      GateDecision::Start { .. }
    ));
    assert!(matches!(
      gate.push(frame(2), -52.0),
      GateDecision::Continue { .. }
    ));
    assert!(matches!(
      gate.push(frame(3), -56.0),
      GateDecision::Continue { .. }
    ));
    assert!(matches!(
      gate.push(frame(4), -52.0),
      GateDecision::Continue { .. }
    ));
    assert!(matches!(
      gate.push(frame(5), -56.0),
      GateDecision::Continue { .. }
    ));
    match gate.push(frame(6), -56.0) {
      GateDecision::ContinueAndClose { frame: got } => assert_eq!(got, frame(6)),
      other => panic!("expected close, got {other:?}"),
    }
    assert!(!gate.is_active());
    assert_eq!(gate.push(frame(7), -90.0), GateDecision::Dropped);
  }

  #[test]
  fn between_thresholds_does_not_trigger_but_keeps_active() {
    let mut gate = gate(2, 2);
    assert_eq!(gate.push(frame(1), -52.0), GateDecision::Dropped);
    assert!(matches!(
      gate.push(frame(2), -49.0),
      GateDecision::Start { .. }
    ));
    assert!(matches!(
      gate.push(frame(3), -52.0),
      GateDecision::Continue { .. }
    ));
  }

  #[test]
  fn rms_dbfs_handles_all_supported_formats() {
    assert_eq!(
      rms_dbfs(SampleFormat::S16Le, &[0, 0, 0, 0]),
      SILENCE_FLOOR_DBFS
    );

    let half_s16 = 16_384i16.to_le_bytes();
    let level = rms_dbfs(SampleFormat::S16Le, &half_s16);
    assert!((level - (-6.0206)).abs() < 0.01, "level={level}");

    let half_s24_bytes = 4_194_304i32.to_le_bytes();
    let level = rms_dbfs(SampleFormat::S24Le, &half_s24_bytes[..3]);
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
  fn config_rejects_bad_thresholds_and_windows() {
    let mut config = VadConfig::default();
    assert!(config.validate().is_ok());
    config.frame_ms = 0;
    assert!(config.validate().is_err());
    let config = VadConfig {
      release_dbfs: -40.0,
      ..VadConfig::default()
    };
    assert!(config.validate().is_err());
  }
}
