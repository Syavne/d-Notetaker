use crate::pulse::SampleSpec;
use anyhow::{Context, Result, bail};
use std::fs::{File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

pub const MAX_CHUNK_DURATION_MS: u64 = 300_000;
pub const MAX_CHUNK_BYTES: u64 = 256 * 1024 * 1024;
pub const FLUSH_INTERVAL: Duration = Duration::from_secs(2);
const BUFFER_LIMIT: usize = 64 * 1024;
const WAV_HEADER_BYTES: u64 = 44;

pub struct WavChunkWriter {
  path: PathBuf,
  file: File,
  spec: SampleSpec,
  flushed_bytes: u64,
  buffer: Vec<u8>,
  last_sync: Instant,
}

impl WavChunkWriter {
  pub fn create(path: &Path, spec: SampleSpec) -> Result<Self> {
    if let Some(parent) = path.parent() {
      std::fs::create_dir_all(parent)
        .with_context(|| format!("create chunk directory {}", parent.display()))?;
    }
    let mut file = OpenOptions::new()
      .write(true)
      .create_new(true)
      .open(path)
      .with_context(|| format!("create WAV chunk {}", path.display()))?;
    let header = header_bytes(&spec, 0)?;
    file
      .write_all(&header)
      .with_context(|| format!("write WAV header to {}", path.display()))?;
    Ok(Self {
      path: path.to_path_buf(),
      file,
      spec,
      flushed_bytes: 0,
      buffer: Vec::with_capacity(BUFFER_LIMIT),
      last_sync: Instant::now(),
    })
  }

  pub fn path(&self) -> &Path {
    &self.path
  }

  pub fn data_bytes(&self) -> u64 {
    self.flushed_bytes + self.buffer.len() as u64
  }

  pub fn write_pcm(&mut self, pcm: &[u8]) -> Result<()> {
    let block_align = self.spec.block_align() as usize;
    if !pcm.len().is_multiple_of(block_align) {
      bail!(
        "PCM data of {} bytes is not aligned to {} byte frames",
        pcm.len(),
        block_align
      );
    }
    if pcm.is_empty() {
      return Ok(());
    }
    self.buffer.extend_from_slice(pcm);
    if self.buffer.len() >= BUFFER_LIMIT {
      self.flush_to_disk(false)?;
    }
    if self.last_sync.elapsed() >= FLUSH_INTERVAL {
      self.flush_to_disk(true)?;
    }
    Ok(())
  }

  pub fn flush_and_sync(&mut self) -> Result<()> {
    self.flush_to_disk(true)
  }

  pub fn finish(mut self) -> Result<u64> {
    self.flush_to_disk(true)?;
    Ok(self.flushed_bytes)
  }

  fn flush_to_disk(&mut self, sync: bool) -> Result<()> {
    if !self.buffer.is_empty() {
      self
        .file
        .seek(SeekFrom::End(0))
        .with_context(|| format!("seek WAV chunk {}", self.path.display()))?;
      self
        .file
        .write_all(&self.buffer)
        .with_context(|| format!("append WAV chunk {}", self.path.display()))?;
      self.flushed_bytes += self.buffer.len() as u64;
      self.buffer.clear();
    }

    let header = header_bytes(&self.spec, self.flushed_bytes)?;
    self
      .file
      .seek(SeekFrom::Start(0))
      .with_context(|| format!("seek WAV header {}", self.path.display()))?;
    self
      .file
      .write_all(&header)
      .with_context(|| format!("update WAV header {}", self.path.display()))?;
    self
      .file
      .seek(SeekFrom::Start(WAV_HEADER_BYTES + self.flushed_bytes))
      .with_context(|| format!("seek WAV data end {}", self.path.display()))?;
    if sync {
      self
        .file
        .sync_data()
        .with_context(|| format!("sync WAV chunk {}", self.path.display()))?;
      self.last_sync = Instant::now();
    }
    Ok(())
  }
}

impl Drop for WavChunkWriter {
  fn drop(&mut self) {
    if !self.buffer.is_empty() {
      let _ = self.flush_to_disk(true);
    }
  }
}

fn header_bytes(spec: &SampleSpec, data_len: u64) -> Result<[u8; 44]> {
  let riff_size = data_len
    .checked_add(36)
    .ok_or_else(|| anyhow::anyhow!("WAV size overflow"))?;
  if riff_size > u32::MAX as u64 || data_len > u32::MAX as u64 {
    bail!("WAV chunk exceeds the 4 GiB RIFF limit");
  }
  let channels = spec.channels;
  let rate = spec.rate;
  let block_align = spec.block_align();
  let block_align_u16 = u16::try_from(block_align)
    .map_err(|_| anyhow::anyhow!("WAV block alignment exceeds 16-bit header field"))?;
  let byte_rate = rate
    .checked_mul(block_align)
    .ok_or_else(|| anyhow::anyhow!("WAV byte rate overflow"))?;

  let mut header = [0u8; 44];
  header[0..4].copy_from_slice(b"RIFF");
  header[4..8].copy_from_slice(&(riff_size as u32).to_le_bytes());
  header[8..12].copy_from_slice(b"WAVE");
  header[12..16].copy_from_slice(b"fmt ");
  header[16..20].copy_from_slice(&16u32.to_le_bytes());
  header[20..22].copy_from_slice(&spec.format.wav_format_tag().to_le_bytes());
  header[22..24].copy_from_slice(&channels.to_le_bytes());
  header[24..28].copy_from_slice(&rate.to_le_bytes());
  header[28..32].copy_from_slice(&byte_rate.to_le_bytes());
  header[32..34].copy_from_slice(&block_align_u16.to_le_bytes());
  header[34..36].copy_from_slice(&spec.format.bits_per_sample().to_le_bytes());
  header[36..40].copy_from_slice(b"data");
  header[40..44].copy_from_slice(&(data_len as u32).to_le_bytes());
  Ok(header)
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::pulse::SampleFormat;
  use std::fs;
  use std::sync::atomic::{AtomicU64, Ordering};

  static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

  fn temp_dir(tag: &str) -> PathBuf {
    let n = NEXT_TEMP.fetch_add(1, Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!(
      "dnotetaker-wav-{}-{}-{}",
      std::process::id(),
      tag,
      n
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
  }

  fn parse_header(bytes: &[u8]) -> (u16, u16, u32, u32, u16, u16, u32) {
    assert_eq!(&bytes[0..4], b"RIFF");
    assert_eq!(&bytes[8..12], b"WAVE");
    assert_eq!(&bytes[12..16], b"fmt ");
    assert_eq!(&bytes[36..40], b"data");
    (
      u16::from_le_bytes([bytes[20], bytes[21]]),
      u16::from_le_bytes([bytes[22], bytes[23]]),
      u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]),
      u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]),
      u16::from_le_bytes([bytes[32], bytes[33]]),
      u16::from_le_bytes([bytes[34], bytes[35]]),
      u32::from_le_bytes([bytes[40], bytes[41], bytes[42], bytes[43]]),
    )
  }

  #[test]
  fn writes_valid_wav_header_and_updates_it_on_sync() {
    let dir = temp_dir("header");
    let path = dir.join("chunk.wav");
    let spec = SampleSpec {
      format: SampleFormat::S16Le,
      channels: 2,
      rate: 44100,
    };
    let mut writer = WavChunkWriter::create(&path, spec).unwrap();
    let initial = fs::read(&path).unwrap();
    assert_eq!(initial.len(), 44);
    let (tag, channels, rate, byte_rate, align, bits, data_len) = parse_header(&initial);
    assert_eq!(
      (tag, channels, rate, byte_rate, align, bits, data_len),
      (1, 2, 44100, 176400, 4, 16, 0)
    );

    let pcm = vec![7u8; 4000];
    writer.write_pcm(&pcm).unwrap();
    writer.flush_and_sync().unwrap();
    let bytes = fs::read(&path).unwrap();
    assert_eq!(bytes.len(), 44 + 4000);
    assert_eq!(&bytes[44..], &pcm[..]);
    assert_eq!(&bytes[0..4], b"RIFF");
    assert_eq!(
      u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
      4036
    );
    let (_, _, _, _, _, _, data_len) = parse_header(&bytes);
    assert_eq!(data_len, 4000);
    let finished = writer.finish().unwrap();
    assert_eq!(finished, 4000);
    assert_eq!(fs::read(&path).unwrap(), bytes);
    fs::remove_dir_all(dir).unwrap();
  }

  #[test]
  fn float_format_uses_ieee_float_tag() {
    let dir = temp_dir("float");
    let path = dir.join("chunk.wav");
    let spec = SampleSpec {
      format: SampleFormat::Float32Le,
      channels: 1,
      rate: 48000,
    };
    let mut writer = WavChunkWriter::create(&path, spec).unwrap();
    writer.write_pcm(&[0u8; 16]).unwrap();
    writer.finish().unwrap();
    let bytes = fs::read(&path).unwrap();
    let (tag, channels, rate, byte_rate, align, bits, data_len) = parse_header(&bytes);
    assert_eq!(
      (tag, channels, rate, byte_rate, align, bits, data_len),
      (3, 1, 48000, 192000, 4, 32, 16)
    );
    fs::remove_dir_all(dir).unwrap();
  }

  #[test]
  fn rejects_unaligned_pcm_and_existing_path() {
    let dir = temp_dir("errors");
    let path = dir.join("chunk.wav");
    let spec = SampleSpec {
      format: SampleFormat::S16Le,
      channels: 2,
      rate: 44100,
    };
    let mut writer = WavChunkWriter::create(&path, spec).unwrap();
    assert!(writer.write_pcm(&[0u8; 3]).is_err());
    assert!(WavChunkWriter::create(&path, spec).is_err());
    drop(writer);
    fs::remove_dir_all(dir).unwrap();
  }

  #[test]
  fn header_rejects_riff_overflow() {
    let spec = SampleSpec {
      format: SampleFormat::S16Le,
      channels: 2,
      rate: 44100,
    };
    assert!(header_bytes(&spec, u32::MAX as u64).is_err());
    assert!(header_bytes(&spec, 1024).is_ok());
  }
}
