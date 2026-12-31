use anyhow::{Context, Result, anyhow, bail};
use serde::Deserialize;
use std::process::Command;
use std::sync::Arc;

pub const VIRTUAL_SINK_NAME: &str = "DNotetakerSink";
pub const VIRTUAL_SINK_DESCRIPTION: &str = "d-Notetaker-Virtual-Sink";
const LOOPBACK_LATENCY_MSEC: u32 = 20;
pub const MAX_SAMPLE_RATE: u32 = 384_000;
pub const MAX_CHANNELS: u16 = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SampleFormat {
  S16Le,
  S24Le,
  S32Le,
  Float32Le,
}

impl SampleFormat {
  pub fn parse(value: &str) -> Option<Self> {
    match value {
      "s16le" => Some(Self::S16Le),
      "s24le" => Some(Self::S24Le),
      "s32le" => Some(Self::S32Le),
      "float32le" => Some(Self::Float32Le),
      _ => None,
    }
  }

  pub fn as_str(self) -> &'static str {
    match self {
      Self::S16Le => "s16le",
      Self::S24Le => "s24le",
      Self::S32Le => "s32le",
      Self::Float32Le => "float32le",
    }
  }

  pub fn bytes_per_sample(self) -> u32 {
    match self {
      Self::S16Le => 2,
      Self::S24Le => 3,
      Self::S32Le | Self::Float32Le => 4,
    }
  }

  pub fn bits_per_sample(self) -> u16 {
    self.bytes_per_sample() as u16 * 8
  }

  pub fn wav_format_tag(self) -> u16 {
    match self {
      Self::Float32Le => 3,
      _ => 1,
    }
  }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SampleSpec {
  pub format: SampleFormat,
  pub channels: u16,
  pub rate: u32,
}

impl SampleSpec {
  pub fn parse(value: &str) -> Result<Self> {
    let parts: Vec<&str> = value.split_whitespace().collect();
    if parts.len() != 3 {
      bail!("invalid PulseAudio sample specification: {value:?}");
    }
    let format = SampleFormat::parse(parts[0])
      .ok_or_else(|| anyhow!("unsupported sample format: {}", parts[0]))?;
    let channels_text = parts[1].strip_suffix("ch").unwrap_or(parts[1]);
    let channels: u16 = channels_text
      .parse()
      .with_context(|| format!("invalid channel count in {value:?}"))?;
    let rate_text = parts[2].strip_suffix("Hz").unwrap_or(parts[2]);
    let rate: u32 = rate_text
      .parse()
      .with_context(|| format!("invalid sample rate in {value:?}"))?;
    let spec = Self {
      format,
      channels,
      rate,
    };
    spec.validate()?;
    Ok(spec)
  }

  pub fn validate(&self) -> Result<()> {
    if self.channels == 0 || self.channels > MAX_CHANNELS {
      bail!(
        "unsupported channel count {} (allowed 1-{MAX_CHANNELS})",
        self.channels
      );
    }
    if self.rate == 0 || self.rate > MAX_SAMPLE_RATE {
      bail!(
        "unsupported sample rate {} Hz (allowed 1-{MAX_SAMPLE_RATE})",
        self.rate
      );
    }
    Ok(())
  }

  pub fn block_align(&self) -> u32 {
    self.channels as u32 * self.format.bytes_per_sample()
  }

  pub fn frames_for_ms(&self, ms: u32) -> u64 {
    ((self.rate as u64 * ms as u64) + 500) / 1000
  }

  pub fn frame_bytes_for_ms(&self, ms: u32) -> usize {
    usize::try_from(self.frames_for_ms(ms).max(1))
      .unwrap_or(usize::MAX)
      .saturating_mul(self.block_align() as usize)
  }

  pub fn text(&self) -> String {
    format!(
      "{} {}ch {}Hz",
      self.format.as_str(),
      self.channels,
      self.rate
    )
  }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceKind {
  Input,
  Output,
}

impl DeviceKind {
  pub fn as_str(self) -> &'static str {
    match self {
      Self::Input => "input",
      Self::Output => "output",
    }
  }

  pub fn short_label(self) -> &'static str {
    match self {
      Self::Input => "IN",
      Self::Output => "OUT",
    }
  }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Device {
  pub name: String,
  pub description: String,
  pub kind: DeviceKind,
  pub sample_spec: Option<SampleSpec>,
  pub raw_sample_spec: String,
  pub is_virtual_sink: bool,
}

impl Device {
  pub fn sample_spec(&self) -> Result<SampleSpec> {
    let spec = self.sample_spec.ok_or_else(|| {
      anyhow!(
        "unsupported sample format for {}: {}",
        self.description,
        self.raw_sample_spec
      )
    })?;
    spec.validate()?;
    Ok(spec)
  }

  pub fn is_supported(&self) -> bool {
    self.sample_spec.is_some_and(|spec| spec.validate().is_ok())
  }

  pub fn spec_text(&self) -> String {
    match self.sample_spec {
      Some(spec) => spec.text(),
      None => format!("unsupported ({})", self.raw_sample_spec),
    }
  }
}

#[derive(Debug, Deserialize)]
struct RawSource {
  name: String,
  #[serde(default)]
  description: String,
  sample_specification: String,
  #[serde(default)]
  monitor_source: String,
}

#[derive(Debug, Deserialize)]
struct RawSink {
  name: String,
  #[serde(default)]
  description: String,
  sample_specification: String,
  #[serde(default)]
  monitor_source: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModuleInfo {
  pub id: u32,
  pub name: String,
  pub args: String,
}

impl ModuleInfo {
  pub fn has_arg(&self, key: &str, value: &str) -> bool {
    let needle = format!("{key}={value}");
    self
      .args
      .split_whitespace()
      .any(|token| token == needle || token.starts_with(&format!("{needle}\"")))
  }
}

type Runner = Arc<dyn Fn(&[String]) -> Result<String> + Send + Sync>;

#[derive(Clone)]
pub struct Pulse {
  runner: Runner,
}

impl Pulse {
  pub fn system() -> Self {
    Self::with_runner(run_pactl)
  }

  pub fn with_runner<F>(runner: F) -> Self
  where
    F: Fn(&[String]) -> Result<String> + Send + Sync + 'static,
  {
    Self {
      runner: Arc::new(runner),
    }
  }

  pub fn run(&self, args: &[&str]) -> Result<String> {
    let owned: Vec<String> = args.iter().map(|arg| (*arg).to_string()).collect();
    (self.runner)(&owned).with_context(|| format!("pactl {}", args.join(" ")))
  }

  pub fn list_devices(&self) -> Result<Vec<Device>> {
    let sources_json = self.run(&["-f", "json", "list", "sources"])?;
    let sinks_json = self.run(&["-f", "json", "list", "sinks"])?;
    let sources: Vec<RawSource> =
      serde_json::from_str(&sources_json).context("parse pactl sources JSON")?;
    let sinks: Vec<RawSink> =
      serde_json::from_str(&sinks_json).context("parse pactl sinks JSON")?;

    let mut inputs = Vec::new();
    for source in sources {
      if !source.monitor_source.is_empty() || source.name.ends_with(".monitor") {
        continue;
      }
      let description = if source.description.is_empty() {
        source.name.clone()
      } else {
        source.description.clone()
      };
      let sample_spec = SampleSpec::parse(&source.sample_specification).ok();
      inputs.push(Device {
        name: source.name,
        description,
        kind: DeviceKind::Input,
        sample_spec,
        raw_sample_spec: source.sample_specification,
        is_virtual_sink: false,
      });
    }

    let mut outputs = Vec::new();
    for sink in sinks {
      let monitor_name = if sink.monitor_source.is_empty() {
        format!("{}.monitor", sink.name)
      } else {
        sink.monitor_source
      };
      let description = if sink.description.is_empty() {
        sink.name.clone()
      } else {
        sink.description.clone()
      };
      let sample_spec = SampleSpec::parse(&sink.sample_specification).ok();
      outputs.push(Device {
        name: monitor_name,
        description,
        kind: DeviceKind::Output,
        sample_spec,
        raw_sample_spec: sink.sample_specification,
        is_virtual_sink: sink.name == VIRTUAL_SINK_NAME,
      });
    }

    inputs.sort_by(|a, b| {
      a.description
        .to_lowercase()
        .cmp(&b.description.to_lowercase())
        .then_with(|| a.name.cmp(&b.name))
    });
    outputs.sort_by(|a, b| {
      b.is_virtual_sink
        .cmp(&a.is_virtual_sink)
        .then_with(|| {
          a.description
            .to_lowercase()
            .cmp(&b.description.to_lowercase())
        })
        .then_with(|| a.name.cmp(&b.name))
    });
    inputs.extend(outputs);
    Ok(inputs)
  }

  pub fn default_sink(&self) -> Result<String> {
    let name = self.run(&["get-default-sink"])?.trim().to_string();
    if name.is_empty() {
      bail!("pactl returned an empty default sink name");
    }
    Ok(name)
  }

  pub fn list_modules(&self) -> Result<Vec<ModuleInfo>> {
    let output = self.run(&["list", "short", "modules"])?;
    let mut modules = Vec::new();
    for line in output.lines() {
      if line.trim().is_empty() {
        continue;
      }
      let mut parts = line.splitn(3, '\t');
      let Some(id_text) = parts.next() else {
        continue;
      };
      let Some(name) = parts.next() else {
        continue;
      };
      let args = parts.next().unwrap_or("").trim().to_string();
      let Ok(id) = id_text.trim().parse::<u32>() else {
        continue;
      };
      modules.push(ModuleInfo {
        id,
        name: name.trim().to_string(),
        args,
      });
    }
    Ok(modules)
  }

  pub fn load_module(&self, module: &str, args: &[&str]) -> Result<u32> {
    let mut command_args = vec!["load-module".to_string(), module.to_string()];
    command_args.extend(args.iter().map(|arg| (*arg).to_string()));
    let borrowed: Vec<&str> = command_args.iter().map(String::as_str).collect();
    let output = self.run(&borrowed)?;
    output
      .trim()
      .parse::<u32>()
      .with_context(|| format!("parse module id from pactl output: {output:?}"))
  }

  pub fn unload_module(&self, id: u32) -> Result<()> {
    let id_text = id.to_string();
    self.run(&["unload-module", &id_text])?;
    Ok(())
  }
}

fn run_pactl(args: &[String]) -> Result<String> {
  let output = Command::new("pactl")
    .args(args)
    .output()
    .context("run pactl (is PulseAudio/PipeWire-Pulse installed?)")?;
  if !output.status.success() {
    let stderr = String::from_utf8_lossy(&output.stderr);
    bail!("pactl failed: {}", stderr.trim());
  }
  Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

pub struct VirtualSink {
  pulse: Pulse,
  sink_module: Option<u32>,
  loopback_module: Option<u32>,
}

impl VirtualSink {
  pub fn ensure(pulse: &Pulse) -> Result<Self> {
    let modules = pulse.list_modules()?;
    let monitor_source = format!("{VIRTUAL_SINK_NAME}.monitor");
    let stale_loopbacks: Vec<u32> = modules
      .iter()
      .filter(|module| {
        module.name == "module-loopback" && module.has_arg("source", &monitor_source)
      })
      .map(|module| module.id)
      .collect();

    let existing_sink = modules
      .iter()
      .find(|module| {
        module.name == "module-null-sink" && module.has_arg("sink_name", VIRTUAL_SINK_NAME)
      })
      .map(|module| module.id);

    let sink_created = existing_sink.is_none();
    let sink_module = match existing_sink {
      Some(id) => id,
      None => {
        let description_arg =
          format!("sink_properties=device.description={VIRTUAL_SINK_DESCRIPTION}");
        pulse
          .load_module(
            "module-null-sink",
            &[&format!("sink_name={VIRTUAL_SINK_NAME}"), &description_arg],
          )
          .context("load module-null-sink for DNotetakerSink")?
      }
    };

    let default_sink = match pulse.default_sink() {
      Ok(name) => name,
      Err(error) => {
        if sink_created {
          let _ = pulse.unload_module(sink_module);
        }
        return Err(error);
      }
    };

    let loopback_module = if default_sink == VIRTUAL_SINK_NAME {
      for id in stale_loopbacks {
        let _ = pulse.unload_module(id);
      }
      None
    } else {
      match pulse.load_module(
        "module-loopback",
        &[
          &format!("source={monitor_source}"),
          &format!("sink={default_sink}"),
          &format!("latency_msec={LOOPBACK_LATENCY_MSEC}"),
        ],
      ) {
        Ok(id) => {
          for stale in stale_loopbacks {
            let _ = pulse.unload_module(stale);
          }
          Some(id)
        }
        Err(error) => {
          if sink_created {
            let _ = pulse.unload_module(sink_module);
          }
          return Err(error.context("load module-loopback for DNotetakerSink monitor"));
        }
      }
    };

    Ok(Self {
      pulse: pulse.clone(),
      sink_module: Some(sink_module),
      loopback_module,
    })
  }

  pub fn teardown(&mut self) -> Result<()> {
    let mut first_error = None;
    if let Some(id) = self.loopback_module.take()
      && let Err(error) = self.pulse.unload_module(id)
    {
      first_error.get_or_insert(error);
    }
    if let Some(id) = self.sink_module.take()
      && let Err(error) = self.pulse.unload_module(id)
    {
      first_error.get_or_insert(error);
    }
    match first_error {
      Some(error) => Err(error),
      None => Ok(()),
    }
  }
}

impl Drop for VirtualSink {
  fn drop(&mut self) {
    let _ = self.teardown();
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use std::sync::{Arc, Mutex};

  #[test]
  fn sample_spec_parses_and_computes_layout() {
    let stereo = SampleSpec::parse("s16le 2ch 44100Hz").unwrap();
    assert_eq!(stereo.format, SampleFormat::S16Le);
    assert_eq!(stereo.channels, 2);
    assert_eq!(stereo.rate, 44100);
    assert_eq!(stereo.block_align(), 4);
    assert_eq!(stereo.frames_for_ms(20), 882);
    assert_eq!(stereo.frame_bytes_for_ms(20), 3528);
    assert_eq!(stereo.text(), "s16le 2ch 44100Hz");

    let mono = SampleSpec::parse("s16le 1ch 16000Hz").unwrap();
    assert_eq!(mono.frames_for_ms(20), 320);
    assert_eq!(mono.frame_bytes_for_ms(20), 640);

    let float = SampleSpec::parse("float32le 2ch 48000Hz").unwrap();
    assert_eq!(float.format, SampleFormat::Float32Le);
    assert_eq!(float.block_align(), 8);
    assert_eq!(float.format.wav_format_tag(), 3);

    assert!(SampleSpec::parse("s16le 2ch").is_err());
    assert!(SampleSpec::parse("u8 2ch 44100Hz").is_err());
    assert!(SampleSpec::parse("s16le 0ch 44100Hz").is_err());
  }

  #[test]
  fn module_info_matches_exact_argument_tokens() {
    let module = ModuleInfo {
      id: 4,
      name: "module-null-sink".to_string(),
      args: "sink_name=DNotetakerSink sink_properties=device.description=d-Notetaker-Virtual-Sink"
        .to_string(),
    };
    assert!(module.has_arg("sink_name", "DNotetakerSink"));
    assert!(!module.has_arg("sink_name", "DNotetakerSink2"));
    assert!(module.has_arg(
      "sink_properties",
      "device.description=d-Notetaker-Virtual-Sink"
    ));
  }

  #[test]
  fn list_devices_separates_inputs_outputs_and_marks_virtual_sink() {
    let pulse = Pulse::with_runner(|args| {
      let parts: Vec<&str> = args.iter().map(String::as_str).collect();
      match parts.as_slice() {
        ["-f", "json", "list", "sources"] => Ok(r#"[
        {"name":"alsa_input.usb-mic.mono-fallback","description":"Camera Mono","sample_specification":"s16le 1ch 16000Hz","monitor_source":""},
        {"name":"alsa_output.hdmi.monitor","description":"Monitor of HDMI","sample_specification":"s16le 2ch 44100Hz","monitor_source":"alsa_output.hdmi"},
        {"name":"weird.input","description":"Weird","sample_specification":"u8 1ch 8000Hz","monitor_source":""}
      ]"#.to_string()),
        ["-f", "json", "list", "sinks"] => Ok(r#"[
        {"name":"alsa_output.hdmi","description":"HDMI Output","sample_specification":"s16le 2ch 44100Hz","monitor_source":"alsa_output.hdmi.monitor"},
        {"name":"DNotetakerSink","description":"d-Notetaker Virtual Sink","sample_specification":"s16le 2ch 44100Hz","monitor_source":"DNotetakerSink.monitor"}
      ]"#.to_string()),
        other => Err(anyhow!("unexpected args: {other:?}")),
      }
    });
    let devices = pulse.list_devices().unwrap();
    assert_eq!(devices.len(), 4);
    assert_eq!(devices[0].name, "alsa_input.usb-mic.mono-fallback");
    assert_eq!(devices[0].kind, DeviceKind::Input);
    assert!(devices[0].is_supported());
    assert_eq!(devices[1].name, "weird.input");
    assert!(!devices[1].is_supported());
    assert!(
      devices[1]
        .spec_text()
        .contains("unsupported (u8 1ch 8000Hz)")
    );
    assert_eq!(devices[2].name, "DNotetakerSink.monitor");
    assert_eq!(devices[2].kind, DeviceKind::Output);
    assert!(devices[2].is_virtual_sink);
    assert_eq!(devices[3].name, "alsa_output.hdmi.monitor");
    assert!(!devices[3].is_virtual_sink);
  }

  #[test]
  fn virtual_sink_loads_modules_and_teardown_unloads_in_reverse_order() {
    let calls = Arc::new(Mutex::new(Vec::<Vec<String>>::new()));
    let calls_clone = calls.clone();
    let pulse = Pulse::with_runner(move |args| {
      calls_clone.lock().unwrap().push(args.to_vec());
      let parts: Vec<&str> = args.iter().map(String::as_str).collect();
      match parts.as_slice() {
        ["list", "short", "modules"] => Ok(String::new()),
        ["get-default-sink"] => Ok("alsa_output.speakers\n".to_string()),
        ["load-module", "module-null-sink", ..] => Ok("42\n".to_string()),
        ["load-module", "module-loopback", ..] => Ok("43\n".to_string()),
        ["unload-module", id] => Ok(format!("unloaded {id}\n")),
        other => Err(anyhow!("unexpected args: {other:?}")),
      }
    });

    {
      let sink = VirtualSink::ensure(&pulse).unwrap();
      assert_eq!(
        sink.pulse.run(&["get-default-sink"]).unwrap().trim(),
        "alsa_output.speakers"
      );
    }

    let calls = calls.lock().unwrap();
    let loads: Vec<&Vec<String>> = calls
      .iter()
      .filter(|c| c.first().map(String::as_str) == Some("load-module"))
      .collect();
    assert_eq!(loads.len(), 2);
    assert_eq!(loads[0][1], "module-null-sink");
    assert!(loads[0].contains(&"sink_name=DNotetakerSink".to_string()));
    assert_eq!(loads[1][1], "module-loopback");
    assert!(loads[1].contains(&"source=DNotetakerSink.monitor".to_string()));
    assert!(loads[1].contains(&"sink=alsa_output.speakers".to_string()));
    let unloads: Vec<&Vec<String>> = calls
      .iter()
      .filter(|c| c.first().map(String::as_str) == Some("unload-module"))
      .collect();
    assert_eq!(unloads.len(), 2);
    assert_eq!(unloads[0][1], "43");
    assert_eq!(unloads[1][1], "42");
  }

  #[test]
  fn virtual_sink_reuses_existing_sink_and_refreshes_loopback() {
    let calls = Arc::new(Mutex::new(Vec::<Vec<String>>::new()));
    let calls_clone = calls.clone();
    let pulse = Pulse::with_runner(move |args| {
      calls_clone.lock().unwrap().push(args.to_vec());
      let parts: Vec<&str> = args.iter().map(String::as_str).collect();
      match parts.as_slice() {
        ["list", "short", "modules"] => Ok(
          "7\tmodule-null-sink\tsink_name=DNotetakerSink sink_properties=device.description=d-Notetaker-Virtual-Sink\n\
           8\tmodule-loopback\tsource=DNotetakerSink.monitor sink=old_sink latency_msec=20\n\
           9\tmodule-loopback\tsource=mic sink=DNotetakerSink latency_msec=20\n"
            .to_string(),
        ),
        ["get-default-sink"] => Ok("new_sink\n".to_string()),
        ["unload-module", id] => Ok(format!("unloaded {id}\n")),
        ["load-module", "module-loopback", ..] => Ok("55\n".to_string()),
        other => Err(anyhow!("unexpected args: {other:?}")),
      }
    });

    {
      let _sink = VirtualSink::ensure(&pulse).unwrap();
      let calls = calls.lock().unwrap();
      assert!(
        calls
          .iter()
          .any(|c| c.first().map(String::as_str) == Some("unload-module")
            && c.get(1).map(String::as_str) == Some("8"))
      );
      assert!(
        !calls
          .iter()
          .any(|c| c.first().map(String::as_str) == Some("load-module")
            && c.get(1).map(String::as_str) == Some("module-null-sink"))
      );
    }
    let calls = calls.lock().unwrap();
    assert!(
      calls
        .iter()
        .any(|c| c.first().map(String::as_str) == Some("unload-module")
          && c.get(1).map(String::as_str) == Some("55"))
    );
    assert!(
      calls
        .iter()
        .any(|c| c.first().map(String::as_str) == Some("unload-module")
          && c.get(1).map(String::as_str) == Some("7"))
    );
  }
  #[test]
  fn virtual_sink_unloads_new_sink_when_loopback_load_fails() {
    let calls = Arc::new(Mutex::new(Vec::<Vec<String>>::new()));
    let calls_clone = calls.clone();
    let pulse = Pulse::with_runner(move |args| {
      calls_clone.lock().unwrap().push(args.to_vec());
      let parts: Vec<&str> = args.iter().map(String::as_str).collect();
      match parts.as_slice() {
        ["list", "short", "modules"] => Ok(String::new()),
        ["load-module", "module-null-sink", ..] => Ok("42\n".to_string()),
        ["get-default-sink"] => Ok("alsa_output.speakers\n".to_string()),
        ["load-module", "module-loopback", ..] => Err(anyhow!("loopback failed")),
        ["unload-module", _] => Ok(String::new()),
        other => Err(anyhow!("unexpected args: {other:?}")),
      }
    });
    let error = match VirtualSink::ensure(&pulse) {
      Ok(_) => panic!("expected loopback error"),
      Err(error) => error,
    };
    assert!(error.to_string().contains("load module-loopback"));
    let calls = calls.lock().unwrap();
    assert!(calls.iter().any(|c| {
      c.first().map(String::as_str) == Some("unload-module")
        && c.get(1).map(String::as_str) == Some("42")
    }));
  }

  #[test]
  fn virtual_sink_keeps_existing_loopback_when_refresh_fails() {
    let calls = Arc::new(Mutex::new(Vec::<Vec<String>>::new()));
    let calls_clone = calls.clone();
    let pulse = Pulse::with_runner(move |args| {
      calls_clone.lock().unwrap().push(args.to_vec());
      let parts: Vec<&str> = args.iter().map(String::as_str).collect();
      match parts.as_slice() {
        ["list", "short", "modules"] => Ok(
          "7\tmodule-null-sink\tsink_name=DNotetakerSink\n\
           8\tmodule-loopback\tsource=DNotetakerSink.monitor sink=old_sink latency_msec=20\n"
            .to_string(),
        ),
        ["get-default-sink"] => Ok("new_sink\n".to_string()),
        ["load-module", "module-loopback", ..] => Err(anyhow!("loopback failed")),
        other => Err(anyhow!("unexpected args: {other:?}")),
      }
    });
    let error = match VirtualSink::ensure(&pulse) {
      Ok(_) => panic!("expected loopback error"),
      Err(error) => error,
    };
    assert!(error.to_string().contains("load module-loopback"));
    let calls = calls.lock().unwrap();
    assert!(!calls.iter().any(|c| {
      c.first().map(String::as_str) == Some("unload-module")
        && c.get(1).map(String::as_str) == Some("8")
    }));
    assert!(!calls.iter().any(|c| {
      c.first().map(String::as_str) == Some("unload-module")
        && c.get(1).map(String::as_str) == Some("7")
    }));
  }
  #[test]
  fn sample_spec_rejects_out_of_range_rate_and_channels() {
    assert!(SampleSpec::parse("s16le 33ch 48000Hz").is_err());
    assert!(SampleSpec::parse("s16le 2ch 384001Hz").is_err());
    assert!(SampleSpec::parse("s16le 32ch 384000Hz").is_ok());
    let mut spec = SampleSpec::parse("s16le 2ch 48000Hz").unwrap();
    spec.channels = 33;
    assert!(spec.validate().is_err());
    spec = SampleSpec::parse("s16le 2ch 48000Hz").unwrap();
    spec.rate = 0;
    assert!(spec.validate().is_err());
  }
}
