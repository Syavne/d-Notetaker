# Third-party notices

d-Notetaker is released under the ISC license in [LICENSE.md](LICENSE.md). This file
covers third-party **code** and other repository assets. External model weights are
documented separately in [docs/MODELS.md](docs/MODELS.md); the model files themselves are
not bundled in this repository.

## Models

The three optional/runtime model assets (`parakeet-ultra-Q8_0.gguf`,
`lang-id-voxlingua107-ecapa-Q8_0.gguf`, and `nemo_en_titanet_small.onnx`) are documented
with provenance, revisions, license texts, attribution, and modification notices in
[docs/MODELS.md](docs/MODELS.md), which is the single source for their file names, sizes,
sha256 values, and licenses; this file does not restate them. Their model license texts are
under `docs/licenses/` and their notices are under `docs/model-notices/`.

## Native code linked into the binary

These components are compiled or statically linked into a normal `cargo build`:

| Component | Version | License | License text |
|---|---:|---|---|
| `sherpa-onnx` | 2.0.4 | Apache-2.0 | `docs/licenses/sherpa-onnx-LICENSE.txt` |
| `transcribe.cpp` / `transcribe-cpp` | 0.6.0 | MIT | `docs/licenses/transcribe-cpp-LICENSE.txt` |
| bundled `ggml` | vendored in transcribe.cpp 0.6.0 | MIT | `docs/licenses/transcribe-cpp-THIRD-PARTY-LICENSES.md` |
| bundled Silero VAD | vendored in transcribe.cpp 0.6.0 | MIT | `docs/licenses/transcribe-cpp-THIRD-PARTY-LICENSES.md` |
| bundled miniz | vendored in transcribe.cpp 0.6.0 | MIT | `docs/licenses/transcribe-cpp-THIRD-PARTY-LICENSES.md` |
| `webrtc-vad` | 0.4.0 | MIT | `docs/licenses/webrtc-vad-LICENSE.txt` |
| bundled `libfvad` (WebRTC VAD C sources) | bundled in webrtc-vad 0.4.0 | BSD-3-Clause with WebRTC patent grant | `docs/licenses/libfvad-LICENSE.txt`, `docs/licenses/libfvad-PATENTS.txt` |

The `webrtc-vad` copy is byte-identical to the LICENSE shipped in the `webrtc-vad 0.4.0`
crate, which is the MIT template with its `Copyright (c) <year> <copyright holders>`
placeholder still unfilled upstream. The copy is kept verbatim so a future refresh stays
diffable; for attribution purposes the copyright holder is that crate's author
(`github.com/kaegi/webrtc-vad`).

**Native redistribution caveat:** `sherpa-onnx`'s build script downloads a prebuilt static
archive from GitHub releases on first build. That archive contains additional bundled
static libraries including ONNX Runtime and other third-party components; the archive
does not ship their license files in the repository. Before distributing a compiled
binary, collect and include the license/notice files shipped by the upstream sherpa-onnx
and ONNX Runtime projects for those bundled components, in addition to the files above.
`transcribe-cpp`'s notices are reproduced verbatim in
`docs/licenses/transcribe-cpp-THIRD-PARTY-LICENSES.md` (see also its upstream
`THIRD-PARTY-LICENSES.md`).

## Rust crates

Direct dependencies of this crate (`Cargo.toml`, resolved versions from `Cargo.lock`):

| Crate | Version | License |
|---|---:|---|
| `anyhow` | 1.0.105 | MIT OR Apache-2.0 |
| `chrono` | 0.4.46 | MIT OR Apache-2.0 |
| `crossterm` | 0.29.0 | MIT |
| `libc` | 0.2.192 | MIT OR Apache-2.0 |
| `ratatui` | 0.30.2 | MIT |
| `serde` | 1.0.230 | MIT OR Apache-2.0 |
| `serde_json` | 1.0.158 | MIT OR Apache-2.0 |
| `sha2` | 0.11.3 | MIT OR Apache-2.0 |
| `sherpa-onnx` | 2.0.4 | Apache-2.0 |
| `signal-hook` | 0.3.18 | Apache-2.0/MIT |
| `transcribe-cpp` | 0.6.0 | MIT |
| `webrtc-vad` | 0.4.0 | MIT |
| `zip` | 9.10.1 | MIT |

The complete resolved dependency graph is in `Cargo.lock` (304 packages at the time of
this sweep, including build-time dependencies such as `sherpa-onnx-sys`'s downloader and
`transcribe-cpp-sys`'s CMake build helpers). Source builds fetch those crates from
crates.io with their own license files. **Before distributing a compiled binary or a
vendored source archive**, generate and ship a complete third-party license bundle
covering every transitive crate, for example with `cargo about generate` or
`cargo deny check licenses` plus a license-text collector; this file's direct-dependency
table is an inventory, not a substitute for the full notice bundle.

## Test fixtures and other tracked assets

`tests/fixtures/asr/en-meeting.wav` and `tests/fixtures/asr/es-meeting.wav` are
synthetic TTS fixtures, not human recordings. Their provenance and hashes are recorded in
`tests/fixtures/asr/manifest.json`:

- English fixture: `ffmpeg` flite filter using Flite voice `slt`; Flite is distributed
  under its BSD-like Carnegie Mellon University license,
  https://github.com/festvox/flite/blob/master/COPYING.
- Spanish fixture: Piper TTS voice `es_ES-davefx-medium` from `rhasspy/piper-voices`
  (repository license MIT; the voice model card states its dataset license is CC0),
  https://huggingface.co/rhasspy/piper-voices/tree/8d2c956a41f53fda9e69322732b123196795ab29.

The ASR engine and pinned models that produced those fixtures are named in the manifest's
`backend` field, which points at [docs/MODELS.md](docs/MODELS.md) for the pinned revisions
and hashes rather than repeating them.

`speakers/` (user enrollment data), `notes/` (recordings), and `models/` (downloaded
model files) are gitignored and must not be included in source or binary distributions
unless separately licensed and intended for redistribution.
