# Model provenance, licenses, and attribution

d-Notetaker loads three external model assets at runtime. None of them are committed to
this repository (`models/` is gitignored), and the application currently does not
download or redistribute them. This file records each asset's origin, the exact upstream
revisions, its license, the attribution notices, and the modifications made during
conversion.

This file is the **single source** for each asset's size, SHA-256, and license. `README.md`,
`tests/fixtures/asr/manifest.json`, and `THIRD_PARTY_NOTICES.md` link here instead of
restating those values, and the pinned specs in `src/transcribe.rs` (the two GGUFs) and
`src/diarization.rs` (`nemo_en_titanet_small.onnx`) must match the summary below. Changing
a pinned asset means updating its summary row here and the matching notice under
`docs/model-notices/`.

If you redistribute any of these files — for example inside an installer, container, or
release archive — include this file, the applicable license texts under
`docs/licenses/`, and the notices under `docs/model-notices/`, and preserve the file
hashes in the summary below. `speakers/` contains user enrollment data and is not a
model; it must not be redistributed.

## Summary — authoritative asset pins

| Local file | Role | License | Upstream artifact revision | Size (bytes) | SHA-256 |
|---|---|---|---|---:|---|
| `parakeet-ultra-Q8_0.gguf` | ASR | CC-BY-4.0 | `handy-computer/parakeet-ultra-gguf@a1539be1b849ea7463b88343e5277b373d0c4ea9` | 740,363,168 | `007a59761e9258779f189df396b50d12b83bb5b79e66df4b955c230d2f2a0a59` |
| `lang-id-voxlingua107-ecapa-Q8_0.gguf` | Language ID | Apache-2.0 | `handy-computer/lang-id-voxlingua107-ecapa-gguf@e59f0f3847e77723b7d58447ef9456fa0c7e9436` | 26,693,632 | `063e6cb0af3d53085fc7d68356dfde5ecee2ffa7bc79855f7e4ff930081bfe3a` |
| `nemo_en_titanet_small.onnx` | Speaker embeddings (live splitting) | Apache-2.0 (NGC; see note) | NVIDIA TitaNet-S v1.19.0 → `k2-fsa/sherpa-onnx` release asset `speaker-recongition-models` (published 2024-10-14) | 40,257,283 | `ad4a1802485d8b34c722d2a9d04249662f2ece5d28a7a039063ca22f515a789e` |

## 1. `parakeet-ultra-Q8_0.gguf` — ASR

**Provenance**

- Converted artifact: `handy-computer/parakeet-ultra-gguf` at commit
  `a1539be1b849ea7463b88343e5277b373d0c4ea9`.
- Base model: `moondream/parakeet-ultra` at commit
  `73175eb7aeb0d82f1e2a6b53b3aabc10a90bcd0b`.
- Model lineage: post-trained from NVIDIA `parakeet-tdt-0.6b-v3` (`nvidia/parakeet-tdt-0.6b-v3`
  at commit `541d1f99c6b0c3cd0b11a95167540bb8edefd82b`).
- Pinned artifact URL:
  `https://huggingface.co/handy-computer/parakeet-ultra-gguf/resolve/a1539be1b849ea7463b88343e5277b373d0c4ea9/parakeet-ultra-Q8_0.gguf`.
- Size and SHA-256: 740,363,168 bytes;
  `007a59761e9258779f189df396b50d12b83bb5b79e66df4b955c230d2f2a0a59`.

**License and attribution (CC-BY-4.0)**

- Title: Moondream Parakeet Ultra — `parakeet-ultra-Q8_0.gguf` (quantized GGUF conversion).
- Creator/attribution: Moondream (`moondream/parakeet-ultra`), based on NVIDIA
  `parakeet-tdt-0.6b-v3`; GGUF conversion by handy-computer.
- Source:
  https://huggingface.co/moondream/parakeet-ultra/tree/73175eb7aeb0d82f1e2a6b53b3aabc10a90bcd0b
  and https://huggingface.co/handy-computer/parakeet-ultra-gguf/tree/a1539be1b849ea7463b88343e5277b373d0c4ea9.
- License: Creative Commons Attribution 4.0 International (CC-BY-4.0),
  https://creativecommons.org/licenses/by/4.0/; verbatim text in
  `docs/licenses/CC-BY-4.0.txt`.
- Modifications: `handy-computer` converted the base model to GGUF for
  transcribe.cpp, repackaging weights by renaming and re-laying-out tensors; the
  `Q8_0` artifact also stores the weights at reduced numeric precision. The weights
  were not retrained or fine-tuned. The complete upstream modification notice is
  preserved verbatim in `docs/model-notices/parakeet-ultra-gguf/NOTICE`.
- Copyright notice: the upstream model card and repository do not supply a separate
  copyright notice; the creator attribution and source revisions above are retained.
- Disclaimer: the model is provided "as is" and without warranties; see the license
  text for the full disclaimer and limitation of liability.

## 2. `lang-id-voxlingua107-ecapa-Q8_0.gguf` — language ID

**Provenance**

- Converted artifact: `handy-computer/lang-id-voxlingua107-ecapa-gguf` at commit
  `e59f0f3847e77723b7d58447ef9456fa0c7e9436`.
- Base model: `speechbrain/lang-id-voxlingua107-ecapa` at commit
  `0253049ae131d6a4be1c4f0d8b0ff483a0f8c8e9`.
- Pinned artifact URL:
  `https://huggingface.co/handy-computer/lang-id-voxlingua107-ecapa-gguf/resolve/e59f0f3847e77723b7d58447ef9456fa0c7e9436/lang-id-voxlingua107-ecapa-Q8_0.gguf`.
- Size and SHA-256: 26,693,632 bytes;
  `063e6cb0af3d53085fc7d68356dfde5ecee2ffa7bc79855f7e4ff930081bfe3a`.

**License and attribution (Apache-2.0)**

- Title: VoxLingua107 ECAPA-TDNN Spoken Language Identification Model
  (`lang-id-voxlingua107-ecapa`), GGUF conversion `Q8_0`.
- Attribution: SpeechBrain (`speechbrain/lang-id-voxlingua107-ecapa`), trained on
  the VoxLingua107 dataset (Jörgen Valk and Tanel Alumäe); GGUF conversion by
  handy-computer. See the upstream model card for the SpeechBrain and VoxLingua107
  citations:
  https://huggingface.co/speechbrain/lang-id-voxlingua107-ecapa/tree/0253049ae131d6a4be1c4f0d8b0ff483a0f8c8e9.
- License: Apache License 2.0, https://www.apache.org/licenses/LICENSE-2.0;
  verbatim text in `docs/licenses/Apache-2.0.txt` (as distributed with the converted
  model) and the SpeechBrain upstream license in
  `docs/licenses/SpeechBrain-LICENSE.txt`.
- Modifications: `handy-computer` converted the SpeechBrain model to GGUF for
  transcribe.cpp, repackaging weights by renaming and re-laying-out tensors; the
  `Q8_0` artifact also stores the weights at reduced numeric precision. The weights
  were not retrained or fine-tuned. The complete upstream modification notice is
  preserved verbatim in `docs/model-notices/lang-id-voxlingua107-ecapa-gguf/NOTICE`.
- NOTICE preservation: the upstream `NOTICE` is retained verbatim in
  `docs/model-notices/lang-id-voxlingua107-ecapa-gguf/NOTICE`.

## 3. `nemo_en_titanet_small.onnx` — speaker embeddings

**Provenance**

- Original model: NVIDIA TitaNet-S (TitaNet Small) for Speaker Verification and
  Diarization, version 1.19.0 (NGC model card updated 2023-06-07):
  https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemo/models/titanet_small.
- Conversion and distribution: exported to ONNX for sherpa-onnx by
  `k2-fsa/sherpa-onnx` using `scripts/nemo/speaker-verification/export-onnx.py` at
  commit `68a525a02443b8d22b0049e90ea5fdf7ce393f91` (Copyright 2024 Xiaomi Corp.;
  author Fangjun Kuang; Apache-2.0). The asset is published in the GitHub release
  `https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models`
  (asset `nemo_en_titanet_small.onnx`, published 2024-10-14):
  https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/nemo_en_titanet_small.onnx.
- Size and SHA-256: 40,257,283 bytes;
  `ad4a1802485d8b34c722d2a9d04249662f2ece5d28a7a039063ca22f515a789e`.

**License and attribution (Apache-2.0)**

- License basis: the NGC TitaNet-S model card (v1.19.0, updated 2023-06-07) states:
  "License to use this model is covered by the license of the NeMo Toolkit. By
  downloading the public and release version of the model, you accept the terms and
  conditions of this license." It links to
  https://github.com/NVIDIA/NeMo/blob/main/LICENSE. That license is the Apache
  License 2.0, Copyright (c) 2019-2026 NVIDIA CORPORATION & AFFILIATES. Verbatim
  text is in `docs/licenses/NVIDIA-NeMo-LICENSE.txt` (pinned to the NeMo commit
  listed below).
- Attribution: NVIDIA NeMo / NVIDIA TitaNet-S. Reference: N. R. Koluguri, T. Park,
  and B. Ginsburg, "TitaNet: Neural Model for Speaker Representation with 1D
  Depth-wise Separable Convolutions and Global Context," ICASSP 2022,
  https://ieeexplore.ieee.org/stamp/stamp.jsp?arnumber=9746806. ONNX conversion
  script by k2-fsa/sherpa-onnx (Xiaomi Corp., Fangjun Kuang).
- Modifications: the NeMo checkpoint was exported to ONNX and metadata fields were
  added by the conversion script (`framework`, `language`, `url`, `comment`,
  `sample_rate`, `output_dim`, and feature preprocessing details). The weights were
  not retrained or fine-tuned. The modification notice is in
  `docs/model-notices/nemo_en_titanet_small/NOTICE`.
- Review note: NVIDIA's separate Hugging Face model card for TitaNet-Large
  (`nvidia/speakerverification_en_titanet_large`) is tagged CC-BY-4.0. This project
  uses the TitaNet-S checkpoint from NGC, whose model card specifies the NeMo
  Toolkit license above. This documentation records the license the upstream source
  states for TitaNet-S; re-check the NGC model card before redistributing and update
  this notice if NVIDIA publishes different terms for the Small checkpoint.

## Model license and notice file sources

The model-license copies named below are verbatim copies from these pinned upstream
revisions (or, for the TitaNet notice, a project-authored summary citing the upstream
sources):

| Local file | Pinned source |
|---|---|
| `docs/licenses/CC-BY-4.0.txt` | `handy-computer/parakeet-ultra-gguf@a1539be1b849ea7463b88343e5277b373d0c4ea9` — `LICENSE` |
| `docs/licenses/Apache-2.0.txt` | `handy-computer/lang-id-voxlingua107-ecapa-gguf@e59f0f3847e77723b7d58447ef9456fa0c7e9436` — `LICENSE` |
| `docs/licenses/SpeechBrain-LICENSE.txt` | `speechbrain/speechbrain@c672b6607d195b1fd2bf6e66c4b1eb281798bc02` — `LICENSE` |
| `docs/licenses/NVIDIA-NeMo-LICENSE.txt` | `NVIDIA/NeMo@2972184c93454a5e54e91b0e5cf4238f8d1eb6cf` — `LICENSE` |
| `docs/model-notices/parakeet-ultra-gguf/NOTICE` | `handy-computer/parakeet-ultra-gguf@a1539be1b849ea7463b88343e5277b373d0c4ea9` — `NOTICE` |
| `docs/model-notices/lang-id-voxlingua107-ecapa-gguf/NOTICE` | `handy-computer/lang-id-voxlingua107-ecapa-gguf@e59f0f3847e77723b7d58447ef9456fa0c7e9436` — `NOTICE` |
| `docs/model-notices/nemo_en_titanet_small/NOTICE` | Project-authored conversion notice; upstream sources cited above |

The remaining files under `docs/licenses/` — `sherpa-onnx-LICENSE.txt`,
`transcribe-cpp-LICENSE.txt`, `transcribe-cpp-THIRD-PARTY-LICENSES.md`,
`webrtc-vad-LICENSE.txt`, `libfvad-LICENSE.txt`, and `libfvad-PATENTS.txt` — are
third-party **code** notices, not model notices: they are inventoried and pinned at
dependency-version level in [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md) and are
therefore outside this table.

## Other distributed repository assets

`tests/fixtures/asr/en-meeting.wav` and `es-meeting.wav` are synthetic TTS fixtures
(no private audio). Provenance, hashes, and license notes are recorded in
`tests/fixtures/asr/manifest.json`: the English fixture comes from FFmpeg's flite filter
(Carnegie Mellon University BSD-like Flite license), and the Spanish fixture comes from
Piper voice `es_ES-davefx-medium` (`rhasspy/piper-voices` repository metadata MIT; its
model card records a CC0 dataset). `speakers/` is user enrollment data, not a model, and
is both gitignored and excluded from redistribution.

## Redistribution checklist

- Keep `docs/MODELS.md`, `docs/licenses/`, and `docs/model-notices/` with any
  redistribution of the model files.
- Preserve the model file names and hashes shown above; if you modify or requantize
  a model, add a notice stating the modification.
- Do not redistribute the TitaNet-S file without also confirming the upstream NGC
  license terms and including `docs/licenses/NVIDIA-NeMo-LICENSE.txt` and the notice.
- Before distributing compiled binaries, also include the code notices in
  `THIRD_PARTY_NOTICES.md` and generate the complete transitive Rust crate notice
  bundle from `Cargo.lock`.
- Do not include `speakers/`, `notes/`, or local `models/` files in source tarballs
  or release archives unless you intend to redistribute them and satisfy the
  applicable notices.
