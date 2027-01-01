# What Custard Fish is built on

Custard Fish is under the GNU Affero General Public License, version 3 only
(see [LICENSE](LICENSE)). It's built on the work below, each under its own licence.

## In the program

| Part | What it does | Licence |
|---|---|---|
| [whisper.cpp](https://github.com/ggml-org/whisper.cpp) (through whisper-rs) | Speech recognition | MIT |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) (through ort) | Runs the voices, the voice detector and the voice print | MIT |
| [Dawn](https://dawn.googlesource.com/dawn) (through ONNX Runtime; not in the Nix package) | Runs Supertonic's voices on the graphics | BSD-3-Clause, [below](#dawn) |
| [DirectX Shader Compiler](https://github.com/microsoft/DirectXShaderCompiler) | The same, on Windows | [University of Illinois/NCSA](https://github.com/microsoft/DirectXShaderCompiler/blob/main/LICENSE.TXT) |
| [Smart Turn](https://github.com/pipecat-ai/smart-turn) v3.2 (the model, built in) | Hears when you've finished what you were saying | BSD-2-Clause, [below](#smart-turn) |
| [Qt 6](https://www.qt.io) and [CXX-Qt](https://github.com/KDAB/cxx-qt) | The popup, tray and marker | Qt: LGPL-3.0 (its own libraries, which you can replace); CXX-Qt: MIT or Apache-2.0 |
| [Layer Shell Qt](https://invent.kde.org/plasma/layer-shell-qt) | The layer popup on Linux | LGPL |
| [PipeWire](https://pipewire.org), ALSA | Sound on Linux | MIT; LGPL-2.1-or-later |
| Vulkan loader | Speech recognition on the GPU (shipped on Windows) | Apache-2.0 |
| Microsoft C++ runtime | Shipped on Windows | Microsoft Visual C++ Redistributable terms |
| The Rust libraries in [Cargo.lock](Cargo.lock) | | MIT, Apache-2.0, BSD, ISC, Zlib or Unicode; MPL-2.0 (audio_thread_priority, option-ext); CDLA-Permissive-2.0 (webpki-roots) |
| [0xProto](https://github.com/0xType/0xProto) with [Nerd Fonts](https://www.nerdfonts.com) icons | The popup's font | [SIL Open Font License 1.1](crates/fsc-app/fonts/OFL.txt) |

## Downloaded when you first use them

These aren't part of the program: `fsc fetch-models` and the tray menus download them
from their makers' pages. (FSC's own voices, and what lets Supertonic speak in fewer steps,
are the exception: they're built in, and work with Supertonic's download.)

| Model | What it does | Licence |
|---|---|---|
| [Whisper](https://github.com/openai/whisper) (ggml files from [whisper.cpp](https://huggingface.co/ggerganov/whisper.cpp)) | Speech recognition | MIT |
| [Parakeet Ultra](https://huggingface.co/moondream/parakeet-ultra) by Moondream, a further training of NVIDIA's [parakeet-tdt-0.6b-v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3), from [Olicorne's export](https://huggingface.co/Olicorne/parakeet-tdt-0.6b-v3-ultra-onnx) | Speech recognition in European languages | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); changed as `packaging/parakeet/make.py` says (stored in 8 bits, once for processors and once for graphics cards, and split in parts) |
| [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) by Cohere and Cohere Labs, from [billytesterman's export](https://huggingface.co/billytesterman/cohere-transcribe-2.0-nano-ONNX) | Speech recognition in Chinese, Japanese, Korean, Arabic, Vietnamese and Greek | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0); changed as `packaging/cohere/make.py` says (stored in 4 bits, and split in parts) |
| [Silero VAD](https://github.com/snakers4/silero-vad) | Hears when someone is talking | MIT |
| CAM++ ([3D-Speaker](https://github.com/modelscope/3D-Speaker), as packaged by [sherpa-onnx](https://huggingface.co/csukuangfj/speaker-embedding-models)) | Recognises your voice | Apache-2.0 |
| [Supertonic 3](https://huggingface.co/supertone-oss-archive/supertonic-3) | Speech, in ten voices | [OpenRAIL-M](https://huggingface.co/supertone-oss-archive/supertonic-3/blob/main/LICENSE): any use, business included, except those its Attachment A lists (such as impersonating someone without their consent, or giving medical advice) |
| What lets Supertonic 3 speak in fewer steps, taught by FSC with the model itself (`voices/shortcut.bin`) | Speech | Supertonic 3's OpenRAIL-M, as above, Attachment A included; changed as docs/DEVELOPING.md says |
| FSC's own voices for Supertonic 3 (British and US English), made from averages of the [CSTR VCTK Corpus](https://doi.org/10.7488/ds/2645) (Junichi Yamagishi, Christophe Veaux, Kirsten MacDonald; University of Edinburgh) | Speech | Supertonic 3's OpenRAIL-M, as above, and [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for the corpus; changed as docs/DEVELOPING.md says |
| FSC's own voices for Supertonic 3 (Nigerian English), made from averages of Google's crowdsourced recordings, [OpenSLR 70](https://www.openslr.org/70/) (Copyright 2018, 2019 Google, Inc.) | Speech | Supertonic 3's OpenRAIL-M, as above, and [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) for the recordings; changed as docs/DEVELOPING.md says |
| FSC's own voices for Supertonic 3 (Latin American Spanish), made from averages of Google's crowdsourced recordings, OpenSLR [61](https://www.openslr.org/61/), [71](https://www.openslr.org/71/), [72](https://www.openslr.org/72/), [73](https://www.openslr.org/73/), [74](https://www.openslr.org/74/) and [75](https://www.openslr.org/75/) (Copyright 2018, 2019 Google, Inc.; Guevara-Rukoz et al., "Crowdsourcing Latin American Spanish for Low-Resource Text-to-Speech", 2020) | Speech | Supertonic 3's OpenRAIL-M, as above, and [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) for the recordings; changed as docs/DEVELOPING.md says |
| FSC's own voices for Supertonic 3 (Australian English, Canadian French and Arabic), made from averages of [Mozilla Common Voice](https://commonvoice.mozilla.org) recordings, "Common Voice Scripted Speech 26.0 - Australian English", "- Canadian French", "- Arabic (Female)" and "- Arabic (Male)" from the [Mozilla Data Collective](https://mozilladatacollective.com) | Speech | Supertonic 3's OpenRAIL-M, as above; the recordings are [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/); changed as docs/DEVELOPING.md says |
| FSC's own voice for Supertonic 3 (French), made from an average of [Vibravox](https://huggingface.co/datasets/Cnam-LMSSC/vibravox) recordings (Hauret et al., "Vibravox: A dataset of french speech captured with body-conduction audio sensors", 2025; LMSSC, Conservatoire national des arts et métiers) | Speech | Supertonic 3's OpenRAIL-M, as above, and [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for the recordings; changed as docs/DEVELOPING.md says |
| FSC's own voices for Supertonic 3 (German), made from averages of [HUI-Audio-Corpus-German](https://github.com/iisys-hof/HUI-Audio-Corpus-German) recordings (Institute of Information Systems, Hof University), read by [LibriVox](https://librivox.org) volunteers | Speech | Supertonic 3's OpenRAIL-M, as above; the recordings are in the public domain ([CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)); changed as docs/DEVELOPING.md says |
| FSC's own voices for Supertonic 3 (Polish), made from averages of the PWr AZON speech recordings ([original](https://zasobynauki.pl/zasoby/53293), Teresa Sas, Wrocław University of Science and Technology; taken from [this copy](https://huggingface.co/datasets/czyzi0/pwr-azon-speech-dataset)) and of [LibriVox](https://librivox.org) volunteers' recordings | Speech | Supertonic 3's OpenRAIL-M, as above, and [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) for PWr AZON's recordings; LibriVox's are in the public domain; changed as docs/DEVELOPING.md says |
| FSC's own voices for Supertonic 3 (Russian), made from averages of [LibriVox](https://librivox.org) volunteers' recordings, the woman's made firmer with what sets the Polish recordings' women above apart | Speech | Supertonic 3's OpenRAIL-M, as above; LibriVox's recordings are in the public domain, PWr AZON's are [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); changed as docs/DEVELOPING.md says |
| [Moonshine](https://github.com/moonshine-ai/moonshine) streaming models (tiny, from Moonshine AI's download site), if you turn on live text | Live text | MIT |

## Smart Turn

The end-of-turn model built into the program is under this licence:

```
BSD 2-Clause License

Copyright (c) 2024–2025, Daily

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## Dawn

The library that runs Supertonic's voices on the graphics is under this licence:

```
BSD 3-Clause License

Copyright 2017-2026 The Dawn & Tint Authors

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
