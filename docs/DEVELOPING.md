# Developing Custard Fish

Notes for working on the code. Using the assistant is covered in the [README](../README.md).

## Layout

```
crates/fsc-core   IPC protocol and transport, config, paths, model registry, agent sessions: Claude stream-json, ACP
crates/fsc-audio  mic/speaker (cpal), Silero VAD + Supertonic (ONNX Runtime), whisper.cpp STT.
                  The engine (lib.rs) runs on its own thread; detector.rs hears the wake phrase,
                  listening.rs an utterance, barge.rs talking over a reply, speaking.rs replies,
                  learning.rs the user's voice, live_text.rs live text; later.rs carries every
                  answer from a background thread (see "Slow PCs in tests" below)
crates/fsc-look   colours, shapes, dot letters and the visualiser, for the computer and the phone
crates/fsc-phone  the link to the phone app (docs/PHONE.md)
crates/fsc-app    `fscd`: controller (the popup's logic, no toolkit), Qt Quick popup via cxx-qt
                  (window or layer-shell), tiny-skia drawing, ksni tray, portal theme/accent watcher,
                  socket server
crates/fsc-cli    `fsc`: control CLI for desktop shortcuts and scripts; `fsc setup-keys` and `fsc autostart` (setup_keys.rs) write desktop configs
android/          the phone app
voice-home/       defaults seeded into ~/.local/share/fsc/home (persona + tool allow-list)
packaging/        Hyprland snippet, example config, Arch PKGBUILD + signing key, release check
.github/workflows CI: build, sign and publish the pacman repository
```

## How it fits together

- **Claude** runs through Claude Code's stream-json mode (`claude -p`), with
  `--permission-prompt-tool stdio` so permission questions come to the popup. Its
  allow-list lives in the assistant home's `.claude/settings.local.json`, because
  Claude Code ignores a folder's shared `settings.json` allow-list until the folder has
  been trusted interactively.
- **Codex, Antigravity, OpenCode and other ACP agents** speak the Agent Client Protocol.
  Each session gets the persona as a system prompt. Conversations rotate to fresh
  sessions in the same agent process.
- **The popup** is split in two. `controller.rs` holds all of its logic and state, with
  no toolkit: commands, agent and audio events, the conversation as data
  (`history.rs`), and a list of effects for the view (show, hide, flash, copy,
  scroll). `qt/bridge.rs` is the only Qt code in Rust: the `Backend` singleton QML
  talks to, and `Raster`, which shows the parts drawn in Rust with tiny-skia (panel,
  dot-matrix status, visualiser; `draw/`). The QML in `crates/fsc-app/qml` is the
  view. Layer mode uses layer-shell-qt's QML module (`LayerPopup.qml`), so nothing
  links against it. Where the compositor has no `zwlr_layer_shell_v1` (GNOME),
  `fsc::has_layer_shell()` in `cpp/fsc_qt.h` says so at start and fscd uses the window.
  Compositors give layers no shadow, so `Shadow.qml` draws HyprCustard's: the window is
  bigger than the panel by `panel::ROOM` all round, the margins are less by as much, and
  the room lets clicks through. `cpp/blur.cpp` has the compositor blur behind the panel
  only (ext-background-effect-v1), as a layer rule would blur behind the shadow too; it
  needs Qt's private headers (Debian: `qt6-base-private-dev`), and is left out without.
- **HyprCustard's styles:** in those three, the popup is drawn after HyprCustard's bar and
  the settings window (`SettingsWindow.qml`, `SettingRow.qml`) after HyprCustard's own
  window: its header, sidebar, well and card, and its Toggle, Dropdown, PillButton and
  LineEdit. The numbers come from its `make style-spec FSC=<this repo>`; the shapes are
  copied by hand, and `packaging/release/check.py` says when one of them has changed
  there. The original style is FSC's own, and the only one that looks native on a Mac.
  Acrylic's settings window is see-through where something blurs behind it
  (`fsc::windows_blur()`: Hyprland, or ext-background-effect-v1), and solid elsewhere,
  Windows and macOS included.
- **The font** (`crates/fsc-app/fonts`, from Nerd Fonts v3.5.1) is built into fscd and
  loaded where the system doesn't have it. Use its icons in the popup, not other symbols
  such as ✓ or ⏎, which depend on what else is installed.
- **Platforms:** the IPC transport (`fsc_core::ipc`: Unix socket, or a named pipe on
  Windows), paths, the mic list (`pw-dump` on Linux, cpal elsewhere) and desktop calls
  (`fsc-app/src/platform.rs`) are the platform-specific parts. The tray and the
  portal watcher are Linux-only for now (`tray_none.rs` elsewhere).
- **Wake phrase:** Silero VAD cuts speech into segments. Each segment is transcribed by
  whisper on the GPU (~0.25 s), and a fuzzy match checks whether it starts with the
  phrase. Long segments are checked after 2.5 s and dropped early if they don't start
  with it. A trained openWakeWord model could be added later as a cheaper first stage.
- **Whose voice it is:** in a conversation, `fsc-audio/src/near.rs` ignores speech much
  quieter than the user's. Its numbers were set on three meetings of the AMI corpus (real
  talk, each person on a mic of their own and all on one on the table). At the default 9 dB
  everyone was heard at their usual level on the table mic, 94% of the time 6 dB quieter
  (about twice as far away), and no remark was cut short. Of 30 s of constant talk 12 dB
  quieter, 0.2 recordings were sent on; 15 dB quieter, none. On mics worn by each person the
  figures are less good (93% heard, 0.4 and 0.2 sent on). A TV about as loud as the user
  gets through.
- **Waiting less:** what was said is transcribed as soon as there's a 0.4 s pause (0.8 s
  where whisper is slow), while the rest of `end_silence_ms` shows whether that was all. If
  the user carries on, the run is dropped (`Wanted` in `stt.rs`); whisper.cpp only looks at
  that between its encoder and decoder.
- **When they've finished** (`turn.rs`, `fsc_core::turn_words`): Pipecat's Smart Turn v3.2,
  built in (8.7 MB, `crates/fsc-audio/models`), hears it in the voice, on the last 8 s,
  0.25 s into a pause. If it's sure (over 0.5), the pause is transcribed at once, and what
  was said is done when the words don't end on one that needs more (`turn_words::ending`:
  "the", "and", a thinking sound, a trailing comma). Otherwise it's asked again at 2/3 of
  `end_silence_ms`, and if it's still not sure and the words agree, it waits up to twice
  `end_silence_ms`. Used after the
  wake phrase and while listening; not for dictation. Measured on spoken questions (in
  Piper's voices, which FSC had then) through the wake detector
  (`turn_ends_when_they_sound_done`): done 0.65 s after the voice rather
  than 1.53 s. Synthetic voices fool the model, though: Piper lets its pitch fall on the
  last word of a half sentence, and "how do I change the," scored 0.97 in all six voices
  tried; trailing "um" or "and" scored 0.01. Hence the words. On AMI meetings (real talk,
  where nearly every pause is followed by a full stop in the transcript, so a rough label)
  the model alone ended 48% of finished sentences early and cut into 25% of pauses
  mid-thought. The whole rule, with the transcripts' last words for whisper's, ended 52% of
  finished sentences early and made 4% wait the longer pause; it cut off 46% of the
  mid-thought pauses (24 of them), against 42% by the pause alone. Letting the model alone
  (under 0.1) choose the longer wait cut off 38%, but made 30% of finished sentences wait.
  Untried on the user's own voice. The features match Hugging Face's
  `WhisperFeatureExtractor` (`features_match_whisper`).
- **Live text** (`live.rs`, `[voice] live_text`, off by default): Moonshine's tiny
  streaming models (MIT; `fsc_core::models::LIVE_LANGUAGES`, the five of FSC's languages
  it has them for; its Korean and Ukrainian are non-commercial only). Downloaded from
  download.moonshine.ai's dated folder `MOONSHINE_REV`, checksums by `model_hashes.py`,
  into `models/moonshine/tiny-streaming-<code>`. The C++ in Moonshine's repo
  (`core/moonshine-streaming-model.cpp`) was ported, not linked: frontend (80 ms chunks,
  its weights from `frontend.weights.ort` as extra inputs), encoder over a window with 96
  frames of left context and 16 of lookahead, adapter, `cross_kv`, then the decoder from
  the start each time, greedy. The 2026-11-07 models' encoders take a cache; given an empty
  one they match the older encoder exactly (checked on English), so the window is fed again
  as the published code does. A run per utterance on a thread (`LiveRun`), text again after
  each 0.4 s of audio: 0.4 s of work for 3.6 s of speech, one thread. While listening, and
  after the wake phrase (cut out of the text by `after_phrase`: the tiny model mishears it).
  Whisper still makes what's sent. `--ignored live_text_as_it_comes` (with
  `FSC_LIVE_MODEL` and `FSC_LIVE_WAV`) matches what a Python port heard, update for
  update.
- **A TV or a call in the background:** speech that goes on and on is checked for the wake
  phrase every 2 s. On the CPU that's a glance first (`Stt::glance`: a shorter window, no
  retries), and the usual check only if the glance is `wake::nearly` the phrase or stopped
  after a word or two. Judge changes to it by a few hundred calls over real talk: single
  ones come and go.
- **Starting:** what hearing the wake phrase takes loads first, and the reply voice after it
  in the background (`Engine::load`). What's to be said before it's in waits (`unsaid`).
- **Missing models** (`controller/downloads.rs`): at the start `AudioEvent::Ready` lists the
  files that aren't there. The voice and the live-text model are fetched at once; for
  anything else there's a notification, and the tray's **Download missing models** fetches
  what `fsc fetch-models` would. `AudioHandle::downloaded` then loads them without a restart.
  On Windows notifications are shown by the tray icon (`platform::notify_by_tray`).
- **Slow PCs:** how fast speech recognition is on this PC, and so which models it uses, is
  kept in `speech-speeds.json` beside the log (`fsc-audio/src/speeds.rs`). It's timed at the
  first start, with other models or hardware, and by **Analyze PC** (`Stt::analyze`); on the
  CPU the smallest model goes first, and where that's slow the bigger one isn't tried. Other
  starts go by what's kept, those after an update too: a minute into a version's first run
  `Stt::check` times the models in use again, gives way to anything there is to hear, and
  if things have changed forgets them, for the next start to find out. A GPU has to be slow
  at two starts, hours apart: the first time it may only be busy.
- **Drawing:** the popup draws frames only while `Backend.moving`: from anything happening
  (`with_ctl`) until the visualiser is still. Something new that moves by itself must count
  in `Controller::still`.
- **Talking over a reply:** `fsc-audio/src/echo.rs` takes the reply out of what the mic
  hears (WebRTC's AEC3, from the `sonora` crate) before the wake phrase is looked for, and
  the reply is paused once it's spotted. Without the pause, what's left of the echo hides
  the end of what the user says. The canceller is set to leave more echo than a call could:
  its usual settings also remove the user while both talk.

## Build

```sh
sudo pacman -S --needed clang vulkan-headers qt6-base qt6-declarative qt6-wayland layer-shell-qt
cargo fetch --locked && packaging/fix-shaders.sh
cargo build --release
```

Without `fix-shaders.sh`, linking fails on missing `set_rows_*_rte` symbols where `glslc` is
2026.5 or newer, as on Arch.

The first build compiles whisper.cpp and its Vulkan shaders. On a machine that
dislikes sustained all-core load, limit it: `CMAKE_BUILD_PARALLEL_LEVEL=4 cargo build -j 4`.

CI (`ci.yml`) runs every crate's tests on Linux (Debian 13), macOS and Windows, and
clippy (`-D warnings`) on Linux. It also runs `cargo deny check` (`deny.toml`): known
security advisories, unmaintained direct dependencies, yanked crates, and licences that
must suit both AGPL-3.0 and a later paid licence. A new advisory can fail CI with nothing
changed here: update the crate, or replace it as chrono was (with jiff).

Previews without running the app:
- `fscd --dump-icons DIR` writes every tray icon variant as a PNG.
- `FSC_QML_TESTS=1 cargo test -p fsc-app qml` runs the popup's and tray's own QML with a
  stand-in for the Rust side (`crates/fsc-app/qml-tests/`), without a window. It needs
  Qt's `qmltestrunner` and QML modules, so without the variable it's skipped; CI sets it
  on Linux.
- `FSC_VIZ_PNG=DIR cargo test -p fsc-app preview -- --ignored` renders the visualiser
  and the layer-mode panel.
- `FSC_SHOT=FILE.png` saves the popup to that PNG every second while it's up. With
  `QT_QPA_PLATFORM=offscreen QT_QUICK_BACKEND=software` it runs with no window on
  screen at all, so the look can be checked without taking focus (layer mode needs a
  real Wayland session; offscreen shows the window version). For a particular screen
  size, use `QT_QPA_PLATFORM=offscreen:configfile=screen.json` with
  `{"screens":[{"name":"S1","x":0,"y":0,"width":2560,"height":1440,"logicalDpi":96,"logicalBaseDpi":96,"dpr":1}]}`.

## Slow PCs in tests

Whether a decision comes out right can depend on how fast this computer is: a pause
after "um" was cut short only when the machine was busy. Every answer from a background
thread (each transcription, the end-of-turn model, loading the live-text model, the check
on talk over a reply) comes through `later::Later`, and a test can set its pace for its
own thread: `later::pace(Some(|name| …))` does the work at once and shows each answer only
after so many looks (one a 32 ms chunk), by the thread's name ("fsc-turn", "fsc-stt",
"fsc-wake-stt", "fsc-barge", "fsc-live-load"). So a slow PC is played exactly, every time.
`turn_ends` does that for the end of a turn: whisper 1 s and 2 s late with the turn model
quick, and everything 1 s late. `FSC_TRACE_TURN=1` prints what each pause was decided on.

`FSC_TEST_PACED=1` paces the voice tests the same way, as on a quick PC, and takes out
the rest of what changes from run to run (a voice says a text the same way each time):
whisper counts every run as 0.32 s, and a small model on the CPU goes through the least
of its window. The same test then hears the same words every time, on any machine. The
`voice` workflow (`.github/workflows/voice.yml`) runs them that way on CI's CPU with
`small-q8_0`, the model a PC without a fast GPU gets, and the CPU code a release ships
(`FSC_CPU_CODE`, built by `packaging/cpu-code/build.sh`), for changes to how FSC hears and
once a week; `fetch_voice_test_models` downloads what they need. Locally:

```sh
FSC_TEST_MODEL=small-q8_0 FSC_TEST_PACED=1 cargo test -p fsc-audio --release -- \
  --ignored --test-threads 1 fetch_voice_test_models turn_ends only_my_voice
```

`FSC_TEST_VOICE` gives `wake_detector_end_to_end` another voice than the configured one.
Two probes measure what whisper's English prompt does, with others to compare
(`FSC_PROBE_PROMPTS`, `|` between, `{usual}` for the usual one): `probe_trailing_fillers`
(whether a trailing "um" is written, and the end-of-turn model's answer) and
`probe_prompt_words` (words wrong in plain requests, and how many sound unfinished).

## Measuring on another computer

`fsc report` times hearing and speaking on the computer it runs on, says a reply of half
a minute through the speakers with the code a real one goes through, and counts the
pauses: the speaker waiting for the voice, and holes where the sound device ran out. It
saves that as `report-<date>.txt` beside the log, with the timings from the last real use,
and opens the folder. Quit fscd first. Speed is only worth measuring with a release's own
files (or CI's, kept 14 days with each run): a build from source is made for the PC it was
built on, and is several times faster at whisper without a GPU.

`UPDATES` in `fsc-core/src/agent/mod.rs` tells every agent to say what it's looking up,
right before the tool (`[agent] updates`), and `ANSWERING` to begin with the answer. The app flushes the sentence when the
tool starts (`AgentEvent::ToolUse`). To see how well an agent keeps to it, and when each
sentence comes, run `cargo test -p fsc-core real_claude_speaks -- --ignored --nocapture`
with `FSC_MODEL`, `FSC_BACKEND`, `FSC_UPDATES=0` and `FSC_ASK` (your own questions, a line each).

The "answered after" lines among those timings split the wait for each answer between the
agent, its tools, your permission and fscd (`fsc-app/src/wait.rs`). The log also names the
kinds of tool; the report leaves them out.

The tray's **Send performance report…** is something else: what kind of PC it is, and how
long each step took over the last week. fscd counts those as it goes
(`fsc-core/src/timings.rs`): a fixed list of steps and problems with numbers beside them,
which has no way to take any text. `fsc-core/src/perf.rs` makes the report of it, and
`fsc-app/src/controller/reports.rs` shows it in the popup and sends it on a click.

To time another step, add it to `Step`, call `took` where it happens, and add its name to
`STEPS` in `server/reports/service.js` and to `example.json` (both sides' tests read that).
The service, a Cloudflare Worker with a D1 database, refuses any name or field it doesn't
know, so deploy it before releasing the app:

```sh
node --test server/reports/test.mjs     # nothing online; needs Node 22.13 or newer
node server/reports/read.mjs            # what's been sent, by type of PC, slowest steps first
cd server/reports
npx wrangler dev --local                # try it: FSC_REPORT_URL=http://127.0.0.1:8787/v1/report fscd
npx wrangler deploy                     # needs `npx wrangler login`
```

A new database needs `npx wrangler d1 create fsc-reports`, then `d1 execute fsc-reports
--file schema.sql`, with `--local` for trying it and `--remote` for the real one.

`fsc report`'s code is `crates/fsc-audio/src/report.rs` (`fscd --report`) and
`crates/fsc-cli/src/report.rs`. `cargo test -p fsc-audio --release -- --ignored reply_`
checks the same reply against a pretend speaker.

## Parakeet and Cohere

`crates/fsc-audio/src/parakeet.rs` runs Parakeet Ultra and `cohere.rs` Cohere Transcribe 2
Nano; `packaging/parakeet/make.py` and `packaging/cohere/make.py` make their files, which are
downloaded from GitHub releases of their own (`PARAKEET_REV`, `COHERE_REV`). Which is for a
language says `models::Ear::of`, and what decides between that and whisper is
`Stt::load_knowing`:

1. The languages one hears as well as whisper's big model: that one, on the graphics (ONNX
   Runtime's WebGPU, as Supertonic) or the CPU. Parakeet has a file for each, Cohere one for
   both. Where it's best is kept in `hearing-place.json` and `hearing-place-cohere.json`;
   graphics that end fscd twice are left alone, and what's too slow at two starts isn't
   loaded again until the next version or "Analyze PC".
2. Swedish and Danish: whisper on a fast GPU, else Parakeet.
3. The rest (Turkish, Hindi, Indonesian, and "auto"): whisper.

The files aren't there at first. Whisper hears then, and how that does says which of
Parakeet's encoders to fetch: the graphics' where whisper is quick on them. Once it's there
and nobody has talked for a minute, it's loaded beside whisper, whose place it then takes if
it's of use here (`Engine::step_fetched`); if it didn't come,
it's tried again after 10 minutes, then 20, up to five times in all. A change of
language that calls for another model loads it (`Engine::suit`).

Words wrong in 50 FLEURS recordings each of 24 languages (2026-12-28): 11.0% with whisper's
large-v3-turbo, 10.9% with Parakeet on the CPU and 10.8% on the graphics. 10 to 15 s of speech
took 0.23 s with whisper on a Radeon RX 9060 XT, 0.14 s with Parakeet there, and 0.33 s on a
Ryzen 5800XT.

Letters wrong in 60 recordings each, and in 100 from other collections (Common Voice, AISHELL,
Zeroth, ClArTTS, VAIS1000):

| | whisper small, CPU | large-v3-turbo, GPU | Cohere |
|---|---|---|---|
| Japanese | 13.2, 13.3 | 4.5, 8.4 | 4.5, 6.2 |
| Chinese | 24.1, 30.4 | 9.2, 12.4 | 8.7, 8.3 |
| Korean | 8.1, 11.3 | 5.2, 4.5 | 4.2, 5.6 |
| Arabic | 10.1, 8.0 | 4.6, 2.8 | 3.1, 1.2 |
| Vietnamese | 12.5, 6.6 | 5.5, 2.0 | 3.0, 1.4 |
| Greek | 13.3 | 5.3 | 3.3 |

10 to 13 s of speech took Cohere 0.2 s on that Radeon and 0.4 s on that Ryzen.
`parakeet::tests::hears_clips` and `cohere::tests::hears_clips` hear recordings of your own.

## Supertonic's voices

Supertonic 3 (`fsc-audio/src/supertonic.rs`) makes all of FSC's speech since 0.38. Up to
then most voices were Piper's, which read phonemes from eSpeak NG: that's GPL, which
rules out a paid licence for FSC, and Supertonic sounds more alive. It reads letters. Its ten
voices speak 31 languages, among them all of FSC's but Chinese, from one download of 400 MB.
An old Piper voice in a config file becomes F5 or M5 in the same language
(`voices::in_place_of`); the setting is still called `piper_voice`, as config files and
HyprCustard know it. They're named "en-F1-supertonic", so the language still comes first, and `config::voice_for` keeps
the voice when the language changes. Supertone stopped working on it in September 2026. The
files come from their archive; the code that runs them is FSC's own, and there's no way to
train it further, as neither the means nor the recordings were released.

Measured 2026-12-27 on a Ryzen 7 5800XT with a Radeon RX 9060 XT, a reply of 15 seconds
(`supertonic_speed`):

| | Starts after | Speech made, against the time it takes to say | Processor time |
|---|---|---|---|
| Graphics | 0.09 s | 41 times as fast | 0.25 s |
| CPU, 4 cores | 0.16 s | 24 times | 2.2 s |
| CPU, one core of it | 0.3 s | 9 times | 3.2 s |

It takes 400 to 500 MB of memory. (Alan, the Piper voice before it: 39 times as fast on the
CPU, in 130 MB.)

- **Graphics or CPU:** `Tts::load` times the graphics (ONNX Runtime's WebGPU: Vulkan,
  Direct3D 12 or Metal). Under 8 times as fast, it times the CPU too, and stays with the
  graphics unless the CPU is over 1.5 times quicker, as whisper and the agent need the CPU.
  If the graphics fail while it's speaking, it says the sentence again on the CPU. Not yet
  tried on graphics built into a processor. What was found is
  kept in voice-place.json until the next version or `fsc analyze`. If fscd ends twice
  while trying the graphics, it leaves them alone (`voice_place.rs`). It needs a build with
  `--features fsc-app/voice-gpu` and Dawn's library beside fscd, which all packages have but
  Nix's. `gh workflow run ci.yml -f voice=true` has it speak on GitHub's Macs and Windows.
- **Every core:** `quick.rs` changes the models as they're loaded, or they'd use only two.
- **Steps:** its makers go from noise to speech in 8 steps, and look twice at each (with and
  without the voice and text, to go further the way those differ). That was nine tenths of
  the work. FSC does it in 4 steps with one look at each: see "Fewer steps" below.
- **Tried and dropped:** 8-bit weights are 1.5
  times as fast on the CPU but less clear on one without VNNI. A lower priority for busy
  programs did next to nothing.
- **Ends:** it leaves about half a second of quiet on both sides of everything it says;
  `trimmed` takes that off. It's also about 8 dB quieter than FSC used to speak, which `louder` makes up.
- **Numbers:** two of the ten voices said "$1,250.99" as "1,050.99". `numbers.rs` writes
  amounts, decimals and versions out in English; other languages still go as they are, and
  Hindi's numbers and Hungarian's times come out badly.
- **File names:** "notes.txt" was run together or lost its end in every language. `file_names.rs`
  writes the dot and the letters out as they're said ("notes dot tee ex tee", "notes Punkt
  T-X-T"). A new kind of file goes in one of its lists; anything not listed stays as it is.

`cargo test -p fsc-audio --release -- --ignored --nocapture supertonic_round_trip` says
FSC's own phrases in all 31 languages and has whisper hear them back. The settings above it
in `tests.rs` pick languages and voices, take your own lines, and keep the sound. Of the ten
added on 2026-12-27, whisper's full model got at most 3.0% of the letters wrong; small-q8_0,
for PCs without a fast GPU, 2 to 9%, but 17% in Latvian and 13 to 16% in Lithuanian.

`phrase_in_other_languages` says "custard fish" as a speaker of each would and checks that it
wakes. Whisper writes it in their alphabet, so `wake.rs` compares by sound
(`alphabets.rs`). Before that it never woke in Russian, Ukrainian, Hindi or Korean. Now 14
languages do 6 times in 6 with the full model, but for Turkish (3; "To start fish"), Polish
(4) and Vietnamese (5).

**Fewer steps** (`shortcut.rs`, `voices/shortcut.bin`): a copy of the model that takes the
steps was taught to land where the makers' own does (distillation, which their paper names as
the next thing to do). On 2 threads of the 5800XT it makes speech 15 times as fast as it's
said instead of 5.4. Measured 2026-12-27:

| | Runs of the model | From the sound after 64 steps | Letters wrong, 31 languages |
|---|---|---|---|
| Makers' 8 steps, 2 looks | 16 | 4.1 dB | 1.4% |
| 4 of them | 8 | 7.3 dB | |
| Taught, 4 steps, 1 look | 4 | 3.5 dB | 1.3% |

Pitch, brightness, clearness and the quiet in pauses are the same to 0.2 dB or semitones, and
listening blind, back to back, to six voices, they could hardly be told apart. How it was
done, so it can be done again:

- 4,160 texts out of FSC's own translations and documentation, in 31 languages, said by the ten
  voices, mixes of them and our four, 0.8 to 1.25 times as fast as usual. No recordings, so no
  licence but the model's.
- The makers' model takes each from noise to speech in 32 steps, with guidance, closer
  together at the start: `t = u - 0.4 (cos(πu/2) - 1 + u)`. Its place after each quarter is kept.
- The copy is given one of those places and learns to reach the next in one step (2,400
  rounds of 8 texts, Adam, 3e-4 falling), then, for half of 800 more, to go all the way from
  the noise on its own. The makers' weights stay as they are: what's learnt is a product of two
  narrow matrices (rank 32) for each big weight, and a change to each number of the small ones.
- Only spacing the steps better, or learning how much each should count, wasn't enough: 5 steps
  with two looks came to 4.8 dB. Rules that go by the steps before (Adams-Bashforth) were worse
  than plain ones.

`FSC_TEST_SHORTCUT=none` has the tests go the makers' way, and a file's name another one's.

**FSC's own voices** (`voices::OWN`: a woman and a man each of British, US, Nigerian and Australian
English, Latin American Spanish, Arabic, German, Polish and Russian, a French woman and a Canadian French
man, in `fsc-audio/voices`) run on the same download. A voice file isn't tied to a language, so each is listed for all of them. A voice is 50 rows of 256
numbers for its sound and 8 of 16 for its timing. The British and US ones were made from 2026-12-27 on, from VCTK's
recordings, with the scripts on the branch `voices` (`voices-lab/README.md` has what was learned):

1. The recordings cleaned of hiss and breaths first: Supertonic learns those as part of the
   voice, and the first try had them in every pause. Then, for each of 47 people, the numbers
   with which it best explains their recordings.
   Done to Supertonic's own F3 and M2 from their sound alone, it gave them back (0.92 and
   0.93 alike to CAM++, where two clips of one person are 0.85).
2. The average of a group: 14 women and 10 men for the British ones; for New York and New
   Jersey the only four there are, the women's numbers moved by the average difference
   between women and men for the man, and the other way round.
3. Changes that take it away from every person recorded, leaving the accent, and its timing
   set so that it talks as fast as F5. Moved too far, a voice stutters on short phrases
   ("Sorry, sorry"), which only a literal listener shows: whisper small tidies it.
4. Crispness, on 2026-12-28. Up to 0.39 they were muddier than Supertonic's ten: an average
   blurs vowels and treble, turning recordings into voices softens consonants, and the
   recordings' hiss comes along. Supertonic's eight American voices less VCTK's Americans
   (women and men apart) share an accent, so what's between them is mostly how clean the
   sound is; 0.6 of that was added to each voice. At 1.0 they're crisper still, but lose some
   of their character. Mixing in F5, or going further from the average of the ten, was worse.

| | Before | Now | F5, M5 |
|---|---|---|---|
| How far vowels' peaks stand out, women | 6.6 dB | 7.0 to 7.1 | 8.3 |
| The same, men | 6.6 to 6.8 dB | 7.1 to 7.4 | 7.2 |
| Change of level at consonants, 3 to 8 kHz | 8.6 to 10.1 dB | 10.0 to 11.6 | 11.1, 9.5 |
| Sound at 12 to 16 kHz (hiss), women | −24 to −29 dB | −29 to −33 | −41 |

The person recorded who's most like each is 0.42 to 0.53 alike to CAM++; people's most alike
stranger among them is 0.53 on average, 0.66 at most. The plain averages were 0.62 to 0.67. The
middle of their pauses is at about −55 dB, as F5's and M5's.

**Nigerian English and Latin American Spanish**, on 2026-12-30: the same steps, from Google's
recordings (OpenSLR 70; 61 and 71 to 75, two women and two men each of six countries but no men of
Puerto Rico), made for speech synthesis: 48 kHz, quiet rooms, full treble. That matters more than
anything else: voices from recordings that stop at 8 kHz were scratchy, whatever was done to them,
though the usual scores, which hear no higher, called them clean.

The Spanish ones' volume swelled by up to 4.4 dB through some sentences, where others' falls by
about 2; 0.6 of crispness added to that in Spanish, and so did going away from the people
recorded. So their shares and the crispness were searched for together, for a steady volume too:

| | Volume off the usual course, Spanish / English | Worst swell | Treble in "s", 8-14 against 4-8 kHz | Most like someone recorded |
|---|---|---|---|---|
| British woman, man | 0.7 / 0.7, 0.9 / 1.0 dB | 0.4, −0.5 dB | −1, −4 dB | |
| Nigerian English woman, man | 1.2 / 1.2, 1.2 / 1.0 dB | 1.5, 1.4 dB | 3, −6 dB | 0.60, 0.55 |
| Latin American Spanish woman, man | 1.3 / 0.9, 0.8 / 1.1 dB | 1.1, 1.6 dB | −1, −8 dB | 0.55, 0.49 |

The eight before them in all 31 languages through the app (2026-12-30, 13 of FSC's own phrases each): 0.8 to 1.5% of
letters misheard on average, F5 and M5 1.5 and 1.2%; worst in Hindi, for F5 and M5 too (8 to 16%).

**Australian English, Canadian French and Arabic**, later that day: from Mozilla Common Voice 26.0, which
people record at home, so its speakers were measured first and only those kept whose recordings are 48 kHz
with sound to 13 kHz or more, in a quiet room. Searched for as the Spanish ones were:

| | People | Volume off the usual course, own / English | Worst swell | Most like someone recorded | The two most alike of them |
|---|---|---|---|---|---|
| Australian English woman, man | 12, 12 | 1.1 / 1.0, 0.9 / 0.8 dB | 1.4, 1.0 dB | 0.41, 0.41 | 0.57, 0.52 |
| Canadian French man | 12 | 0.7 / 1.0 dB | 1.0 dB | 0.37 | 0.58 |
| Arabic woman, man | 5, 13 | 0.9 / 0.7, 1.2 / 1.1 dB | 1.0, 0.5 dB | 0.50, 0.34 | 0.60, 0.59 |

At F5's pace the Canadian and the Australian man slurred short questions in other languages ("May I delete a
file?"), which their own language and English didn't show: try a new voice in all of them. Taking 1.15
times as long as F5 helped, a different crispness didn't. A Canadian woman, of only 6 people, stayed too
near one of them or swelled, and was left out.

These five in all 31 languages: 1.4 to 1.7% of letters misheard on average, F5 1.5% (the two men 2.3 and 2.7%
at F5's pace); over 5% only in Hindi (9 to 12%).

**French and German** (2026-12-31): the French woman from Vibravox's headset microphone (48 kHz, people who
signed for it), the German pair from HUI-Audio-Corpus-German's other readers (LibriVox, 44.1 kHz), which
doesn't say who is a woman, so that went by pitch. Chosen and searched for as the ones before:

| | People | Volume off the usual course, own / English | Worst swell | Most like someone recorded | The two most alike of them |
|---|---|---|---|---|---|
| French woman | 12 | 0.9 / 1.2 dB | 0.9 dB | 0.50 | 0.65 |
| German woman, man | 12, 12 | 0.6 / 1.1, 1.0 / 0.9 dB | 0.5, 1.1 dB | 0.42, 0.43 | 0.56, 0.53 |

In all 31 languages: 1.1 to 1.2% of letters misheard, at F5's pace; over 6% only in Hindi (9 to 14%).

**Polish and Russian** (2026-12-31): Polish from PWr AZON (44.1 kHz; its folders aren't people, so
they were put together by voiceprint) and LibriVox's readers, Russian from LibriVox alone, its text
written down by whisper. The Russian pair first grew louder within a sentence by 2 dB; the search then got a price for
just that:

| | People | Volume off the usual course, own / English | Worst swell | Most like someone recorded | The two most alike of them |
|---|---|---|---|---|---|
| Polish woman, man | 10, 9 | 0.6 / 0.9, 0.9 / 1.3 dB | 0.9, 1.2 dB | 0.42, 0.47 | 0.54, 0.61 |
| Russian woman, man | 9, 5 | 0.9 / 1.2, 0.9 / 0.6 dB | 1.4, 1.1 dB | 0.39, 0.40 | 0.54, 0.48 |

The first Russian woman sounded weak: her harmonics stood 9 dB over the noise between them, with 60% of her speech
voiced, where the women approved before have 13.5 to 15 dB and 72 to 82%. With that in the search, and
a direction to go in (the mean of the Polish women who came out firm less that of the breathy ones), she came to 13 dB and 75%.

The two women speak at 1.15 and the Russian man at 1.08 times the length, which was clearer. In all 31 languages, one
run each: 1.3 and 1.1% of letters misheard for the Polish woman and man, 0.8 and 0.7% for the Russian
ones. Over 8% only in Hindi (9 to 17%).

**"Read"** is said as in "I read it yesterday" by all the voices, Supertonic's own too, and in some it
was taken for "write" in up to 16 of 40 takes of "May I read a file?". `present.rs` spells it "reed"
where it's clearly in the present, and then none was. The noise a sentence starts from is always
the same, so a slip in the app is there every time: try other takes to see how likely one is.

People's most alike stranger among them, on average and at most: Nigerian women 0.61 and 0.69, men 0.58
and 0.68; Spanish women 0.54 and 0.63, men 0.43 and 0.50.

The British ones say "grass" and "path" as F5 and M5 do, the only British ones of
Supertonic's ten. Nothing measured tells New York from other American accents in these
recordings, so that rests on listening. Northern England's vowels ("bus") didn't carry over.

## Recognising the user's voice

`crates/fsc-audio/src/speaker.rs`: 3D-Speaker's CAM++ (zh-en "advanced", 192 numbers,
Apache 2.0) through ONNX Runtime, fed Kaldi filterbank features computed in Rust as
sherpa-onnx computes them. A voice counts as the user's when its print's cosine with
theirs is 0.3 or more (`SAME`). Measured 2026-12-20 on LibriSpeech test-clean (40 voices)
and three AMI meetings, at 0.3: the user is never refused in quiet, 2% of the time over a
TV 10 dB quieter (1.5 s) or 5 dB quieter (3 s); about 3% of other voices' clips get
through. It was the fastest of five models tried (30 ms for 3 s on one core) and the best
over a TV and in a real room. Prints use only the speech in a recording (`speech_only`):
silence makes all voices look alike.

- `FSC_SV_REF=DIR cargo test -p fsc-audio --release -- --ignored sherpa` checks the
  prints against sherpa-onnx's own (`DIR/ref.json` with the clips as raw f32, made by its
  Python package).
- `cargo test -p fsc-audio --release -- --ignored only_my_voice` learns one voice
  from a passage and checks that only it wakes the wake detector, over talk too.
- The log's *like theirs* lines give every score: ask for them if it ignores someone, or
  lets the TV through.

## Talking over a reply

In a conversation, `Barge` (fsc-audio) watches the held mic while a reply plays, on the
same echo-cancelled audio and VAD as the wake phrase (`WakeDetector::tap`). A voice
onset pauses the player at once, if it starts at least `BARGE_ABOVE_FLOOR` (10 dB) above
the floor (the mean of what's left of our own voice over about 2 s) and isn't much
quieter than the user. Then, from how long they talk (`BARGE_GOING_ON`, 1.2 s), the
transcript (nods, stop words, at least 3 words for a short remark, our own words coming
back) and the voice print, it either resumes or stops the reply and hands the mic to a
follow-up `Listening` that starts with what was said (`AudioEvent::Interrupted`).

Measured in the virtual-mic rig with FSC's speech played through a room impulse response
into the fake mic (as in the echo rig): onsets from the echo were up to 8 dB above the
floor, the user's 13 to 18 dB, in a room where the speaker is as loud as the user and
one 6 dB louder. `short_words_over_speech` (ignored) checks that no
nod is read as a stop. Set `FSC_TRACE_BARGE=1` to log each onset's level above the floor.

## Spoken commands

`fsc_core::commands` holds a fixed list of phrases per language (and English's, heard in
every language). `heard` matches only the whole utterance, after taking fillers and
polite words off either end, so a question that mentions "stop" isn't one. The engine
checks what's said over a reply (`step_barge`, before the nod rules) and emits
`AudioEvent::Command`; the controller checks follow-up transcripts and what follows the
wake phrase. "Wait" holds the reply (`Engine::held_since`, not resumed by the wake
phrase's 2 s timeout) until "go on" or `HELD_MAX`.

What's said over a reply is heard with `Listen::Over`, a prompt listing the commands and
nods (English only; other languages' prompts get read into short answers). In
`commands_over_speech` (ignored; four of Piper's voices then, 68 cases) it heard 66 right against 62
with the usual prompt, and turned no nod or noise into a command, though noise comes out
as "Yeah." with it: so it isn't used while a permission question is open.
`phrases_are_unambiguous` checks every language has phrases and none means two things.

## Releasing

First run `packaging/release/check.py`. It checks whether anything the app depends on has
changed since the last release was tested:
- **Agents** (claude, codex-acp, codex, agy, opencode): checks the installed version against
  the one recorded in `packaging/release/tested.json` and against the newest upstream. If an
  agent's version changed, its real end-to-end tests run again (`--live` reruns them all).
- **Packages:** checks that every PKGBUILD package still exists.
- **Crates:** shows available Rust crate updates.
- **Models:** checks that the default speech models still download, and whether they
  changed upstream.
- **CI:** checks the GitHub Actions versions.
- **Style:** checks that HyprCustard's style numbers and shader are the ones here, and
  whether what FSC is drawn after has changed there.
- **Build:** runs `cargo test` and clippy.

Speech-model downloads are pinned to upstream revisions, with a SHA-256 for every file,
in `crates/fsc-core/src/model_hashes.rs`. It's generated by
`packaging/release/model_hashes.py`. Rerun that script when check.py notes a newer
revision you want, or after changing `voices.rs` (`--keep` stays on the same
revisions). Then test speech again.

Fix anything marked FAIL and read the WARNs. Then rerun with `--record` to save what was
tested, and commit `tested.json` with the release.

Bump `version` in `Cargo.toml` and `pkgver` in `packaging/arch/PKGBUILD` (they must match),
run `cargo update -w`, regenerate `packaging/arch/.SRCINFO` (`makepkg --printsrcinfo`),
commit, then `git tag vX.Y.Z && git push origin main vX.Y.Z`. If `ci` passed on the commit
before, don't wait for it again: the version is all that changed, and every release
workflow tests its build, or at least runs it, before publishing it.

The tag starts four workflows at once, which take 10 to 25 minutes:
- `package` builds, signs and publishes the Arch package to the `repo` release.
- `macos-app` and `windows-app` attach their files and checksums to the tag's GitHub
  release. They start from what `ci` built on `main`, so push `main` first when the
  dependencies changed. A tag with a suffix, like `v0.10.0-beta.1`, makes a pre-release and
  skips the Linux packages.
- `deb` does the same for Debian and Ubuntu, and updates their apt repositories.

Then run `packaging/release/finish.py`. It points
[homebrew-tap](https://github.com/ManofJELLO/homebrew-tap) and
[scoop-bucket](https://github.com/ManofJELLO/scoop-bucket) at the new version as soon as
each one's zip is up, waits for the workflows, and says if one failed. The templates for
both are in `packaging/homebrew/` and `packaging/scoop/`.

## The name

It was Fishsticks & Custard up to 0.31. What's seen says Custard Fish; what other programs
know it by keeps the old name, because changing that would break what people have:

- the app and bundle ID `dev.fsc.FishsticksAndCustard` (window rules, launchers, macOS
  permissions), the tray's ID, and on Windows the installer's `AppId` and its folder
- the apt repositories' Origin and Label (`apt update` stops when they change)
- files with the old mark in `memory.rs` and `conversations.rs`, which are still read
- `packaging/arch/fishsticks-and-custard.asc`, a copy of the signing key: HyprCustard and the
  README up to 0.31 fetch it from there

And for updates from those versions, a release also has the Windows zip, the pacman database
and an empty `.deb` under the old name, the Scoop bucket has both manifests, the tap a
`cask_renames.json`, and the flake aliases. GitHub sends the old address on to this one for
as long as nobody makes a repository of the old name.

## Screenshots

The README images in `docs/images` come from a separate test instance of `fscd`, so
they never show your own conversations or settings. It runs with its own
`XDG_CONFIG_HOME` (wake word off, `speak = "never"`, plus a copy of your `qt6ct` folder
for the colours) and `XDG_DATA_HOME`, a short `XDG_RUNTIME_DIR`, an empty
`PIPEWIRE_RUNTIME_DIR`, and `QT_QPA_PLATFORM=offscreen QT_QPA_PLATFORMTHEME=qt6ct
FSC_SHOT=popup.png`, so nothing appears on screen. `fsc show` and `fsc ask "…"` fill the
popup; `fsc hide` then `fsc show` fits it to what's in it before the capture. The corners
are rounded in ImageMagick.

`packaging/icons/custard-fish/generate.py` draws the icon, as the SVGs beside it; the tray
icon in `icon.rs` is built from those. After a change to it, rebuild, run
`fscd --dump-icons DIR` (in the test instance), then `packaging/icons/make.sh DIR`, which
makes the app icon, the Windows Setup's pictures and `tray-icons.png`. The macOS picture is a
screenshot taken on a Mac.
