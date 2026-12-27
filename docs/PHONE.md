# The phone app

Your phone as a remote for Custard Fish on your computer. Being built on the `phone`
branch: so far a trial app and a stand-in for the computer's end.

- `crates/fsc-phone`: the link. `message.rs` is what the two say to each other, `code.rs`
  the pairing code, `phone.rs` the phone's end, which the app calls through UniFFI, and
  `link.rs` what keeps its connection going. The
  connection is [iroh](https://docs.rs/iroh)'s: dialled by the computer's public key,
  encrypted, direct where it can be, else through a relay.
- `android/`: the app. The phone hears and speaks by itself (`Hearing.kt`: only
  Android's on-device recognizer; `Speaking.kt`: only voices that need no server), so
  that text is all that travels. Or, when one of the computer's voices is picked, the
  computer speaks (`fsc_audio::Aloud`), and its sound travels as Opus, 32 kbit/s
  (`sound.rs`, played by `Playing.kt`). If it can't, the phone's voice says it.
- `Microphone.kt` opens the microphone when a finger touches the button, and keeps all
  it hears for the recognizer. Left to open it by itself, that missed the first second.

## Building and trying it

`android/build.sh` builds it. It needs JDK 21, the Android SDK (platform 37.0, build
tools 37.0.0, NDK 30.0.16248370), `cargo-ndk`, and Rust's `aarch64-linux-android` target,
which Arch's `rust` package doesn't have (rustup does).

    cargo run -p fsc-phone --example trial -- FOLDER   # the computer's end; Claude answers
    cargo run -p fsc-phone --example ask -- FOLDER/code "a question"   # a pretend phone

The trial app reads the code from `files/code` in its own folder (`adb shell run-as`).
From `adb`, `am start ... --es clip NAME.pcm` has it hear a recording from `files/clips`
at the next question (`A.pcm,B.pcm`: at the next ones), `--ez compare true` hears them all into `files/clips.txt`, and
`--ez voices true` opens the list of voices, `--es pick ID` picks one, and `--ez quiet true`
makes it do everything without a sound. How long each part took is kept in `files/times.txt`.

## When the connection breaks

Nothing tells a connection that the phone has gone from Wi-Fi to a hotspot. So `link.rs`
wants a sign of life within 4 s of anything it says, and asks for one every 3 s while an
answer is awaited. Without it, it connects anew and asks the same question (same `id`)
again, saying how much of the answer it `have`s and has `heard`; the computer goes on from there and
never asks its agent twice. It gives up 30 to 40 s after the last word from the computer,
and says why. The app passes on Android's network changes (`network_changed`), and hangs up
a minute after it's out of sight. `link.rs`'s tests break the connection in each way.

## When they're done talking

Android would send "What was the" at the first pause. So it listens piece by piece (a
"segmented session"), and `wait_for_more` says how long to wait after each: 3 s after
"what was the" or "um", 0.25 s after a whole question, in between when it can't be
sure. Speech in the meantime goes on with the same question. Android's own question marks
don't count: it puts one after "What was the", too.

Any sound puts that off, as it may be the next word: but only by 1.5 s, unless words do
come. A mere "mmm" used to cancel it, and the question stayed on "Listening" until
Android gave up. After 3 s without a new word it's the end, whatever Android says.

## Asking early

Android says that they've stopped 0.8 s after they have, and then comes the wait above.
So the question goes out as soon as it may be all: 0.35 s of quiet at the microphone
(`quiet.rs`) with no new words, or 0.7 s without new words where it's never quiet. The
answer waits in the app (`Early` in `Talk.kt`) until they're surely done. If they go on,
it's stopped and the longer question asked in its place; nobody hears of it.

**For fscd's end:** an early question may be half of one, so its agent must not *do*
anything for it, only think, until the app says that it stands; and a dropped one should
leave nothing in the conversation. The trial's Claude has no tools, and is interrupted.

## Pause, Stop, and the big button

A phone is used among other people and noises (the user, 2026-12-27). So it listens only
when it's asked to, by itself after an answer only if they chose that, and anything can be held:

- **Tap to talk**, which is **Send** during a question: no need to wait for quiet.
- The switch "Send when I go quiet" (on at first): off, a question goes only by "Send", and
  nothing leaves the phone before that, no early question either. After a minute's silence
  it's paused, not sent. (Android's recognizer gives up after some 10 s; it's started again
  on the same microphone.)
- The switch "Listen again after each answer" (off at first) keeps a conversation going.
  Pause holds it, whether it's speaking or listening, and Continue goes on with the same.
  After 30 s in which nobody says anything it pauses itself, and it does so in place of
  listening when it's out of sight.
- **Pause / Continue**: a question keeps its words with the microphone off; an answer stops
  where it is (Android's own voices: at the start of the sentence); one that's still
  being thought of comes in writing only.
- **Stop** drops it. Leaving the app in the middle of a question pauses it.

The three never move or go. For a second after a question went out by itself, a tap that
was meant for "Send" does nothing.

## Measured on a Nothing Phone (2), Android 16 (2026-12-26)

- 120 recordings (5 Piper voices, 12 sentences, clean and with an echoing room and
  noise): the phone got 2.0% of the words wrong, whisper large-v3-turbo-q5_0 1.6%,
  small-q8_0 2.9%. `phone_clips_` in `fsc-audio`'s tests makes the recordings.
- Held power button to an open microphone: 0.07 s, asleep and locked too. (Android
  itself waits 0.5 s to call it held.)
- Question sent to the first spoken word: 1.2 to 1.6 s, 0.6 to 1.0 s of it Claude's; about the same
  through the relay.

- From the first written words to the first sound, on a desktop's CPU: Alan 0.5 to 0.7 s,
  Supertonic 0.6 to 1 s. A first sentence must be complete before it's said.

## Worth knowing

- The held power button and the icon each open a window of their own (two tasks). The old one's
  `onStop` comes 0.4 s after the new one has begun to listen, so only the last may stop it.
- Turned on its side, the phone made the window anew, and the old one's `onStop` ended the
  listening that the power button had just begun. So the app stays upright, and takes such
  changes itself (`configChanges`).
- A power button held for less than 0.5 s only wakes the phone. With the app in front since
  before, that looks as if it had opened and didn't listen.
- Kill the app's process a few times and Android stops starting it as the assistant: holding
  power does nothing until it's installed again (`dumpsys voiceinteraction`: `mService=null`).
- One `SpeechRecognizer`, kept: made anew for each question it's still busy with the last.
- With a recording, and at times without, the final result is empty: the words came in
  `onPartialResults` and `onSegmentResults`.
- Android wants an assistant to have a `RecognitionService` of its own. Other apps keep
  using the phone's usual one.
- The relay's address test shows up at the computer as failed connections from
  `*.relay.n0.iroh.link` port 7842. They're harmless.
- Its voices all call themselves the same quality (400), so only ears can choose one.
