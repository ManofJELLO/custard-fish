# The phone app

Your phone as a remote for Custard Fish on your computer. Being built on the `phone`
branch: so far a trial app and a stand-in for the computer's end.

- `crates/fsc-phone`: the link. `message.rs` is what the two say to each other, `code.rs`
  the pairing code, `phone.rs` the phone's end, which the app calls through UniFFI. The
  connection is [iroh](https://docs.rs/iroh)'s: dialled by the computer's public key,
  encrypted, direct where it can be, else through a relay.
- `android/`: the app. The phone hears and speaks by itself (`Hearing.kt`: only
  Android's on-device recognizer; `Speaking.kt`: only voices that need no server), so
  that text is all that travels.

## Building and trying it

`android/build.sh` builds it. It needs JDK 21, the Android SDK (platform 37.0, build
tools 37.0.0, NDK 30.0.16248370), `cargo-ndk`, and Rust's `aarch64-linux-android` target,
which Arch's `rust` package doesn't have (rustup does).

    cargo run -p fsc-phone --example trial -- FOLDER   # the computer's end; Claude answers
    cargo run -p fsc-phone --example ask -- FOLDER/code "a question"   # a pretend phone

The trial app reads the code from `files/code` in its own folder (`adb shell run-as`).
From `adb`, `am start ... --es clip NAME.pcm` has it hear a recording from `files/clips`
at the next question, and `--ez compare true` hears them all into `files/clips.txt`.

## Measured on a Nothing Phone (2), Android 16 (2026-12-26)

- 120 recordings (5 Piper voices, 12 sentences, clean and with an echoing room and
  noise): the phone got 2.0% of the words wrong, whisper large-v3-turbo-q5_0 1.6%,
  small-q8_0 2.9%. `phone_clips_` in `fsc-audio`'s tests makes the recordings.
- Held power button to an open microphone: 0.07 s, asleep and locked too. (Android
  itself waits 0.5 s to call it held.)
- Question sent to the first spoken word: 1.2 to 1.6 s, 0.6 to 1.0 s of it Claude's; about the same
  through the relay.

## Worth knowing

- One `SpeechRecognizer`, kept: made anew for each question it's still busy with the last.
- With a recording, and at times without, the final result is empty: the words came in
  `onPartialResults` and `onSegmentResults`.
- Android wants an assistant to have a `RecognitionService` of its own. Other apps keep
  using the phone's usual one.
- The relay's address test shows up at the computer as failed connections from
  `*.relay.n0.iroh.link` port 7842. They're harmless.
- When the computer goes away without a word, the phone takes up to half a minute to
  notice.
