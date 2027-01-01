# The phone app

Your phone as a remote for Custard Fish on your computer. (How to use it is in the
[README](../README.md#your-phone).) Being built on the `android-app`
branch: the computer's end is in fscd, the app's in `android/`.

- `crates/fsc-phone`: the link. `message.rs` is what the two say to each other, `code.rs`
  the pairing code, `computer.rs` the computer's end (feature `computer`), `phone.rs` the
  phone's end (feature `phone`), which the app calls through UniFFI, and `link.rs` what
  keeps its connection going. The
  connection is [iroh](https://docs.rs/iroh)'s: dialled by the computer's public key,
  encrypted, direct where it can be, else through a relay.
- `android/`: the app. The phone hears and speaks by itself (`Hearing.kt`: only
  Android's on-device recognizer; `Speaking.kt`: only voices that need no server), so
  that text is all that travels. Or, when one of the computer's voices is picked, the
  computer speaks (`fsc_audio::Aloud`), and its sound travels as Opus, 32 kbit/s
  (`sound.rs`, played by `Playing.kt`). If it can't, the phone's voice says it.
- `Microphone.kt` opens the microphone when a finger touches the button, and keeps all
  it hears for the recognizer. Left to open it by itself, that missed the first second.
- `crates/fsc-app`: `phones.rs` is fscd's side of the link (which phones there are, answers
  said aloud), `controller/phones.rs` what a phone's questions do there.

## What it looks like

As the computer's: HyprCustard's three styles and the original, light or dark as the phone
is. The app has no colours or shapes of its own. `crates/fsc-look` works them out for both,
from the numbers HyprCustard writes (`fsc-app/src/draw/spec.rs`), and `look.rs` hands the app
one `Shape` for each thing it draws; `Drawing.kt` draws them, and nothing else does. So a
change there reaches the phone with the next build.

- Soft shadows are drawn by HyprCustard's own shader, turned into Android's AGSL at run time
  (`shader()`). Before Android 13 there's none, and shapes are flat.
- Acrylic is the phone's wallpaper, blurred by `FLAG_BLUR_BEHIND`; the window's background
  blur did nothing on the Nothing Phone. A window that's opaque at first stays so, and shows old
  frames through itself: it's translucent from `onCreate` on. While the phone can't blur
  (it's saving its battery) the ground is nearly opaque.
- The bars are the popup's (`viz.rs`), of the real sound, at both ends.
- Between two things that stand out there's `gap` (cards: `gap_cards`), wide enough that no
  shadow gets to its neighbour: a test works that out from the shadows. Buttons in the three
  styles have HyprCustard's corners (8); pills are the original's.
- What scrolls fades out where it goes on (`fading`), and doesn't at its end.
- The text has the room: the three controls are one row, and problems and hints show where
  it otherwise says which computer it is.
- Nothing moves by itself. The conversation follows new text only while it's at its end; the
  permission card covers it, and what shows and hides has its room at all times.

## The conversation, and a locked phone

The phone shows the computer's conversation, whoever asked: `FromComputer::Conversation` says
which turns there are, `Turn` what each says, and only what changed is sent. **New** (two
taps) begins another, on both. While the phone is locked it shows only what was asked on it
last, and neither the settings nor **New** can be used.

A question that couldn't reach the computer goes back to where it was typed or said, and
**Send** asks it again.

Before an agent looks something up it says so, and that has to be heard then, not with the
answer. Voices speak a sentence once something follows it, and nothing does while the agent
is at work: so fscd sends the break between the two parts as the tool starts
(`Question::works`). Meanwhile the app says "Thinking" again.

## Its language

The phone's, or one that Android keeps for this app alone (`res/xml/languages.xml`; the settings
open that page). `Texts.kt` looks at it each time the app comes into sight.

- What the app says is in `crates/fsc-phone/ui/<code>.toml`, by its English text, as the
  computer's is: `tr("Send")`. A test in `words.rs` reads the Kotlin files and fails if a language
  lacks a text, or has one that isn't shown. For a new language: a file there, a line in `words.rs`
  and one in `languages.xml`.
- The word at the top is drawn in dots, smaller if it's long. Where the dot font hasn't the letters
  (Chinese, Japanese, Korean, Arabic, Hindi, Vietnamese) it's written.
- The computer is told the language as they connect (`Hello`). Its agent is told to answer in it, the
  voices it offers are for it, and it sends the permission question as a whole sentence in it. A
  language we have no texts for is still heard, answered and spoken, with the app in English.
- What goes wrong on the computer is sent in English, and the app says it in its language if it's one
  of `message::ERRORS`.
- If the phone hasn't a voice for it, the computer's first one speaks; if that has none either, the
  answer is there to be read.
- An answer is cut into sentences as on the computer (`fsc_core::speech_text`), with its
  abbreviations and lists.

## When the computer hears

With the setting "Let my computer hear me", or by itself when the phone can't hear its
language (`Hearing.knows`), the phone sends its sound instead (`Afar.kt`; Opus, 24 kbit/s) and
the computer writes it: `fsc-audio/src/afar.rs`, with the speech detector, end-of-turn model and
speech model that its own microphone has, and beside that. Nothing is recorded or asked there: the words
come back (`Hearing`, `Quiet`, `Said`), and what's done with them is up to the app, as with its own.

- Its end is counted in sound, not by the clock, as that comes in lumps over a weak network.
- The phone keeps what was said until it's written. If the line breaks, all of it goes again, and the
  computer takes the packets it hasn't had.
- The words show while they're said if the model takes less than 0.4 s for them, else at each pause.
- It knows the languages of the model that's loaded for the computer's own language (`Stt::knows`): with
  Whisper all of them (`….en` models only English), with Parakeet most of Europe's, with Cohere its 14.
  For another the phone is told so, and nothing is made up.
- On a desktop with a graphics card that was busy with something else, the question was written 0.6 to
  0.7 s after its last word.

## Connecting

The app reads the code with the camera (`ScanPage.kt`: CameraX and ZXing, on the phone). It
deliberately doesn't open `custardfish:` links: any web page or app could send one, and
connect the phone to somebody else's computer.

## The relay

Where no direct way can be found (some mobile and company networks), the connection goes through a
relay: a server that both ends call. It sees their addresses and how much they send, but can't read
it. iroh's public ones are used, which are meant for trying things out and come without a promise.
`[phone] relay` names another, run with iroh's `iroh-relay`. fscd then uses only that one (from its
next start), and so does a phone paired from then on: the code has its address. Phones that were
paired before find the computer there, too, as iroh looks up where it is now.

## A headset

Answers go to a Bluetooth headset by themselves. Its microphone is used when the conversation
was begun with its button, or always with the setting (`Headset.kt`). Until it's ready the
phone's own hears, so no word is lost.

Any app can send what the button sends, so the app only begins to listen if Android itself did.
Where Android doesn't say who it was, the app just opens, and **Tap to talk** does the rest.

## Which phones, and what they may do

- Nothing listens until **Connect a phone (alpha)…** is chosen, and then only for as long as there's
  a code or a phone. The code works once, for ten minutes, and while its window is open. While
  none is out, a stranger is turned away without a word of its being read.
- A phone is known by its key. `phones.json` has theirs and this computer's own, readable by
  the user only. **Settings ▸ Phone** removes one: what it had asked stops, and its line is cut.
- What a phone asks is done once, however often it's sent: when a line breaks, it's sent again.
  The numbers of the last ones are in `phones.json`, too, so that a restart of fscd in the
  middle of one doesn't begin it anew; the phone is told that it was stopped.
- It can ask, stop, have a voice say something, and answer the permission questions its own
  question led to. That's all there is in `FromPhone`: not what `fsc` can do.
- A permission question goes to the phone that asked, and is refused after 5 minutes. The
  card has **Allow once**, for which the phone must be unlocked, and **Deny**. **ALWAYS** is
  only on the computer. Nothing can be allowed there unless all of it was shown: fscd checks
  the length (8000 letters), the app that they scrolled to the end. Letters that don't show
  are written out. As on the computer, writing a file shows its name, not what goes in it.
- Anybody can ask a locked phone something, and an agent in a mode such as **Auto** acts
  without a question. So `Ask` says whether the phone was `unlocked`. If it wasn't, or an older
  app doesn't say, the agent is put in its mode that asks first until the next question that
  needn't be (`Conn::careful`); the **Mode** menu goes on showing the user's. It has to ask to see
  the screen even where that's always allowed (`for_locked_phone`), and "/" doesn't begin a command:
  one of the user's own can allow itself things. If it can't be,
  the question isn't asked. What is always allowed still is, such as reading and web searches,
  and the agents' own folder can be written to. An agent of one's own (`[acp]`) is put in the
  mode it starts in, which may not ask: its owner has to know.
- With **Talk while locked** off (`Talk.whileLocked`; on unless they change it), a locked phone shows
  nothing of the conversation and asks nothing. The held power button then brings up Android's
  unlocking first, and listens after it. An answer that was asked for before goes on being said,
  and can be paused and stopped.
- Other apps can't draw over this one (`setHideOverlayWindows`), so none can hide what "Allow once"
  is about. The phone's key is left out of backups and of what's copied to a new phone.

## In the conversation

A phone's question joins the one conversation, marked with a phone, beside longer work if the
agent is busy. The computer neither speaks nor opens the popup for it, and goes on with
whatever it was doing. The agent is told that its user isn't at the computer.

## Building and trying it

`android/build.sh` builds it (`assembleRelease` for the one that's released: a third of the
size, and signed if `CUSTARD_FISH_SIGNING` names the file that says with what). Its version is the
project's. It needs JDK 21, Python 3, the Android SDK (platform 37.0, build
tools 37.0.0, NDK 30.0.16248370), `cargo-ndk`, and Rust's `aarch64-linux-android` target,
which Arch's `rust` package doesn't have (rustup does).

    fsc connect-phone > code
    cargo run -p fsc-phone --example ask -- code "a question"   # a pretend phone
    cargo run -p fsc-phone --example ask -- code @FILE.pcm      # the same, spoken

    android/build.sh testDebugUnitTest                          # reading the code in a picture

The debug build has an entrance that only `adb` may use, `am start -n
io.github.manofjello.custardfish/.Trial` (`src/debug/AndroidManifest.xml`), with:

- `--es clip NAME.pcm`: hears a recording from `files/clips` at the next question
  (`A.pcm,B.pcm`: at the next ones); `--ez compare true` hears them all into `files/clips.txt`.
- `--es type "a question"`, `--es pair CODE`, `--es pick VOICE`.
- `--es page Talk|Settings|Scan` and `--es style ORIGINAL|NEUMORPHIC|NEUBRUTALISM|ACRYLIC`.
- `--ez quiet true`: everything without a sound. `--ez unlocked true`: shows what an unlocked
  phone does. It can allow nothing more by that.

How long each part took is kept in `files/times.txt`. `android/build.sh -Pbeside
assembleDebug` makes a second app (`….custardfish.beside/io.github.manofjello.custardfish.Trial`)
with pairing and settings of its own, so that tests leave the one in use alone.

## When the connection breaks

Nothing tells a connection that the phone has gone from Wi-Fi to a hotspot. So `link.rs`
wants a sign of life within 4 s of anything it says, and asks for one every 3 s while an
answer is awaited. Without it, it connects anew and asks the same question (same `id`)
again, saying how much of the answer it `have`s and has `heard`; the computer goes on from there and
never asks its agent twice. It gives up 30 to 40 s after the last word from the computer,
and says why. The app passes on Android's network changes (`network_changed`), and hangs up
a minute after it's out of sight. `link.rs`'s tests break the connection in each way.

Then iroh's endpoint is closed, too (`Dial::rest`): one that's left open tests the network every 20
to 26 s, used or not. Up to 0.42.0 that was 4 to 5 MB an hour each way on a phone in a pocket, all
night. A new one costs 0.2 s when the app is opened again. fscd's has to stay open, so that a phone
can call.

`examples/stress.rs` puts both real ends in a network that's slow, loses packets and is gone for
seconds in the middle of answers, and checks that each answer arrives whole and each question is
asked once. It takes about eight minutes and needs `iroh-relay`; how to run it is at its top.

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

An early question may be half of one, so on the computer the agent doesn't *do* anything for
it until the app says that it `Stands`. Claude thinks and writes at once, but a `PreToolUse`
hook holds every tool until then (`claude.rs`); other agents can't be held, so they hear of
the question only once it stands. It shows in the conversation from then on, and one that's
dropped leaves nothing there. (It does stay in Claude's own session.) If the app never says,
it's dropped after a minute.

## Pause, Stop, and the big button

A phone is used among other people and noises (the user, 2026-12-27). So it listens only
when it's asked to, by itself after an answer only if they chose that, and anything can be held:

- **Tap to talk**, which is **Send** during a question: no need to wait for quiet.
- The switch "Send when I go quiet" (on at first): off, a question goes only by "Send", and
  no early one before that. (If the computer hears it, its sound does leave the phone.) After a minute's silence
  it's paused, not sent. (Android's recognizer gives up after some 10 s; it's started again
  on the same microphone.)
- The switch "Keep listening" (off at first) keeps a conversation going.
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

- From the first written words to the first sound, on a desktop's CPU: Alan (a Piper voice, gone since) 0.5 to 0.7 s,
  Supertonic 0.6 to 1 s. A first sentence must be complete before it's said.
- What the app's processor time goes to (2027-01-01, a release build, compiled as after a night on the
  charger): drawing the bars. At all of the screen's 120 frames a second that took a whole core while it
  listened, thought or answered. Now they're looked at some 30 times a second and drawn only when a block
  goes on or off. In million cycles a second, before and now: listening 651 and 109, thinking 829 and 157,
  an answer coming in 842 and 282. With nothing going on it was and is next to nothing.
- From nothing to its first picture: 0.2 s, from memory 0.1 s. A debug build needs 0.6 to 1.1 s, so
  don't judge the speed by one.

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
- `checkRecognitionSupport` ends a `startListening` that begins at the same time, with error 11, and
  that recognizer then never hears again. The held power button did both at once, and no question
  got through. So it's never asked while the phone hears or is about to, and a listening that fails
  before its first word is begun once more, with a new recognizer and all that was said.
- With a recording, and at times without, the final result is empty: the words came in
  `onPartialResults` and `onSegmentResults`.
- Android wants an assistant to have a `RecognitionService` of its own. Other apps keep
  using the phone's usual one.
- The relays test the computer's address every few minutes. That looks like a connection that
  fails before it says who it is, so those aren't logged.
- Its voices all call themselves the same quality (400), so only ears can choose one.
