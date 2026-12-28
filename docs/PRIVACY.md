# Privacy: the phone app

For Custard Fish on Android. What the computer's side does with your voice, questions and
conversations is in the [README](../README.md#privacy).

**In short:** the app has no account, no ads and no analytics, and its makers get nothing from it. It
talks to one place: your own computer.

## What goes to your computer

- Your questions, written or spoken, and your answers when it asks whether it may do something.
- Your phone's model name and language, so that the computer can list it and answer in your language.
- Your voice, only if you turn on **Let my computer hear me**, or if your phone can't hear your
  language by itself. The computer writes it down and doesn't keep the sound.

It's encrypted from your phone to your computer; nobody between them can read it. There, the
assistant you chose (Claude Code, for example) answers, under its own maker's terms, just as when
you ask at the computer.

## Your microphone

It's on only while the app says **LISTENING**: after you hold the power button, tap **Tap to talk** or
press your headset's button, or after an answer if you turned on **Keep listening**. Android turns the
words into text on the phone itself (its on-device recognizer), and the voices of the phone that the app
offers work on the phone too. No recording is kept.

## Your camera

Only to scan the code that connects your computer, while that page is open. No picture is kept or sent.

## How the two find each other

Phone and computer connect through [iroh](https://www.iroh.computer), whose servers are run by n0, Inc.
unless you name a relay of your own:

- a lookup server, where each of them leaves a random number that stands for it, and which relay it can be
  reached at;
- a relay, for when no direct way can be found. It passes on what it can't read.

Like any server on the internet, they see the addresses that connect to them, when, and how much is sent.

## What's kept on the phone

Your settings, and the keys that connect it to your computer. They're left out of Android's backups.
**Forget it** in the settings cuts the connection, and uninstalling the app deletes everything. On the
computer, **Settings › Phone** removes the phone. The conversation is kept on the computer, not
on the phone.

## Children

The app isn't made for children under 13.

## Questions, and changes

Open an issue at <https://github.com/ManofJELLO/custard-fish/issues> (it's public, so nothing private in
it). Changes to this page show in its history there.

Last changed: 28 December 2026
