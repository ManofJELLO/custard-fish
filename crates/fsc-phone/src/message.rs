//! What the two say to each other: one JSON object a line, both ways, on a
//! single stream that stays open.

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncReadExt, AsyncWrite, AsyncWriteExt};

/// Longer than any line should be: one longer ends the connection, rather
/// than fill the memory.
const MAX_LINE: u64 = 256 * 1024;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "say", rename_all = "snake_case")]
pub enum FromPhone {
    /// Always first. `secret`: the code's, the first time only. `language`:
    /// what its user speaks to it in, a tag ("de-DE"); empty if it doesn't say.
    Hello {
        secret: Option<String>,
        name: String,
        #[serde(default)]
        language: String,
    },
    /// `id`: its own among all this phone ever asked. Asked again after the
    /// connection broke, it goes on where it was: `have` letters (`char`s) of
    /// the answer had come. `voice`: one of the computer's, to say it with;
    /// `heard` packets of that had come. `early`: they may not be done
    /// speaking, so nothing is to come of it but an answer, until `Stands`
    /// says that this was it. If it wasn't, `Stop` follows, or another `Ask`.
    Ask {
        id: u64,
        text: String,
        #[serde(default)]
        have: usize,
        #[serde(default)]
        voice: Option<String>,
        #[serde(default)]
        heard: usize,
        #[serde(default)]
        early: bool,
        /// Not spoken: the answer is read, not heard.
        #[serde(default)]
        typed: bool,
        /// The phone was unlocked, so it's its user who asks. If not (or it
        /// doesn't say), nothing is to be changed without their leave.
        #[serde(default)]
        unlocked: bool,
    },
    /// The early question `id` was all of it.
    Stands { id: u64 },
    /// Only say this, to hear what the voice is like. Answered as `Ask` is.
    Say { id: u64, text: String, voice: String, heard: usize },
    /// Hear what they say, which follows as `Spoken`: answered with `Hearing`,
    /// `Quiet` and `Said`, then `Done`. `language`: a tag ("de-DE"). `ends`:
    /// going quiet is the end of it, else only `Over` is. `patient`: they may
    /// take a while to begin. After the connection broke it's all said again.
    Hear { id: u64, language: String, ends: bool, patient: bool },
    /// More of their voice: Opus packets (`sound`), in base64, of which
    /// `from` came before these.
    Spoken { id: u64, from: usize, packets: Vec<String> },
    /// That was all of it.
    Over { id: u64 },
    /// Stop answering `id`, or hearing it. (The first app didn't say which:
    /// then it's what this connection passes on.)
    Stop {
        #[serde(default)]
        id: Option<u64>,
    },
    /// Begin a new conversation, there and here. `id`: a number as `Ask` has,
    /// by which it's done once, however often it's sent.
    New {
        #[serde(default)]
        id: Option<u64>,
    },
    /// To `Permission`. There's no "always": that's for the computer itself.
    Answer { ask: String, allow: bool },
    /// Answered with `Pong`, to time the way there and back.
    Ping { id: u64 },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "say", rename_all = "snake_case")]
pub enum FromComputer {
    /// The answer to `Hello`: which computer this is, and the voices it can
    /// lend for the phone's language.
    Welcome {
        name: String,
        #[serde(default)]
        voices: Vec<Voice>,
        /// It can `Hear`.
        #[serde(default)]
        hears: bool,
        /// Another one each time fscd is started: `Turn::key` counts from 1
        /// again then.
        #[serde(default)]
        run: u64,
    },
    /// Not a phone it knows.
    Refused,
    /// `Ask` arrived: it's being answered.
    Got { id: u64 },
    /// More of the answer to `id`.
    Text { id: u64, text: String },
    /// More of the answer as sound, if it was asked for with a voice: Opus
    /// packets (`sound`), in base64. None at all if the voice can't be had.
    Sound { id: u64, packets: Vec<String> },
    /// The agent may only go on with `id` if the user allows this. `question`:
    /// whether it may, in the phone's language ("May I run a command?");
    /// `detail`: what it would do, exactly (the command). `whole`: that's all of it; if not, it's too long to be shown
    /// here, and can only be allowed on the computer.
    Permission { id: u64, ask: String, question: String, detail: String, whole: bool },
    /// It isn't asked any more: answered, here or there, or given up on.
    PermissionClosed { ask: String },
    /// What was said so far, as far as it's written.
    Hearing { id: u64, text: String },
    /// They've stopped talking: no more sound is needed.
    Quiet { id: u64 },
    /// All that was said; empty if that's nothing.
    Said { id: u64, text: String },
    /// That was all of it. `error`: why there's no (more) answer.
    Done { id: u64, error: Option<String> },
    /// One question of the conversation, asked here or there, and its answer
    /// once that's complete. Told when it's new or has changed, and once per
    /// connection.
    Turn(Turn),
    /// Those are all there are of it now, in this order.
    Conversation { keys: Vec<u64> },
    Pong { id: u64 },
}

/// Why there's no answer (`Done::error`), where that's ours to say and not an
/// agent's: the app says these in its own language.
pub const STOPPED: &str = "It was stopped on your computer.";
pub const NOT_READY: &str = "Your computer's speech recognition isn't ready yet.";
pub const OTHER_LANGUAGE: &str = "Your computer's speech recognition doesn't know this language.";
pub const UNHEARD: &str = "Your computer couldn't hear you.";
pub const ERRORS: [&str; 4] = [STOPPED, NOT_READY, OTHER_LANGUAGE, UNHEARD];

/// A question and its answer, as the computer shows them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "phone", derive(uniffi::Record))]
pub struct Turn {
    /// The computer's number for it.
    pub key: u64,
    /// The number it was asked with (`Ask::id`), if this phone asked it.
    pub mine: Option<u64>,
    pub question: String,
    /// Empty while it's awaited.
    pub answer: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "phone", derive(uniffi::Record))]
pub struct Voice {
    pub id: String,
    pub name: String,
}

pub async fn write<T: Serialize>(to: &mut (impl AsyncWrite + Unpin), message: &T) -> Result<()> {
    let mut line = serde_json::to_vec(message)?;
    line.push(b'\n');
    to.write_all(&line).await?;
    to.flush().await?;
    Ok(())
}

/// The next message, or `None` at the end. One this version doesn't know is
/// skipped, so that a newer app can say more.
pub async fn read<T: DeserializeOwned>(from: &mut (impl AsyncBufRead + Unpin)) -> Result<Option<T>> {
    loop {
        let mut line = Vec::new();
        if (&mut *from).take(MAX_LINE).read_until(b'\n', &mut line).await? == 0 {
            return Ok(None);
        }
        if line.last() != Some(&b'\n') {
            bail!("a line was cut short, or too long");
        }
        if let Ok(message) = serde_json::from_slice(&line) {
            return Ok(Some(message));
        }
        // Not JSON at all: this isn't our protocol.
        serde_json::from_slice::<serde::de::IgnoredAny>(&line)?;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn messages_read_back() {
        let said = [FromPhone::Hello { secret: None, name: "Pong".into(), language: "de-DE".into() }, FromPhone::Ask { id: 1, text: "two\nlines".into(), have: 0, voice: None, heard: 0, early: true, typed: false, unlocked: true }];
        let mut wire = Vec::new();
        for m in &said {
            write(&mut wire, m).await.unwrap();
        }
        let mut from = &wire[..];
        for m in &said {
            assert_eq!(read::<FromPhone>(&mut from).await.unwrap().as_ref(), Some(m));
        }
        assert_eq!(read::<FromPhone>(&mut from).await.unwrap(), None);
    }

    /// The first app didn't say `early`: what it asks stands. Nor `unlocked`:
    /// it may not have been.
    #[tokio::test]
    async fn an_older_app_is_understood() {
        let mut from = &b"{\"say\":\"ask\",\"id\":3,\"text\":\"hi\"}\n"[..];
        assert!(matches!(read::<FromPhone>(&mut from).await.unwrap(), Some(FromPhone::Ask { id: 3, early: false, unlocked: false, .. })));
    }

    #[tokio::test]
    async fn an_unknown_message_is_skipped() {
        let mut from = &b"{\"say\":\"dance\"}\n{\"say\":\"stop\"}\n"[..];
        assert_eq!(read::<FromPhone>(&mut from).await.unwrap(), Some(FromPhone::Stop { id: None }));
    }

    #[tokio::test]
    async fn what_isnt_ours_ends_it() {
        assert!(read::<FromPhone>(&mut &b"GET / HTTP/1.1\n"[..]).await.is_err());
        assert!(read::<FromPhone>(&mut &b"{\"say\":\"stop\"}"[..]).await.is_err());
        let long = vec![b'a'; MAX_LINE as usize + 10];
        assert!(read::<FromPhone>(&mut &long[..]).await.is_err());
    }
}
