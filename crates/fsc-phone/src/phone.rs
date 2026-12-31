//! The phone's end. The app makes one `Phone`, says which computer to call,
//! and hears what happens through its `Listener`.
//!
//! A phone changes network, loses it, and sleeps, and nobody tells the
//! connection. So it's never taken to be there: whatever is asked is checked
//! to have arrived, and when it hasn't, or the answer stops coming, `link`
//! connects anew and asks for the rest.

use anyhow::{Context, Result, bail};
use iroh::endpoint::Connection;
use iroh::{Endpoint, RelayUrl, SecretKey};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::io::BufReader;
use tokio::sync::mpsc;

use crate::code::Code;
use crate::link::{self, Do, Question, What, Wire};
use crate::message::{self, FromComputer, FromPhone, Turn, Voice};

/// Called from one of `Phone`'s own threads.
#[uniffi::export(with_foreign)]
pub trait Listener: Send + Sync {
    fn heard(&self, event: Event);
}

#[derive(Debug, Clone, PartialEq, uniffi::Enum)]
pub enum Event {
    Connecting,
    /// `took_ms`: from beginning to connect until it was ready.
    /// `voices`: the computer's, which it can answer with. `hears`: it can
    /// `hear` for this phone. `run`: another one once its program was
    /// started anew, and then `Turn::key`s mean others than before.
    Connected { computer: String, took_ms: u64, voices: Vec<Voice>, hears: bool, run: u64 },
    /// The connection now goes `directly`, or through a relay.
    Way { directly: bool, round_trip_ms: u64 },
    Text { id: u64, text: String },
    /// More of the answer in the computer's voice: 48 kHz, mono, 16 bits.
    Sound { id: u64, pcm: Vec<u8> },
    /// What was said so far, as the computer heard it.
    Hearing { id: u64, text: String },
    /// They've stopped talking: off with the microphone.
    Quiet { id: u64 },
    /// All they said, empty if that's nothing. `Done` follows.
    Said { id: u64, text: String },
    /// The computer's agent may only go on with `id` if they allow this:
    /// `answer` it. `question`: whether it may, to be shown and said;
    /// `detail`: what it would do, exactly. Not `whole`: too long for a
    /// phone, so it can only be refused here.
    Permission { id: u64, ask: String, question: String, detail: String, whole: bool },
    /// It isn't asked any more.
    PermissionClosed { ask: String },
    /// The conversation as the computer has it now, asked here or there.
    Conversation { turns: Vec<Turn> },
    /// `error`: why there's no (more) answer, as the computer says it.
    /// `lost`: why it couldn't say.
    Done { id: u64, error: Option<String>, lost: Option<Why> },
    /// It isn't connected, and has stopped trying until it's needed; and why.
    Lost { why: Why },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum Why {
    /// No code has been read.
    NotPaired,
    /// The computer is there, and doesn't know this phone (any more).
    Refused,
    /// It's asleep, off, or without a network; or this phone is.
    Unreachable,
}

/// Whether they say the same, however it's written: Android goes back and
/// adds capitals and punctuation.
#[uniffi::export]
pub fn same_words(a: &str, b: &str) -> bool {
    let letters = |s: &str| -> String { s.chars().filter(|c| c.is_alphanumeric()).flat_map(char::to_lowercase).collect() };
    letters(a) == letters(b)
}

/// Whether `text`, read from a picture, is a computer's code.
#[uniffi::export]
pub fn is_code(text: &str) -> bool {
    text.parse::<Code>().is_ok()
}

/// How long to wait for more once a piece of speech has ended, in
/// milliseconds, going by its words. `language`: a tag ("en-US").
#[uniffi::export]
pub fn wait_for_more(text: &str, language: &str) -> u64 {
    use fsc_core::turn_words;
    let language = crate::words::of(language).map_or("", |l| l.code);
    // Android ends "What was the" with a question mark, as a guess: go by the
    // words alone. ("Where are you from?" then waits a little longer.)
    let words = text.trim_end().trim_end_matches(['?', '!', '.', '？', '！', '。']);
    let question = text.trim_end().ends_with('?');
    let count = count(words);
    if turn_words::ending(words, language) == turn_words::Ending::Unfinished {
        // Still thinking.
        3000
    } else if question && count <= 3 {
        // "What was?": hardly all of it.
        1300
    } else if (3..=6).contains(&count) {
        // "What was the cause": perhaps "of World War Two".
        600
    } else {
        // "Yes." or "Stop.", or a whole question.
        250
    }
}

/// Words, or about that where there are no spaces between them.
fn count(text: &str) -> usize {
    let unspaced = text.chars().filter(|c| fsc_core::lang::is_unspaced(*c)).count();
    text.split_whitespace().filter(|w| !w.chars().all(fsc_core::lang::is_unspaced)).count() + unspaced / 2
}

/// `text` is likely all they'll say, so it's worth asking at once. (One or
/// two words are hardly ever all of it, or are answered soon enough.)
#[uniffi::export]
pub fn may_be_all(text: &str, language: &str) -> bool {
    count(text) > 2 && wait_for_more(text, language) <= 600
}

#[derive(uniffi::Object)]
pub struct Phone {
    _runtime: tokio::runtime::Runtime,
    link: mpsc::UnboundedSender<Do>,
    asked: AtomicU64,
    language: Arc<Mutex<String>>,
}

#[uniffi::export]
impl Phone {
    /// `dir`: a folder only this app can read, for its key. `name`: what the
    /// computer is to call this phone.
    #[uniffi::constructor]
    pub fn new(dir: String, name: String, listener: Arc<dyn Listener>) -> Arc<Self> {
        let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().expect("no threads left");
        let (link, todo) = mpsc::unbounded_channel();
        let language = Arc::new(Mutex::new(String::new()));
        let dial = Arc::new(Dial { dir: dir.into(), name, language: language.clone(), endpoint: Default::default(), listener: listener.clone() });
        runtime.spawn(link::run(todo, dial, listener));
        // Numbers from the clock: none comes twice, whatever is forgotten.
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
        Arc::new(Self { _runtime: runtime, link, asked: AtomicU64::new(now.as_millis() as u64), language })
    }

    /// Connect to the computer in this code, or see that it's still there.
    /// `language`: a tag ("en-US"), for its voices, and its agent.
    pub fn connect(&self, code: String, language: String) {
        // (It's told as they connect.)
        let had = std::mem::replace(&mut *self.language.lock().unwrap_or_else(|e| e.into_inner()), language.clone());
        if had != language {
            let _ = self.link.send(Do::Disconnect);
        }
        let _ = self.link.send(Do::Connect(code));
    }

    /// Ask, connected or not: it goes as soon as it can. `Done` always
    /// follows, unless `stop` comes first. Returns the question's number.
    /// `voice`: the computer's to answer with, as `Sound`. When there's none
    /// of that by `Done`, it couldn't. `early`: they may go on talking;
    /// nothing is done for it until `stands`, and nothing kept of it if it's
    /// stopped.
    /// `typed`: they'll read the answer. `unlocked`: the phone is. If not,
    /// the computer changes nothing without a `Permission`. `again`: the
    /// number of the same question, when that was `lost`: the computer may
    /// have it already, and then doesn't do it twice.
    pub fn ask(&self, text: String, voice: Option<String>, early: bool, typed: bool, unlocked: bool, again: Option<u64>) -> u64 {
        let id = again.unwrap_or_else(|| self.number());
        let _ = self.link.send(Do::Ask(Question { id, what: What::Ask { text, voice, early, typed, unlocked } }));
        id
    }

    /// The early question `id` was all of it.
    pub fn stands(&self, id: u64) {
        let _ = self.link.send(Do::Stands(id));
    }

    /// Allow what a `Permission` asks for, this once, or refuse it.
    pub fn answer(&self, ask: String, allow: bool) {
        let _ = self.link.send(Do::Answer { ask, allow });
    }

    /// Have the computer say `text`, to hear what `voice` is like. Goes as
    /// `ask` does.
    pub fn say(&self, text: String, voice: String) -> u64 {
        self.send(What::Say { text, voice })
    }

    /// Have the computer hear what they say, in place of this phone. Its
    /// sound follows (`spoken`), and `Done` comes as for `ask`, with what was
    /// said before it. `language`: a tag ("en-US"). `ends`: going quiet is
    /// the end of it, else only `over` is. `patient`: they may take a while
    /// to begin.
    pub fn hear(&self, language: String, ends: bool, patient: bool) -> u64 {
        self.send(What::Hear { language, ends, patient })
    }

    /// More of what they say to `hear`'s `id`: 16 kHz, mono, 16 bits.
    pub fn spoken(&self, id: u64, pcm: Vec<u8>) {
        let pcm = pcm.as_chunks::<2>().0.iter().map(|b| i16::from_le_bytes(*b) as f32 / 32768.0).collect();
        let _ = self.link.send(Do::Spoken(id, pcm));
    }

    /// That was all they say.
    pub fn over(&self, id: u64) {
        let _ = self.link.send(Do::Over(id));
    }

    pub fn stop(&self) {
        let _ = self.link.send(Do::Stop);
    }

    /// Begin a new conversation, there and here: an empty `Conversation` says
    /// that it has.
    pub fn begin_new(&self) {
        let _ = self.link.send(Do::New(self.number()));
    }

    /// The phone is on another network, or has one again.
    pub fn network_changed(&self) {
        let _ = self.link.send(Do::NetworkChanged);
    }

    pub fn disconnect(&self) {
        let _ = self.link.send(Do::Disconnect);
    }
}

impl Phone {
    fn number(&self) -> u64 {
        self.asked.fetch_add(1, Ordering::Relaxed) + 1
    }

    /// Gives it its number.
    fn send(&self, what: What) -> u64 {
        let id = self.number();
        let _ = self.link.send(Do::Ask(Question { id, what }));
        id
    }
}

/// How `link` gets a connection: over iroh.
struct Dial {
    dir: PathBuf,
    name: String,
    language: Arc<Mutex<String>>,
    /// Kept from one connection to the next, as a new one takes 0.2 s longer,
    /// until `rest`; and the relay it was made for.
    endpoint: Mutex<Option<(Option<RelayUrl>, Endpoint)>>,
    listener: Arc<dyn Listener>,
}

impl Dial {
    /// (Not locked while it's made: that may be given up halfway.)
    async fn endpoint(&self, relay: Option<&RelayUrl>) -> Result<Endpoint> {
        let had = self.endpoint.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if let Some((_, e)) = had.filter(|(r, _)| r.as_ref() == relay) {
            return Ok(e);
        }
        let new = crate::endpoint(relay).secret_key(key(&self.dir)?).bind().await?;
        let old = self.endpoint.lock().unwrap_or_else(|e| e.into_inner()).replace((relay.cloned(), new.clone()));
        if let Some((_, old)) = old {
            tokio::spawn(async move { old.close().await });
        }
        Ok(new)
    }
}

impl link::Dial for Dial {
    async fn dial(&self, code: &str) -> Result<Wire> {
        let began = Instant::now();
        let code: Code = code.parse()?;
        let endpoint = self.endpoint(code.relay.as_ref()).await?;
        let connection = endpoint.connect(code.address(), crate::ALPN).await?;
        let (mut to, from) = connection.open_bi().await?;
        let mut from = BufReader::new(from);
        let language = self.language.lock().unwrap_or_else(|e| e.into_inner()).clone();
        message::write(&mut to, &FromPhone::Hello { secret: Some(code.secret_text()), name: self.name.clone(), language }).await?;
        let (computer, voices, hears, run) = match message::read(&mut from).await? {
            Some(FromComputer::Welcome { name, voices, hears, run }) => (name, voices, hears, run),
            Some(FromComputer::Refused) => return Err(link::Refused.into()),
            _ => bail!("the computer didn't answer"),
        };
        self.listener.heard(Event::Connected { computer, took_ms: began.elapsed().as_millis() as u64, voices, hears, run });
        let way = tokio::spawn(watch_way(connection.clone(), self.listener.clone()));
        Ok(Wire::new(to, from, Closing(connection, way)))
    }

    async fn network_changed(&self) {
        let endpoint = self.endpoint.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if let Some((_, endpoint)) = endpoint {
            endpoint.network_change().await;
        }
    }

    /// An endpoint tests the network every 20 to 26 s, used or not: some 5 MB
    /// an hour each way, and the phone woken for it.
    fn rest(&self) {
        let had = self.endpoint.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some((_, endpoint)) = had {
            tokio::spawn(async move { endpoint.close().await });
        }
    }
}

/// Closes the connection once `link` is done with it.
struct Closing(Connection, tokio::task::JoinHandle<()>);

impl Drop for Closing {
    fn drop(&mut self) {
        self.1.abort();
        self.0.close(0u32.into(), b"bye");
    }
}

/// This phone's own key, which is how the computer knows it again.
fn key(dir: &std::path::Path) -> Result<SecretKey> {
    let file = dir.join("phone.key");
    if let Ok(bytes) = std::fs::read(&file)
        && let Ok(bytes) = <[u8; 32]>::try_from(&bytes[..])
    {
        return Ok(SecretKey::from_bytes(&bytes));
    }
    let key = SecretKey::generate();
    std::fs::write(&file, key.to_bytes()).context("couldn't keep this phone's key")?;
    Ok(key)
}

/// Say which way the connection goes, whenever that changes.
async fn watch_way(connection: Connection, listener: Arc<dyn Listener>) {
    let mut last = None;
    loop {
        let now = connection.paths().iter().find(|p| p.is_selected()).map(|p| (p.is_ip(), p.rtt()));
        if let Some((directly, rtt)) = now
            && last != Some(directly)
        {
            last = Some(directly);
            listener.heard(Event::Way { directly, round_trip_ms: rtt.as_millis() as u64 });
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_sentences_are_told() {
        for more in ["What was the?", "What was the", "Set a timer for", "Remind me to call Ann and.", "What's the weather, um"] {
            assert_eq!(wait_for_more(more, "en-US"), 3000, "{more}");
        }
        for done in ["What was the cause of World War II?", "Yes.", "Stop", ""] {
            assert_eq!(wait_for_more(done, "en-US"), 250, "{done}");
        }
        assert_eq!(wait_for_more("What was?", "en-US"), 1300);
        assert_eq!(wait_for_more("What was the cause?", "en-US"), 600);
        assert_eq!(wait_for_more("Wie ist das Wetter und", "de-DE"), 3000);
    }

    #[test]
    fn languages_without_spaces_have_words_too() {
        assert!(may_be_all("今天的天气怎么样", "zh-CN") && !may_be_all("天气", "zh-CN"));
        assert!(may_be_all("What's the weather like?", "en-US") && !may_be_all("What was the", "en-US") && !may_be_all("Hello there", "en-US"));
        assert_eq!(wait_for_more("Hvad er vejret og", "da-DK"), 3000);
    }

    #[test]
    fn the_same_words_written_differently() {
        assert!(same_words("what's the weather like", "What's the weather, like?"));
        assert!(!same_words("What's the weather", "What's the weather like?"));
        assert!(!same_words("", "Yes."));
    }
}
