//! The computer's end: which phones it knows, and what goes between them and
//! fscd (`Host`).
//!
//! Nothing listens until a phone is to be paired. A code pairs one phone, and
//! only for a while. From then on the phone is known by its key, which the
//! connection itself proves; any other caller is turned away unheard. What a
//! phone can do is what `Heard` lists, and nothing else.
//!
//! An answer is kept as it comes (`Given`), and each connection passes on
//! what its phone doesn't have yet. So it goes on when a connection breaks,
//! and the phone fetches the rest over the next.

use anyhow::{Context, Result};
use iroh::endpoint::{Connection, Incoming};
use iroh::{EndpointId, RelayUrl, SecretKey};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncBufRead, AsyncWrite, BufReader};
use tokio::sync::{Semaphore, mpsc, watch};
use tokio::time::Instant;

use crate::code::{self, Code};
use crate::message::{self, FromComputer, FromPhone, Turn, Voice};

/// How long a code can be used.
pub const CODE_LASTS: Duration = Duration::from_secs(10 * 60);
/// A caller has this long to say who it is.
const HELLO: Duration = Duration::from_secs(10);
/// So many callers at once may not have said it yet.
const CALLERS: usize = 16;
/// Nobody asks anything longer by voice.
const LONGEST_QUESTION: usize = 20_000;
/// A command longer than this isn't shown on a phone, nor allowed there.
const LONGEST_DETAIL: usize = 8_000;
/// How many finished answers are kept for each phone, should it have missed
/// the end of one.
const KEPT_ANSWERS: usize = 8;
/// Of each phone, the numbers of so many of the last things it had done are
/// kept in the file: sent again after fscd was restarted, they aren't done
/// twice. (Not just the last one's, to compare: a phone's clock can go back.)
const KEPT_NUMBERS: usize = 16;
/// Of the conversation, a phone gets the last so many questions, and no more
/// than this of an answer.
const TURNS: usize = 20;
const LONGEST_ANSWER: usize = 30_000;
/// Of what's said into a phone, so many packets are heard: ten minutes.
const LONGEST_SPOKEN: usize = 30_000;
/// About a second of sound: no line gets too long.
const PACKETS: usize = 50;
/// Nor with so many letters of an answer, if each took 6 bytes. (The phone hangs
/// up at `MAX_LINE`, and would ask for the same again without end.)
const LETTERS: usize = 30_000;

/// How a phone is known: by its public key.
pub type PhoneId = EndpointId;

/// For tests elsewhere: the id of the phone with this secret key.
#[doc(hidden)]
pub fn phone_id(secret: [u8; 32]) -> PhoneId {
    SecretKey::from_bytes(&secret).public()
}

/// A question: whose, and its number among that phone's.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Id {
    pub phone: EndpointId,
    pub number: u64,
}

/// What a phone wants.
#[derive(Debug, Clone, PartialEq)]
pub enum Heard {
    /// This phone has just been paired.
    Paired(Phone),
    /// See `FromPhone::Ask`. Each comes once, however often it's sent.
    /// `language`: the phone's (`FromPhone::Hello`).
    Ask { id: Id, text: String, language: String, voice: Option<String>, early: bool, typed: bool, unlocked: bool },
    Stands(Id),
    Stop(Id),
    /// Only say this, with that voice.
    Say { id: Id, text: String, voice: String },
    Answer { phone: EndpointId, ask: String, allow: bool },
    /// See `FromPhone::Hear`: `Spoken` and `Over` follow, or `Stop`.
    Hear { id: Id, language: String, ends: bool, patient: bool },
    /// Opus packets (`sound::Spoken`), each once and in order.
    Spoken { id: Id, packets: Vec<Vec<u8>> },
    Over(Id),
    /// Begin a new conversation.
    New,
}

/// A question of the conversation (`message::Turn`), whoever asked it.
#[derive(Debug, Clone, PartialEq)]
pub struct Said {
    pub key: u64,
    pub from: Option<Id>,
    pub question: String,
    pub answer: String,
}

/// fscd, to a phone.
pub trait Host: Send + Sync + 'static {
    /// The voices it can lend for this language (a tag; empty: its own), the
    /// one in use first.
    fn voices(&self, language: &str) -> Vec<Voice>;
    fn heard(&self, what: Heard);
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Phone {
    pub id: EndpointId,
    pub name: String,
    /// The day it was paired: "2026-12-27".
    pub added: String,
}

/// What's kept in the file.
#[derive(Serialize, Deserialize)]
struct Kept {
    /// This computer's own key, by which phones find it.
    key: String,
    #[serde(default)]
    phones: Vec<Phone>,
    /// The numbers of what each had done last.
    #[serde(default)]
    did: HashMap<EndpointId, Vec<u64>>,
}

struct Pairing {
    code: Code,
    until: Instant,
}

/// A permission question for the phone.
#[derive(Clone)]
struct Asking {
    ask: String,
    question: String,
    detail: String,
    whole: bool,
}

/// What there is of an answer.
#[derive(Default)]
struct Given {
    text: String,
    /// Opus packets, in base64.
    sound: Vec<String>,
    asks: Vec<Asking>,
    /// Hearing them: how many packets have come, what that says so far,
    /// whether they've stopped talking, and all they said.
    spoken: usize,
    so_far: String,
    quiet: bool,
    said: Option<String>,
    /// `Some(error)` when that was all.
    done: Option<Option<String>>,
}

struct Inner {
    file: PathBuf,
    name: String,
    today: fn() -> String,
    host: Arc<dyn Host>,
    /// In place of iroh's own ones.
    relay: Option<RelayUrl>,
    key: SecretKey,
    phones: Mutex<Vec<Phone>>,
    did: Mutex<HashMap<EndpointId, Vec<u64>>>,
    /// Held while the file is written.
    saving: Mutex<()>,
    /// `Welcome::run`.
    run: u64,
    pairing: Mutex<Option<Pairing>>,
    /// Counts the changes to those two.
    changed: watch::Sender<u64>,
    given: watch::Sender<HashMap<Id, Given>>,
    conversation: watch::Sender<Arc<Vec<Said>>>,
}

/// The phones' way in. Cheap to clone.
#[derive(Clone)]
pub struct Computer(Arc<Inner>);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl Computer {
    /// Inside a tokio runtime. `file` keeps the key and the phones; `name`:
    /// this computer's, as phones show it. `today`: the date. `relay`: the one
    /// to use, if not iroh's.
    pub fn start(file: PathBuf, name: String, today: fn() -> String, relay: Option<RelayUrl>, host: Arc<dyn Host>) -> Result<Self> {
        let computer = Self::new(file, name, today, relay, host)?;
        tokio::spawn(listen(computer.0.clone()));
        Ok(computer)
    }

    fn new(file: PathBuf, name: String, today: fn() -> String, relay: Option<RelayUrl>, host: Arc<dyn Host>) -> Result<Self> {
        let Known { key, phones, did } = load(&file)?;
        let run = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_millis() as u64;
        Ok(Self(Arc::new(Inner {
            file,
            name,
            today,
            host,
            relay,
            key,
            phones: Mutex::new(phones),
            did: Mutex::new(did),
            saving: Mutex::new(()),
            run,
            pairing: Mutex::new(None),
            changed: watch::Sender::new(0),
            given: watch::Sender::new(HashMap::new()),
            conversation: watch::Sender::default(),
        })))
    }

    pub fn phones(&self) -> Vec<Phone> {
        lock(&self.0.phones).clone()
    }

    /// A new code, good for one phone and `CODE_LASTS`. Any before it isn't
    /// good any more.
    pub fn pair(&self) -> Result<Code> {
        // The key has to last as long as the pairing.
        self.0.save()?;
        let code = Code::new(self.0.key.public(), self.0.relay.clone())?;
        *lock(&self.0.pairing) = Some(Pairing { code: code.clone(), until: Instant::now() + CODE_LASTS });
        self.0.changed();
        Ok(code)
    }

    pub fn stop_pairing(&self) {
        *lock(&self.0.pairing) = None;
        self.0.changed();
    }

    /// Forget a phone. It's cut off at once.
    pub fn remove(&self, phone: EndpointId) -> Result<()> {
        lock(&self.0.phones).retain(|p| p.id != phone);
        lock(&self.0.did).remove(&phone);
        self.0.changed();
        self.0.given.send_modify(|g| g.retain(|id, _| id.phone != phone));
        self.0.save()
    }

    /// The conversation as it is now, for every phone to show.
    pub fn conversation(&self, mut said: Vec<Said>) {
        said.drain(..said.len().saturating_sub(TURNS));
        self.0.conversation.send_if_modified(|had| {
            let new = **had != said;
            if new {
                *had = Arc::new(said);
            }
            new
        });
    }

    /// Whether there's still an answer to `id` to give.
    pub fn wants(&self, id: Id) -> bool {
        self.0.given.borrow().get(&id).is_some_and(|g| g.done.is_none())
    }

    /// More of the answer to `id`.
    pub fn text(&self, id: Id, more: &str) {
        self.0.give(id, |g| g.text.push_str(more));
    }

    /// More of it as sound: Opus packets (`sound::Packer`).
    pub fn sound(&self, id: Id, packets: &[Vec<u8>]) {
        use base64::Engine;
        let packets = packets.iter().map(|p| base64::engine::general_purpose::STANDARD.encode(p));
        self.0.give(id, |g| g.sound.extend(packets));
    }

    /// What a phone's user said so far.
    pub fn hearing(&self, id: Id, so_far: String) {
        self.0.give(id, |g| g.so_far = so_far);
    }

    /// They've stopped talking.
    pub fn quiet(&self, id: Id) {
        self.0.give(id, |g| g.quiet = true);
    }

    /// All they said. `done` follows.
    pub fn said(&self, id: Id, text: String) {
        self.0.give(id, |g| g.said = Some(text));
    }

    /// Have the user allow something, or not: `Heard::Answer` says which.
    /// `ask` names it.
    pub fn permission(&self, id: Id, ask: &str, question: &str, detail: &str) {
        let shown: String = detail.chars().take(LONGEST_DETAIL).collect();
        let whole = shown.len() == detail.len();
        self.0.give(id, |g| g.asks.push(Asking { ask: ask.into(), question: question.into(), detail: shown, whole }));
    }

    pub fn permission_closed(&self, id: Id, ask: &str) {
        self.0.give(id, |g| g.asks.retain(|a| a.ask != ask));
    }

    /// That was all of the answer. `error`: why there's no (more) of it.
    pub fn done(&self, id: Id, error: Option<String>) {
        self.0.give(id, |g| {
            g.asks.clear();
            g.done = Some(error);
        });
    }
}

impl Inner {
    fn changed(&self) {
        self.changed.send_modify(|n| *n += 1);
    }

    /// To an answer still wanted, and not over.
    fn give(&self, id: Id, f: impl FnOnce(&mut Given)) {
        self.given.send_if_modified(|g| g.get_mut(&id).filter(|g| g.done.is_none()).map(f).is_some());
    }

    /// Whether `id` wasn't asked before.
    fn is_new(&self, id: Id) -> bool {
        self.given.send_if_modified(|g| {
            if g.contains_key(&id) {
                return false;
            }
            let mut over: Vec<u64> = g.iter().filter(|(i, g)| i.phone == id.phone && g.done.is_some()).map(|(i, _)| i.number).collect();
            over.sort_unstable();
            for number in over.iter().rev().skip(KEPT_ANSWERS - 1) {
                g.remove(&Id { phone: id.phone, number: *number });
            }
            g.insert(id, Given::default());
            true
        })
    }

    /// This is done now. Whether it was before, perhaps by the fscd that ran
    /// before this one.
    fn does(self: &Arc<Self>, id: Id) -> bool {
        {
            let mut did = lock(&self.did);
            let did = did.entry(id.phone).or_default();
            if did.contains(&id.number) {
                return true;
            }
            did.push(id.number);
            did.drain(..did.len().saturating_sub(KEPT_NUMBERS));
        }
        // (Not waited for: a disk can be slow.)
        let inner = self.clone();
        tokio::task::spawn_blocking(move || {
            if let Err(e) = inner.save() {
                eprintln!("fsc: {e:#}");
            }
        });
        false
    }

    /// Of these packets, `from` of which came before them, the ones that are
    /// new. None if some are missing in between, or nobody hears them.
    fn new_packets(&self, id: Id, from: usize, packets: &[String]) -> Vec<Vec<u8>> {
        use base64::Engine;
        let mut new = Vec::new();
        // (Nothing in it for the phone.)
        self.given.send_if_modified(|g| {
            if let Some(g) = g.get_mut(&id).filter(|g| g.done.is_none() && from <= g.spoken) {
                let room = LONGEST_SPOKEN.saturating_sub(g.spoken);
                let unpacked = packets.iter().skip(g.spoken - from).take(room).map_while(|p| base64::engine::general_purpose::STANDARD.decode(p).ok());
                new = unpacked.collect();
                g.spoken += new.len();
            }
            false
        });
        new
    }

    fn knows(&self, phone: EndpointId) -> bool {
        lock(&self.phones).iter().any(|p| p.id == phone)
    }

    /// Until when the code that's out can be used.
    fn pairing_until(&self) -> Option<Instant> {
        lock(&self.pairing).as_ref().map(|p| p.until).filter(|&u| u > Instant::now())
    }

    fn save(&self) -> Result<()> {
        let _one = lock(&self.saving);
        let kept = Kept { key: hex(&self.key.to_bytes()), phones: lock(&self.phones).clone(), did: lock(&self.did).clone() };
        write_private(&self.file, &serde_json::to_vec_pretty(&kept)?).with_context(|| format!("couldn't write {}", self.file.display()))
    }

    /// Whether to talk to this caller. A code that's right is used up.
    fn admit(&self, phone: EndpointId, name: &str, secret: Option<&str>) -> bool {
        let paired = {
            let mut pairing = lock(&self.pairing);
            let right = pairing
                .as_ref()
                .is_some_and(|p| p.until > Instant::now() && secret.is_some_and(|s| code::same(s, &p.code.secret_text())));
            if right {
                *pairing = None;
            }
            right
        };
        if !paired {
            return self.knows(phone);
        }
        let phone = Phone { id: phone, name: tidy(name), added: (self.today)() };
        {
            let mut phones = lock(&self.phones);
            phones.retain(|p| p.id != phone.id);
            phones.push(phone.clone());
        }
        if let Err(e) = self.save() {
            eprintln!("fsc: {e:#}: {} has to be paired again next time", phone.name);
        }
        self.changed();
        self.host.heard(Heard::Paired(phone));
        true
    }
}

/// What a phone calls itself, fit to be shown.
fn tidy(name: &str) -> String {
    let name: String = name.chars().filter(|c| !c.is_control()).take(40).collect();
    let name = name.trim();
    if name.is_empty() { "Phone".into() } else { name.into() }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn unhex(text: &str) -> Option<[u8; 32]> {
    let mut bytes = [0; 32];
    if text.len() != 64 || !text.is_ascii() {
        return None;
    }
    for (i, b) in bytes.iter_mut().enumerate() {
        *b = u8::from_str_radix(&text[2 * i..2 * i + 2], 16).ok()?;
    }
    Some(bytes)
}

struct Known {
    key: SecretKey,
    phones: Vec<Phone>,
    did: HashMap<EndpointId, Vec<u64>>,
}

/// What's in `file`, or a new key if there's none.
fn load(file: &Path) -> Result<Known> {
    let new = || Known { key: SecretKey::generate(), phones: Vec::new(), did: HashMap::new() };
    let text = match std::fs::read(file) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(new()),
        // It may be there and fine: don't write over it.
        Err(e) => return Err(e).with_context(|| format!("couldn't read {}", file.display())),
    };
    let kept = serde_json::from_slice::<Kept>(&text).ok().and_then(|k| Some(Known { key: SecretKey::from_bytes(&unhex(&k.key)?), phones: k.phones, did: k.did }));
    Ok(kept.unwrap_or_else(|| {
        let bad = file.with_extension("bad");
        eprintln!("fsc: {} is damaged (kept as {}): phones have to be paired again", file.display(), bad.display());
        let _ = std::fs::rename(file, &bad);
        new()
    }))
}

/// Written aside and moved into place, and only for the user to read.
fn write_private(file: &Path, what: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    if let Some(dir) = file.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let new = file.with_extension("new");
    // One left by a crash may be readable by others.
    let _ = std::fs::remove_file(&new);
    let mut open = std::fs::OpenOptions::new();
    open.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut open, 0o600);
    let mut to = open.open(&new)?;
    to.write_all(what)?;
    to.sync_all()?;
    drop(to);
    std::fs::rename(&new, file)
}

/// Take calls for as long as there's anyone to call.
async fn listen(inner: Arc<Inner>) {
    let mut changed = inner.changed.subscribe();
    let callers = Arc::new(Semaphore::new(CALLERS));
    loop {
        changed.borrow_and_update();
        let wanted = |inner: &Inner| !lock(&inner.phones).is_empty() || inner.pairing_until().is_some();
        if !wanted(&inner) {
            if changed.changed().await.is_err() {
                return;
            }
            continue;
        }
        let bound = crate::endpoint(inner.relay.as_ref()).secret_key(inner.key.clone()).alpns(vec![crate::ALPN.to_vec()]).bind().await;
        let endpoint = match bound {
            Ok(e) => e,
            Err(e) => {
                eprintln!("fsc: phones can't reach this computer for now: {e:#}");
                tokio::time::sleep(Duration::from_secs(30)).await;
                continue;
            }
        };
        let by = inner.relay.as_ref().map(|r| format!(" (relay: {r})")).unwrap_or_default();
        eprintln!("fsc: phones can connect{by}");
        while wanted(&inner) {
            let until = inner.pairing_until();
            tokio::select! {
                incoming = endpoint.accept() => {
                    let Some(incoming) = incoming else { break };
                    // Too many who don't say who they are: this one can try again.
                    let Ok(waiting) = callers.clone().try_acquire_owned() else {
                        incoming.refuse();
                        continue;
                    };
                    let inner = inner.clone();
                    tokio::spawn(async move {
                        if let Err(e) = take(incoming, &inner, waiting).await {
                            eprintln!("fsc: a phone's call failed: {e:#}");
                        }
                    });
                }
                _ = changed.changed() => { changed.borrow_and_update(); }
                // The code has run out: perhaps nobody can call any more.
                () = tokio::time::sleep_until(until.unwrap_or_else(Instant::now)), if until.is_some() => {}
            }
        }
        endpoint.close().await;
        eprintln!("fsc: no phones to wait for");
    }
}

async fn take(incoming: Incoming, inner: &Arc<Inner>, waiting: tokio::sync::OwnedSemaphorePermit) -> Result<()> {
    let greeted = async {
        // No phone gets this far and fails: it's one of the relays, which try
        // this computer's address every few minutes, or a stranger.
        let Ok(connection) = incoming.await else { return Ok(None) };
        let (to, from) = connection.accept_bi().await?;
        anyhow::Ok(Some((connection, to, from)))
    };
    let Some((connection, mut to, from)) = tokio::time::timeout(HELLO, greeted).await.context("it said nothing")?? else { return Ok(()) };
    let phone = connection.remote_id();
    let known = serve(inner, phone, BufReader::new(from), &mut to, waiting).await;
    match known {
        Ok(true) => connection.close(0u32.into(), b"bye"),
        // Not before it has heard why.
        Ok(false) => {
            let _ = to.finish();
            let _ = tokio::time::timeout(HELLO, connection.closed()).await;
            eprintln!("fsc: turned away {}, which isn't paired", phone.fmt_short());
        }
        Err(e) if gone(&connection) => eprintln!("fsc: lost a phone: {e:#}"),
        Err(e) => return Err(e),
    }
    Ok(())
}

fn gone(connection: &Connection) -> bool {
    connection.close_reason().is_some()
}

struct Abort(tokio::task::JoinHandle<()>);

impl Drop for Abort {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// The question a connection passes the answer on for, and what the phone
/// has of that.
struct Telling {
    id: Id,
    have: usize,
    heard: usize,
    asks: Vec<String>,
    so_far: String,
    quiet: bool,
}

/// Talk to `phone` until it goes. `false`: it isn't one of ours.
async fn serve<T>(
    inner: &Arc<Inner>,
    phone: EndpointId,
    mut from: impl AsyncBufRead + Send + Unpin + 'static,
    to: &mut (impl AsyncWrite + Unpin),
    waiting: T,
) -> Result<bool> {
    // A stranger, and no code is out: whatever it says, it isn't read.
    let hello = if inner.knows(phone) || inner.pairing_until().is_some() {
        tokio::time::timeout(HELLO, message::read(&mut from)).await.context("it said nothing")??
    } else {
        None
    };
    let admitted = match hello {
        Some(FromPhone::Hello { secret, name, language }) if inner.admit(phone, &name, secret.as_deref()) => Some(language),
        _ => None,
    };
    let Some(language) = admitted.map(|l| l.chars().take(20).collect::<String>()) else {
        // (Still one of the `CALLERS`: it may not take this, either.)
        tokio::time::timeout(HELLO, message::write(to, &FromComputer::Refused)).await.context("it wouldn't hear that it isn't known")??;
        return Ok(false);
    };
    drop(waiting);
    let mut changed = inner.changed.subscribe();
    let mut given = inner.given.subscribe();
    message::write(to, &FromComputer::Welcome { name: inner.name.clone(), voices: inner.host.voices(&language), hears: true, run: inner.run }).await?;
    // Read apart: a read given up halfway would lose half a line.
    let (heard, mut hearing) = mpsc::channel(16);
    let _reading = Abort(tokio::spawn(async move {
        while let Ok(Some(m)) = message::read::<FromPhone>(&mut from).await {
            if heard.send(m).await.is_err() {
                break;
            }
        }
    }));
    let mut telling: Option<Telling> = None;
    let mut conversation = inner.conversation.subscribe();
    let mut told: Arc<Vec<Said>> = Arc::default();
    let mut tell = true;
    loop {
        if std::mem::take(&mut tell) {
            let now = conversation.borrow_and_update().clone();
            for m in turns(phone, &told, &now) {
                message::write(to, &m).await?;
            }
            told = now;
        }
        tokio::select! {
            _ = conversation.changed() => tell = true,
            m = hearing.recv() => {
                let Some(m) = m else { return Ok(true) };
                // (Removed meanwhile: not one word more.)
                if !inner.knows(phone) {
                    message::write(to, &FromComputer::Refused).await?;
                    return Ok(false);
                }
                if let Some(reply) = hear(inner, phone, &language, m, &mut telling) {
                    message::write(to, &reply).await?;
                }
            }
            _ = given.changed() => {}
            _ = changed.changed() => {
                if !inner.knows(phone) {
                    message::write(to, &FromComputer::Refused).await?;
                    return Ok(false);
                }
            }
        }
        let Some(t) = &mut telling else { continue };
        // (Not held while writing.)
        let (news, over) = match given.borrow_and_update().get(&t.id) {
            Some(g) => t.news(g),
            None => (Vec::new(), false),
        };
        for m in news {
            message::write(to, &m).await?;
        }
        if over {
            telling = None;
        }
    }
}

/// What to tell `phone`, which knows of `told`, of the conversation.
fn turns(phone: EndpointId, told: &[Said], now: &[Said]) -> Vec<FromComputer> {
    let short = |s: &str, most: usize| s.char_indices().nth(most).map_or_else(|| s.into(), |(end, _)| format!("{}…", &s[..end]));
    let new = now.iter().filter(|s| !told.contains(s)).map(|s| {
        FromComputer::Turn(Turn {
            key: s.key,
            mine: s.from.filter(|id| id.phone == phone).map(|id| id.number),
            question: short(&s.question, LONGEST_QUESTION),
            answer: short(&s.answer, LONGEST_ANSWER),
        })
    });
    new.chain([FromComputer::Conversation { keys: now.iter().map(|s| s.key).collect() }]).collect()
}

impl Telling {
    fn new(id: Id, have: usize, heard: usize) -> Self {
        Self { id, have, heard, asks: Vec::new(), so_far: String::new(), quiet: false }
    }

    /// What the phone doesn't have yet, and whether that's the end.
    fn news(&mut self, g: &Given) -> (Vec<FromComputer>, bool) {
        let number = self.id.number;
        let mut news = Vec::new();
        let mut rest = g.text.chars().skip(self.have);
        loop {
            let text: String = rest.by_ref().take(LETTERS).collect();
            if text.is_empty() {
                break;
            }
            self.have += text.chars().count();
            news.push(FromComputer::Text { id: number, text });
        }
        let sound = &g.sound[self.heard.min(g.sound.len())..];
        self.heard += sound.len();
        news.extend(sound.chunks(PACKETS).map(|p| FromComputer::Sound { id: number, packets: p.to_vec() }));
        self.asks.retain(|ask| {
            let open = g.asks.iter().any(|a| a.ask == *ask);
            if !open {
                news.push(FromComputer::PermissionClosed { ask: ask.clone() });
            }
            open
        });
        for a in &g.asks {
            if !self.asks.contains(&a.ask) {
                self.asks.push(a.ask.clone());
                let Asking { ask, question, detail, whole } = a.clone();
                news.push(FromComputer::Permission { id: number, ask, question, detail, whole });
            }
        }
        if g.said.is_none() && g.so_far != self.so_far {
            self.so_far.clone_from(&g.so_far);
            news.push(FromComputer::Hearing { id: number, text: g.so_far.clone() });
        }
        if g.quiet && !std::mem::replace(&mut self.quiet, true) {
            news.push(FromComputer::Quiet { id: number });
        }
        if let Some(error) = &g.done {
            news.extend(g.said.clone().map(|text| FromComputer::Said { id: number, text }));
            news.push(FromComputer::Done { id: number, error: error.clone() });
        }
        (news, g.done.is_some())
    }
}

/// Do what the phone says. What to say to that at once.
fn hear(inner: &Arc<Inner>, phone: EndpointId, language: &str, m: FromPhone, telling: &mut Option<Telling>) -> Option<FromComputer> {
    let host = &inner.host;
    match m {
        FromPhone::Ask { id: number, text, have, voice, heard, early, typed, unlocked } => {
            let id = Id { phone, number };
            *telling = Some(Telling::new(id, have, heard));
            if inner.is_new(id) {
                // (Early, nothing is done for it yet.)
                if !early && inner.does(id) {
                    inner.give(id, |g| g.done = Some(Some(message::STOPPED.into())));
                    return Some(FromComputer::Got { id: number });
                }
                let text = text.chars().take(LONGEST_QUESTION).collect();
                host.heard(Heard::Ask { id, text, language: language.into(), voice, early, typed, unlocked });
            } else if !early {
                // It may have been when it was first asked.
                inner.does(id);
                host.heard(Heard::Stands(id));
            }
            Some(FromComputer::Got { id: number })
        }
        FromPhone::Stands { id: number } => {
            let id = Id { phone, number };
            // (Else it's still to be asked.)
            if inner.given.borrow().contains_key(&id) {
                inner.does(id);
                host.heard(Heard::Stands(id));
            }
            None
        }
        FromPhone::Say { id: number, text, voice, heard } => {
            let id = Id { phone, number };
            *telling = Some(Telling::new(id, 0, heard));
            if inner.is_new(id) {
                let text = text.chars().take(LONGEST_QUESTION).collect();
                host.heard(Heard::Say { id, text, voice });
            }
            Some(FromComputer::Got { id: number })
        }
        FromPhone::Hear { id: number, language, ends, patient } => {
            let id = Id { phone, number };
            *telling = Some(Telling::new(id, 0, 0));
            if inner.is_new(id) {
                host.heard(Heard::Hear { id, language: language.chars().take(20).collect(), ends, patient });
            }
            Some(FromComputer::Got { id: number })
        }
        FromPhone::Spoken { id: number, from, packets } => {
            let id = Id { phone, number };
            let packets = inner.new_packets(id, from, &packets);
            if !packets.is_empty() {
                host.heard(Heard::Spoken { id, packets });
            }
            None
        }
        FromPhone::Over { id: number } => {
            host.heard(Heard::Over(Id { phone, number }));
            None
        }
        FromPhone::Stop { id: number } => {
            let told = telling.as_ref().map(|t| t.id);
            let id = number.map(|number| Id { phone, number }).or(told);
            if id == told {
                *telling = None;
            }
            if let Some(id) = id {
                host.heard(Heard::Stop(id));
            }
            None
        }
        FromPhone::Answer { ask, allow } => {
            // Whether it could be read there is known here: an app that
            // doesn't look can't allow what its user hasn't seen.
            let seen = inner.given.borrow().iter().any(|(id, g)| id.phone == phone && g.asks.iter().any(|a| a.ask == ask && a.whole));
            if seen || !allow {
                host.heard(Heard::Answer { phone, ask, allow });
            }
            None
        }
        FromPhone::New { id: number } => {
            if !number.is_some_and(|number| inner.does(Id { phone, number })) {
                host.heard(Heard::New);
            }
            None
        }
        FromPhone::Ping { id } => Some(FromComputer::Pong { id }),
        FromPhone::Hello { .. } => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{DuplexStream, ReadHalf, WriteHalf};

    #[derive(Default)]
    struct Fscd(Mutex<Vec<Heard>>);

    impl Host for Fscd {
        fn voices(&self, language: &str) -> Vec<Voice> {
            assert_eq!(language, "en-GB");
            vec![Voice { id: "en-M5-supertonic".into(), name: "Supertonic M5".into() }]
        }

        fn heard(&self, what: Heard) {
            lock(&self.0).push(what);
        }
    }

    impl Fscd {
        fn took(&self) -> Vec<Heard> {
            std::mem::take(&mut lock(&self.0))
        }
    }

    struct Rig {
        computer: Computer,
        fscd: Arc<Fscd>,
        file: PathBuf,
    }

    impl Drop for Rig {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(self.file.parent().unwrap());
        }
    }

    impl Rig {
        fn new(name: &str) -> Self {
            let file = std::env::temp_dir().join(format!("fsc-phones-{name}-{}", std::process::id())).join("phones.json");
            let _ = std::fs::remove_dir_all(file.parent().unwrap());
            let fscd = Arc::new(Fscd::default());
            Self { computer: again(&file, &fscd), fscd, file }
        }

        /// A phone calls, and says hello with this code.
        async fn call(&self, phone: EndpointId, secret: Option<String>) -> (Line, FromComputer) {
            let (ours, theirs) = tokio::io::duplex(1 << 20);
            let inner = self.computer.0.clone();
            tokio::spawn(async move {
                let (from, mut to) = tokio::io::split(theirs);
                let _ = serve(&inner, phone, BufReader::new(from), &mut to, ()).await;
            });
            let (from, to) = tokio::io::split(ours);
            let mut line = Line { from: BufReader::new(from), to };
            line.say(FromPhone::Hello { secret, name: "Nothing\n Phone".into(), language: "en-GB".into() }).await;
            let hello = line.hears().await;
            if matches!(hello, FromComputer::Welcome { .. }) {
                line.hears_conversation().await;
            }
            (line, hello)
        }

        /// A paired phone, connected.
        async fn paired(&self) -> (EndpointId, Line) {
            let phone = SecretKey::generate().public();
            let code = self.computer.pair().unwrap();
            let (line, hello) = self.call(phone, Some(code.secret_text())).await;
            assert!(matches!(hello, FromComputer::Welcome { .. }));
            assert!(matches!(&self.fscd.took()[..], [Heard::Paired(p)] if p.id == phone));
            (phone, line)
        }
    }

    fn again(file: &Path, fscd: &Arc<Fscd>) -> Computer {
        Computer::new(file.into(), "desk".into(), || "2026-12-27".into(), None, fscd.clone()).unwrap()
    }

    struct Line {
        from: BufReader<ReadHalf<DuplexStream>>,
        to: WriteHalf<DuplexStream>,
    }

    impl Line {
        async fn say(&mut self, m: FromPhone) {
            message::write(&mut self.to, &m).await.unwrap();
        }

        async fn hears(&mut self) -> FromComputer {
            let m = message::read(&mut self.from);
            tokio::time::timeout(Duration::from_secs(5), m).await.expect("it said nothing").unwrap().expect("it hung up")
        }

        /// The questions told of, and the keys of all there are.
        async fn hears_conversation(&mut self) -> (Vec<Turn>, Vec<u64>) {
            let mut turns = Vec::new();
            loop {
                match self.hears().await {
                    FromComputer::Turn(t) => turns.push(t),
                    FromComputer::Conversation { keys } => return (turns, keys),
                    m => panic!("{m:?}"),
                }
            }
        }

        /// Everything it says by the time this ping is answered.
        async fn all(&mut self) -> Vec<FromComputer> {
            self.say(FromPhone::Ping { id: 99 }).await;
            let mut all = Vec::new();
            loop {
                match self.hears().await {
                    FromComputer::Pong { id: 99 } => return all,
                    m => all.push(m),
                }
            }
        }
    }

    fn ask(id: u64, early: bool) -> FromPhone {
        FromPhone::Ask { id, text: "What time is it?".into(), have: 0, voice: None, heard: 0, early, typed: false, unlocked: true }
    }

    #[tokio::test]
    async fn a_code_works_once() {
        let r = Rig::new("once");
        let (phone, _line) = r.paired().await;
        let phones = r.computer.phones();
        assert_eq!((phones.len(), phones[0].name.as_str()), (1, "Nothing Phone"));
        // Known from now on, whatever code it sends.
        assert!(matches!(r.call(phone, None).await.1, FromComputer::Welcome { name, voices, .. } if name == "desk" && voices.len() == 1));
        let code = r.computer.pair().unwrap();
        assert!(matches!(r.call(phone, Some(code.secret_text())).await.1, FromComputer::Welcome { .. }));
        // Which used that one up.
        let other = SecretKey::generate().public();
        assert_eq!(r.call(other, Some(code.secret_text())).await.1, FromComputer::Refused);
        assert_eq!(r.computer.phones().len(), 1);
    }

    #[tokio::test]
    async fn a_phone_shows_the_conversation() {
        let r = Rig::new("shown");
        let (phone, mut line) = r.paired().await;
        let said = |key, from, answer: &str| Said { key, from, question: format!("q{key}"), answer: answer.into() };
        let mine = Some(Id { phone, number: 70 });
        let theirs = Some(Id { phone: SecretKey::generate().public(), number: 70 });
        r.computer.conversation(vec![said(1, None, "a1"), said(2, mine, ""), said(3, theirs, "")]);
        let (turns, keys) = line.hears_conversation().await;
        assert_eq!(keys, [1, 2, 3]);
        assert_eq!(turns.iter().map(|t| t.mine).collect::<Vec<_>>(), [None, Some(70), None]);
        // Then only what's new, and nothing if there isn't anything.
        let now = vec![said(2, mine, "a2"), said(3, theirs, "")];
        r.computer.conversation(now.clone());
        let (turns, keys) = line.hears_conversation().await;
        assert_eq!((turns.len(), turns[0].answer.as_str(), keys), (1, "a2", vec![2, 3]));
        r.computer.conversation(now);
        assert_eq!(line.all().await, []);
        // All of it over the next connection; the last ones of a long one.
        r.computer.conversation((1..=50).map(|k| said(k, None, &"ä".repeat(LONGEST_ANSWER + 1))).collect());
        drop(line);
        let code = r.computer.pair().unwrap();
        let (mut line, _) = r.call(phone, Some(code.secret_text())).await;
        r.computer.conversation(Vec::new());
        assert_eq!(line.hears_conversation().await, (vec![], vec![]));
        r.fscd.took();
        line.say(FromPhone::New { id: Some(80) }).await;
        line.say(FromPhone::New { id: Some(80) }).await;
        line.say(FromPhone::New { id: None }).await;
        line.all().await;
        assert_eq!(r.fscd.took(), [Heard::New, Heard::New], "each once, however often it's sent");
    }

    #[tokio::test(start_paused = true)]
    async fn a_code_runs_out() {
        let r = Rig::new("late");
        let other = SecretKey::generate().public();
        let code = r.computer.pair().unwrap();
        for secret in [None, Some("0".repeat(32)), Some(String::new())] {
            assert_eq!(r.call(other, secret).await.1, FromComputer::Refused);
        }
        let old = r.computer.pair().unwrap();
        assert_eq!(r.call(other, Some(code.secret_text())).await.1, FromComputer::Refused, "there's a newer one");
        tokio::time::advance(CODE_LASTS + Duration::from_secs(1)).await;
        assert_eq!(r.call(other, Some(old.secret_text())).await.1, FromComputer::Refused);
        let closed = r.computer.pair().unwrap();
        r.computer.stop_pairing();
        assert_eq!(r.call(other, Some(closed.secret_text())).await.1, FromComputer::Refused);
        assert!(r.fscd.took().is_empty() && r.computer.phones().is_empty());
    }

    /// With no code out, one that isn't known is turned away at once: what it
    /// says isn't waited for, let alone read.
    #[tokio::test(start_paused = true)]
    async fn a_stranger_isnt_heard() {
        let r = Rig::new("stranger");
        let (_theirs, mine) = tokio::io::duplex(1000);
        let (from, mut to) = tokio::io::split(mine);
        let began = Instant::now();
        assert!(!serve(&r.computer.0, SecretKey::generate().public(), BufReader::new(from), &mut to, ()).await.unwrap());
        assert_eq!(began.elapsed(), Duration::ZERO);
        // Nor does one that won't take the answer keep its place.
        let (_theirs, mine) = tokio::io::duplex(1);
        let (from, mut to) = tokio::io::split(mine);
        assert!(serve(&r.computer.0, SecretKey::generate().public(), BufReader::new(from), &mut to, ()).await.is_err());
    }

    #[tokio::test]
    async fn nobody_speaks_for_good() {
        let r = Rig::new("long");
        let id = Id { phone: r.paired().await.0, number: 1 };
        assert!(r.computer.0.is_new(id));
        let some = vec!["AA==".to_string(); LONGEST_SPOKEN - 10];
        assert_eq!(r.computer.0.new_packets(id, 0, &some).len(), some.len());
        assert_eq!(r.computer.0.new_packets(id, some.len(), &some).len(), 10);
        assert!(r.computer.0.new_packets(id, LONGEST_SPOKEN, &some).is_empty());
    }

    #[tokio::test]
    async fn phones_are_remembered() {
        let r = Rig::new("kept");
        let (phone, _line) = r.paired().await;
        let later = again(&r.file, &r.fscd);
        assert_eq!(later.phones(), r.computer.phones());
        assert_eq!(later.0.key.public(), r.computer.0.key.public());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(&r.file).unwrap().permissions().mode() & 0o777, 0o600);
        }
        later.remove(phone).unwrap();
        assert!(again(&r.file, &r.fscd).phones().is_empty());
        // Damaged: a new key, and what was there is kept.
        std::fs::write(&r.file, "{").unwrap();
        assert_ne!(again(&r.file, &r.fscd).0.key.public(), r.computer.0.key.public());
        assert!(r.file.with_extension("bad").exists());
    }

    #[tokio::test]
    async fn a_removed_phone_is_cut_off() {
        let r = Rig::new("removed");
        let (phone, mut line) = r.paired().await;
        r.computer.remove(phone).unwrap();
        assert_eq!(line.hears().await, FromComputer::Refused);
        assert!(message::read::<FromComputer>(&mut line.from).await.unwrap().is_none());
        assert_eq!(r.call(phone, None).await.1, FromComputer::Refused);
        assert!(r.fscd.took().is_empty());
    }

    #[tokio::test]
    async fn an_answer_goes_on_over_the_next_connection() {
        let r = Rig::new("goes-on");
        let (phone, mut line) = r.paired().await;
        let id = Id { phone, number: 7 };
        line.say(ask(7, false)).await;
        assert_eq!(line.all().await, [FromComputer::Got { id: 7 }]);
        assert_eq!(r.fscd.took(), [Heard::Ask { id, text: "What time is it?".into(), language: "en-GB".into(), voice: None, early: false, typed: false, unlocked: true }]);
        r.computer.text(id, "Half past é");
        r.computer.sound(id, &vec![vec![1, 2]; PACKETS + 1]);
        let all = line.all().await;
        assert_eq!(all[0], FromComputer::Text { id: 7, text: "Half past é".into() });
        assert_eq!(all.len(), 3, "the sound in two goes");
        drop(line);
        r.computer.text(id, "ight.");
        r.computer.done(id, None);
        r.computer.text(id, " And more?");
        let (mut line, _) = r.call(phone, None).await;
        line.say(FromPhone::Ask { id: 7, text: "What time is it?".into(), have: 11, voice: None, heard: PACKETS, early: false, typed: false, unlocked: true }).await;
        let all = line.all().await;
        let rest = [
            FromComputer::Got { id: 7 },
            FromComputer::Text { id: 7, text: "ight.".into() },
            FromComputer::Sound { id: 7, packets: vec!["AQI=".into()] },
            FromComputer::Done { id: 7, error: None },
        ];
        assert_eq!(all, rest);
        assert_eq!(r.fscd.took(), [Heard::Stands(id)], "it isn't asked twice");
        // A very long one, of which nothing was heard yet: in lines that can be read.
        line.say(ask(8, false)).await;
        line.all().await;
        let long = "\u{1}é".repeat(LETTERS);
        r.computer.text(Id { phone, number: 8 }, &long);
        let parts: Vec<String> = line.all().await.into_iter().map(|m| if let FromComputer::Text { text, .. } = m { text } else { panic!("{m:?}") }).collect();
        assert_eq!((parts.len(), parts.concat() == long), (2, true));
    }

    #[tokio::test]
    async fn what_they_say_comes_once() {
        let r = Rig::new("spoken");
        let (phone, mut line) = r.paired().await;
        let id = Id { phone, number: 3 };
        let hear = FromPhone::Hear { id: 3, language: "de-DE".into(), ends: true, patient: false };
        let spoken = |from, n: u8| FromPhone::Spoken { id: 3, from, packets: (0..n).map(|i| ["AQ==", "Ag==", "Aw=="][from + i as usize].into()).collect() };
        line.say(spoken(0, 1)).await;
        line.say(hear.clone()).await;
        line.say(spoken(0, 2)).await;
        assert_eq!(line.all().await, [FromComputer::Got { id: 3 }]);
        let heard = Heard::Hear { id, language: "de-DE".into(), ends: true, patient: false };
        assert_eq!(r.fscd.took(), [heard, Heard::Spoken { id, packets: vec![vec![1], vec![2]] }], "none before it's to be heard");
        r.computer.hearing(id, "Wie".into());
        assert_eq!(line.all().await, [FromComputer::Hearing { id: 3, text: "Wie".into() }]);
        // Over the next connection from the beginning, and then the end.
        drop(line);
        let (mut line, _) = r.call(phone, None).await;
        line.say(hear).await;
        line.say(spoken(0, 3)).await;
        line.say(FromPhone::Over { id: 3 }).await;
        line.all().await;
        assert_eq!(r.fscd.took(), [Heard::Spoken { id, packets: vec![vec![3]] }, Heard::Over(id)]);
        r.computer.quiet(id);
        r.computer.said(id, "Wie spät ist es?".into());
        r.computer.done(id, None);
        let rest = line.all().await;
        assert_eq!(rest[rest.len() - 3..], [FromComputer::Quiet { id: 3 }, FromComputer::Said { id: 3, text: "Wie spät ist es?".into() }, FromComputer::Done { id: 3, error: None }]);
        line.say(spoken(3, 0)).await;
        line.all().await;
        assert!(r.fscd.took().is_empty());
    }

    #[tokio::test]
    async fn permission_is_asked_of_the_phone() {
        let r = Rig::new("may-i");
        let (phone, mut line) = r.paired().await;
        let (_, mut other) = r.paired().await;
        let id = Id { phone, number: 1 };
        line.say(ask(1, false)).await;
        line.all().await;
        r.fscd.took();
        r.computer.permission(id, "a", "run a command", "ls");
        r.computer.permission(id, "b", "run a command", &"x".repeat(LONGEST_DETAIL + 1));
        let all = line.all().await;
        assert_eq!(all[0], FromComputer::Permission { id: 1, ask: "a".into(), question: "run a command".into(), detail: "ls".into(), whole: true });
        assert!(matches!(&all[1], FromComputer::Permission { whole: false, .. }));
        // It's told again after a reconnection.
        drop(line);
        let (mut line, _) = r.call(phone, None).await;
        line.say(ask(1, false)).await;
        assert_eq!(line.all().await.len(), 3);
        r.fscd.took();
        // Not by another phone, nor what can't be read there.
        other.say(FromPhone::Answer { ask: "a".into(), allow: true }).await;
        other.all().await;
        line.say(FromPhone::Answer { ask: "b".into(), allow: true }).await;
        line.say(FromPhone::Answer { ask: "a".into(), allow: true }).await;
        line.say(FromPhone::Answer { ask: "b".into(), allow: false }).await;
        line.all().await;
        let answer = |ask: &str, allow| Heard::Answer { phone, ask: ask.into(), allow };
        assert_eq!(r.fscd.took(), [answer("a", true), answer("b", false)]);
        r.computer.permission_closed(id, "a");
        assert_eq!(line.all().await, [FromComputer::PermissionClosed { ask: "a".into() }]);
    }

    #[tokio::test]
    async fn early_ones_stand_or_are_stopped() {
        let r = Rig::new("early");
        let (phone, mut line) = r.paired().await;
        let id = |number| Id { phone, number };
        line.say(ask(1, true)).await;
        line.say(FromPhone::Stop { id: Some(1) }).await;
        line.say(ask(2, true)).await;
        line.say(FromPhone::Stands { id: 2 }).await;
        line.all().await;
        let early = |n| Heard::Ask { id: id(n), text: "What time is it?".into(), language: "en-GB".into(), voice: None, early: true, typed: false, unlocked: true };
        assert_eq!(r.fscd.took(), [early(1), Heard::Stop(id(1)), early(2), Heard::Stands(id(2))]);
    }

    /// Stopped while the line was gone, it's told over the next one; and the
    /// question that came after goes on.
    #[tokio::test]
    async fn a_stop_says_which() {
        let r = Rig::new("stop");
        let (phone, mut line) = r.paired().await;
        let id = |number| Id { phone, number };
        line.say(ask(1, false)).await;
        line.all().await;
        drop(line);
        let (mut line, _) = r.call(phone, None).await;
        line.say(FromPhone::Stop { id: Some(1) }).await;
        line.say(ask(2, false)).await;
        line.say(FromPhone::Stop { id: Some(1) }).await;
        line.all().await;
        r.computer.text(id(2), "Noon.");
        assert_eq!(line.all().await, [FromComputer::Text { id: 2, text: "Noon.".into() }]);
        // The first app doesn't say.
        line.say(FromPhone::Stop { id: None }).await;
        line.all().await;
        let stops: Vec<Heard> = r.fscd.took().into_iter().filter(|h| matches!(h, Heard::Stop(_))).collect();
        assert_eq!(stops, [Heard::Stop(id(1)), Heard::Stop(id(1)), Heard::Stop(id(2))]);
    }

    /// "Restart Custard Fish", asked on a phone, is sent again once it's
    /// back: it isn't to go on for ever.
    #[tokio::test]
    async fn nothing_is_done_again_after_a_restart() {
        let mut r = Rig::new("restart");
        let (phone, mut line) = r.paired().await;
        let id = |number| Id { phone, number };
        line.say(ask(1, false)).await;
        line.say(ask(2, true)).await;
        line.say(FromPhone::Stands { id: 2 }).await;
        line.say(FromPhone::New { id: Some(3) }).await;
        // Early, nothing came of it; nor of one that never got here.
        line.say(ask(4, true)).await;
        line.say(FromPhone::Stands { id: 5 }).await;
        line.all().await;
        // (Written on a thread of its own.)
        for _ in 0..100 {
            if load(&r.file).unwrap().did.get(&phone).is_some_and(|d| d.len() == 3) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let was = r.computer.0.run;
        r.computer = again(&r.file, &r.fscd);
        r.fscd.took();
        let (mut line, hello) = r.call(phone, None).await;
        assert!(matches!(hello, FromComputer::Welcome { run, .. } if run >= was && run > 0));
        let stopped = |n| [FromComputer::Got { id: n }, FromComputer::Done { id: n, error: Some(message::STOPPED.into()) }];
        for n in [1, 2] {
            line.say(ask(n, false)).await;
            assert_eq!(line.all().await, stopped(n));
        }
        line.say(FromPhone::New { id: Some(3) }).await;
        line.all().await;
        assert_eq!(r.fscd.took(), []);
        for n in [4, 5] {
            line.say(ask(n, false)).await;
            assert_eq!(line.all().await, [FromComputer::Got { id: n }]);
            assert!(matches!(&r.fscd.took()[..], [Heard::Ask { id: i, .. }] if *i == id(n)));
        }
        // Only the last ones are kept.
        for n in 100..200 {
            r.computer.0.does(id(n));
        }
        assert_eq!(lock(&r.computer.0.did)[&phone].len(), KEPT_NUMBERS);
        r.computer.remove(phone).unwrap();
        assert!(load(&r.file).unwrap().did.is_empty());
    }

    /// Over iroh itself, on this computer alone.
    #[tokio::test]
    async fn over_a_real_connection() {
        let r = Rig::new("real");
        let local = |key: SecretKey| iroh::Endpoint::builder(iroh::endpoint::presets::Minimal).secret_key(key).alpns(vec![crate::ALPN.to_vec()]).bind();
        let (here, there) = (local(r.computer.0.key.clone()).await.unwrap(), local(SecretKey::generate()).await.unwrap());
        let inner = r.computer.0.clone();
        let accepting = here.clone();
        tokio::spawn(async move {
            while let Some(i) = accepting.accept().await {
                let waiting = Arc::new(Semaphore::new(1)).try_acquire_owned().unwrap();
                let _ = take(i, &inner, waiting).await;
            }
        });
        for paired in [false, true] {
            let secret = paired.then(|| r.computer.pair().unwrap().secret_text());
            let connection = there.connect(here.addr(), crate::ALPN).await.unwrap();
            let (mut to, from) = connection.open_bi().await.unwrap();
            message::write(&mut to, &FromPhone::Hello { secret, name: "x".into(), language: "en-GB".into() }).await.unwrap();
            let hello = message::read::<FromComputer>(&mut BufReader::new(from)).await.unwrap().unwrap();
            assert_eq!(matches!(hello, FromComputer::Welcome { .. }), paired, "{hello:?}");
            connection.close(0u32.into(), b"");
        }
        assert_eq!(r.computer.phones()[0].id, there.id());
    }
}
