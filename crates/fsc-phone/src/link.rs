//! Keeps the phone's line to the computer: connects when it's needed, notices
//! when it's gone, and carries a question over to the next connection. Told
//! what to do (`Do`), it says what comes of it as `Event`s. How a connection
//! is made is `Dial`'s part, so that the tests can break it.

use anyhow::Result;
use base64::Engine;
use std::collections::HashMap;
use std::future::Future;
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncBufRead, AsyncWrite};
use tokio::sync::mpsc::{self, UnboundedReceiver};
use tokio::time::Instant;

use crate::message::{self, FromComputer, FromPhone, Turn};
use crate::phone::{Event, Listener, Why};
use crate::sound::{Packer, Unpacker};

/// What it's to do.
pub enum Do {
    Connect(String),
    Ask(Question),
    /// The early question with this number was all of it.
    Stands(u64),
    /// More of the user's voice (`sound::SPOKEN`), for the `What::Hear` with
    /// this number; and that this was all.
    Spoken(u64, Vec<f32>),
    Over(u64),
    /// To a permission question.
    Answer { ask: String, allow: bool },
    Stop,
    /// Begin a new conversation. With a number like a question's.
    New(u64),
    NetworkChanged,
    Disconnect,
}

pub struct Question {
    pub id: u64,
    pub what: What,
}

/// `message::FromPhone` says what each is.
pub enum What {
    /// `voice`: the computer's, to say the answer with.
    Ask { text: String, voice: Option<String>, early: bool, typed: bool, unlocked: bool },
    Say { text: String, voice: String },
    Hear { language: String, ends: bool, patient: bool },
}

pub trait Dial: Send + Sync + 'static {
    fn dial(&self, code: &str) -> impl Future<Output = Result<Wire>> + Send;
    fn network_changed(&self) -> impl Future<Output = ()> + Send;
    /// No connection is needed for now, perhaps for days.
    fn rest(&self);
}

/// An open connection. `_close` closes it when it's dropped.
pub struct Wire {
    to: Box<dyn AsyncWrite + Send + Unpin>,
    from: Box<dyn AsyncBufRead + Send + Unpin>,
    _close: Box<dyn Send>,
}

impl Wire {
    pub fn new(to: impl AsyncWrite + Send + Unpin + 'static, from: impl AsyncBufRead + Send + Unpin + 'static, close: impl Send + 'static) -> Self {
        Self { to: Box::new(to), from: Box::new(from), _close: Box::new(close) }
    }
}

/// The computer is there, and won't have this phone: trying again won't help.
#[derive(Debug)]
pub struct Refused;

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("the computer doesn't know this phone")
    }
}

impl std::error::Error for Refused {}

/// Said something that's always answered at once: no answer for this long, and
/// the line is taken to be dead. Longer than a slow mobile network takes.
const QUIET: Duration = Duration::from_secs(4);
/// While an answer is awaited, ask this often whether the line's still there.
const LOOK: Duration = Duration::from_secs(3);
/// One try to connect.
const REACH: Duration = Duration::from_secs(10);
/// With a question waiting, go on trying this long.
const PATIENCE: Duration = Duration::from_secs(30);
const BETWEEN: Duration = Duration::from_millis(500);
/// Of sound in one message: a second.
const PACKETS: usize = 50;

/// The question being answered.
struct Asked {
    question: Question,
    /// How much of the answer has come (`char`s).
    have: usize,
    /// How much of its sound has (packets).
    heard: usize,
    /// What the user said, for `What::Hear`: kept, as it's all said again
    /// over a new connection. Whether that's all of it.
    spoken: Vec<String>,
    packer: Option<Packer>,
    over: bool,
    unpacker: Option<Unpacker>,
    /// The permission questions the user is being asked.
    asks: Vec<String>,
    /// Of those, the ones not heard of again since the line was made anew.
    gone: Vec<String>,
    /// The computer hasn't been heard about it since: from when patience runs.
    since: Instant,
    /// The computer may know of it.
    told: bool,
}

impl Asked {
    fn new(question: Question) -> Self {
        Self { question, have: 0, heard: 0, spoken: Vec::new(), packer: None, over: false, unpacker: None, asks: Vec::new(), gone: Vec::new(), since: Instant::now(), told: false }
    }

    /// What to say to the computer to get it, or the rest of it.
    fn say(&mut self) -> Vec<FromPhone> {
        self.told = true;
        let (id, heard) = (self.question.id, self.heard);
        match &self.question.what {
            What::Say { text, voice } => vec![FromPhone::Say { id, text: text.clone(), voice: voice.clone(), heard }],
            What::Ask { text, voice, early, typed, unlocked } => {
                let (text, voice) = (text.clone(), voice.clone());
                vec![FromPhone::Ask { id, text, have: self.have, voice, heard, early: *early, typed: *typed, unlocked: *unlocked }]
            }
            What::Hear { language, ends, patient } => {
                let mut say = vec![FromPhone::Hear { id, language: language.clone(), ends: *ends, patient: *patient }];
                say.extend(self.spoken(0));
                say.extend(self.over.then_some(FromPhone::Over { id }));
                say
            }
        }
    }

    /// What they said, but for the first `from` packets.
    fn spoken(&self, from: usize) -> impl Iterator<Item = FromPhone> {
        let id = self.question.id;
        self.spoken[from..].chunks(PACKETS).enumerate().map(move |(i, p)| FromPhone::Spoken { id, from: from + i * PACKETS, packets: p.to_vec() })
    }

    /// They said this, and that's `all`. What's new to say to the computer.
    fn speaks(&mut self, pcm: &[f32], all: bool) -> Result<Vec<FromPhone>> {
        if self.over || !matches!(self.question.what, What::Hear { .. }) {
            return Ok(Vec::new());
        }
        let packer = match &mut self.packer {
            Some(p) => p,
            None => self.packer.insert(Packer::spoken()?),
        };
        let mut packets = packer.push(pcm)?;
        if all {
            packets.extend(packer.finish()?);
        }
        let had = self.spoken.len();
        self.spoken.extend(packets.iter().map(|p| base64::engine::general_purpose::STANDARD.encode(p)));
        self.over = all;
        Ok(self.spoken(had).chain(all.then_some(FromPhone::Over { id: self.question.id })).collect())
    }

    fn patient(&self) -> bool {
        self.since.elapsed() < PATIENCE
    }
}

/// Why a connection was left.
enum Left {
    Broken,
    ByUs,
    /// For another computer.
    Elsewhere,
}

struct Link<D> {
    dial: Arc<D>,
    listener: Arc<dyn Listener>,
    code: Option<String>,
    asked: Option<Asked>,
    /// What must arrive though nothing comes back for it: said again over
    /// the next connection, until a ping sent after it was answered.
    owed: Vec<FromPhone>,
    owed_since: Instant,
    /// Given up on, though the computer may know of it, and be at it.
    lost: Option<u64>,
    /// What the computer has told of the conversation.
    turns: HashMap<u64, Turn>,
}

pub async fn run<D: Dial>(mut todo: UnboundedReceiver<Do>, dial: Arc<D>, listener: Arc<dyn Listener>) {
    let mut link = Link { dial, listener, code: None, asked: None, owed: Vec::new(), owed_since: Instant::now(), lost: None, turns: HashMap::new() };
    // Whether there's to be a connection.
    let mut wanted = false;
    loop {
        if !wanted {
            // (Not for one that's to be made anew at once.)
            let next = match todo.try_recv() {
                Ok(d) => Some(d),
                Err(_) => {
                    link.dial.rest();
                    todo.recv().await
                }
            };
            match next {
                None => return,
                Some(d) => wanted = link.idle(d).await,
            }
            continue;
        }
        let Some(code) = link.code.clone() else {
            link.give_up(Why::NotPaired);
            wanted = false;
            continue;
        };
        link.listener.heard(Event::Connecting);
        let dial = link.dial.clone();
        let dialling = tokio::time::timeout(REACH, dial.dial(&code));
        tokio::pin!(dialling);
        let wire = loop {
            tokio::select! {
                // The user first: a "stop" said meanwhile must count.
                biased;
                d = todo.recv() => match d {
                    None => return,
                    // Anew, over the network there is now.
                    Some(Do::NetworkChanged) => {
                        link.dial.network_changed().await;
                        break None;
                    }
                    Some(Do::Disconnect) => {
                        wanted = false;
                        break None;
                    }
                    Some(Do::Connect(other)) if other != code => {
                        link.connect(other);
                        break None;
                    }
                    Some(d) => {
                        link.idle(d).await;
                    }
                },
                w = &mut dialling => break Some(w.unwrap_or_else(|_| Err(anyhow::anyhow!("no connection in time")))),
            }
        };
        match wire {
            None => {}
            Some(Ok(wire)) => {
                let began = Instant::now();
                match link.talk(wire, &mut todo).await {
                    // Anew: for the question, or for the one that's perhaps
                    // being said. Not for ever, nor over and over.
                    Some(Left::Broken) if link.waits().unwrap_or(began.elapsed() > QUIET) => {}
                    Some(Left::Elsewhere) => {}
                    Some(Left::Broken) => {
                        link.give_up(Why::Unreachable);
                        wanted = false;
                    }
                    Some(Left::ByUs) => wanted = false,
                    None => return,
                }
            }
            Some(Err(e)) => {
                let again = link.waits() == Some(true) && !e.is::<Refused>();
                if again {
                    tokio::time::sleep(BETWEEN).await;
                } else {
                    eprintln!("fsc-phone: {e:#}");
                    link.give_up(if e.is::<Refused>() { Why::Refused } else { Why::Unreachable });
                    wanted = false;
                }
            }
        }
    }
}

impl<D: Dial> Link<D> {
    /// Something to do while there's no connection. Whether there's to be one.
    async fn idle(&mut self, d: Do) -> bool {
        match d {
            Do::Connect(code) => {
                self.connect(code);
                true
            }
            Do::Ask(q) => {
                self.ask(q);
                true
            }
            Do::Stands(id) => {
                self.stands(id);
                true
            }
            // (It's said once there's a connection, if anyone's to hear it.)
            Do::Spoken(id, pcm) => {
                self.speaks(id, &pcm, false);
                self.asked.is_some()
            }
            Do::Over(id) => {
                self.speaks(id, &[], true);
                self.asked.is_some()
            }
            Do::Answer { ask, allow } => {
                self.answer(ask, allow);
                true
            }
            Do::Stop => self.stop(),
            Do::New(id) => {
                self.owe(FromPhone::New { id: Some(id) });
                true
            }
            Do::NetworkChanged => {
                self.dial.network_changed().await;
                false
            }
            Do::Disconnect => false,
        }
    }

    /// What was for another computer isn't for this one.
    fn connect(&mut self, code: String) {
        if self.code.as_ref().is_some_and(|had| *had != code) {
            self.owed.clear();
            self.lost = None;
            self.turns.clear();
        }
        self.code = Some(code);
    }

    fn ask(&mut self, q: Question) -> &mut Asked {
        // (The computer drops it for this one, if it isn't the same.)
        self.lost = None;
        self.asked.insert(Asked::new(q))
    }

    /// Whether the computer has to hear of it.
    fn stop(&mut self) -> bool {
        let known = self.asked.take().filter(|a| a.told).map(|a| a.question.id).or(self.lost);
        self.lost = None;
        if let Some(id) = known {
            self.owe(FromPhone::Stop { id: Some(id) });
        }
        known.is_some()
    }

    fn owe(&mut self, m: FromPhone) {
        self.owed_since = Instant::now();
        self.owed.push(m);
    }

    /// Whether to go on trying for what there is to say. `None`: there's
    /// nothing.
    fn waits(&self) -> Option<bool> {
        let owed = (!self.owed.is_empty()).then(|| self.owed_since.elapsed() < PATIENCE);
        self.asked.as_ref().map(Asked::patient).into_iter().chain(owed).reduce(|a, b| a || b)
    }

    fn stands(&mut self, id: u64) {
        if let Some(a) = self.asked.as_mut().filter(|a| a.question.id == id)
            && let What::Ask { early, .. } = &mut a.question.what
        {
            *early = false;
        }
        // (Only the last question's answer is still wanted.)
        self.owed.retain(|m| !matches!(m, FromPhone::Stands { .. }));
        self.owe(FromPhone::Stands { id });
    }

    /// What's new to say of what the user says.
    fn speaks(&mut self, id: u64, pcm: &[f32], all: bool) -> Vec<FromPhone> {
        let Some(a) = self.asked.as_mut().filter(|a| a.question.id == id) else { return Vec::new() };
        a.speaks(pcm, all).inspect_err(|e| eprintln!("fsc-phone: {e:#}")).unwrap_or_default()
    }

    fn answer(&mut self, ask: String, allow: bool) {
        if let Some(a) = &mut self.asked {
            a.asks.retain(|open| *open != ask);
        }
        self.owe(FromPhone::Answer { ask, allow });
    }

    fn give_up(&mut self, why: Why) {
        // (Whenever they talk again: what was to be stopped still is.)
        self.owed.retain(|m| matches!(m, FromPhone::Stop { .. }));
        self.listener.heard(Event::Lost { why });
        if let Some(a) = self.asked.take() {
            self.lost = a.told.then_some(a.question.id);
            self.listener.heard(Event::Done { id: a.question.id, error: None, lost: Some(why) });
        }
    }

    /// Pass things both ways until it ends. `None`: the app is gone.
    async fn talk(&mut self, wire: Wire, todo: &mut UnboundedReceiver<Do>) -> Option<Left> {
        let Wire { mut to, from, _close } = wire;
        // Read apart: a read given up halfway would lose half a line.
        let (heard, mut hearing) = mpsc::unbounded_channel();
        let reading = tokio::spawn(async move {
            let mut from = from;
            while let Ok(Some(m)) = message::read::<FromComputer>(&mut from).await {
                if heard.send(m).is_err() {
                    break;
                }
            }
        });
        let _reading = Abort(reading);
        // Since when an answer to something is due.
        let mut due: Option<Instant> = None;
        let mut look = Instant::now() + LOOK;
        let mut pings = 0;
        // The ping that was sent after all that's owed.
        let mut settled = None;
        // (All of the conversation is told anew over each connection.)
        self.turns.clear();
        // (First, as it's about what came before the question.)
        let mut say = self.owed.clone();
        if let Some(a) = &mut self.asked {
            a.gone = a.asks.clone();
            say.extend(a.say());
        }
        if !say.is_empty() {
            pings += 1;
            settled = Some(pings);
            say.push(FromPhone::Ping { id: pings });
        }
        let mut owing = false;
        loop {
            if std::mem::take(&mut owing) {
                say.extend(self.owed.iter().cloned());
                pings += 1;
                settled = Some(pings);
                say.push(FromPhone::Ping { id: pings });
            }
            for m in say.drain(..) {
                // (What's said isn't answered, or not before it's all there.)
                if !matches!(m, FromPhone::Stop { .. } | FromPhone::Spoken { .. } | FromPhone::Over { .. }) {
                    due.get_or_insert_with(Instant::now);
                }
                // Not sent for as long as it takes: that's quiet, too.
                if !matches!(tokio::time::timeout(QUIET, message::write(&mut to, &m)).await, Ok(Ok(()))) {
                    return Some(Left::Broken);
                }
            }
            let mut ping = || {
                pings += 1;
                FromPhone::Ping { id: pings }
            };
            tokio::select! {
                m = hearing.recv() => {
                    let Some(m) = m else { return Some(Left::Broken) };
                    due = None;
                    if matches!(m, FromComputer::Pong { id } if Some(id) == settled) {
                        self.settled();
                    }
                    self.heard(m);
                }
                d = todo.recv() => match d? {
                    // Already there, as far as anyone knows: look.
                    Do::Connect(code) if self.code.as_ref() == Some(&code) => say.push(ping()),
                    Do::Connect(code) => {
                        self.connect(code);
                        return Some(Left::Elsewhere);
                    }
                    Do::Ask(q) => say.extend(self.ask(q).say()),
                    Do::Spoken(id, pcm) => say.extend(self.speaks(id, &pcm, false)),
                    Do::Over(id) => say.extend(self.speaks(id, &[], true)),
                    Do::Stands(id) => {
                        self.stands(id);
                        owing = true;
                    }
                    Do::Answer { ask, allow } => {
                        self.answer(ask, allow);
                        owing = true;
                    }
                    Do::Stop => owing = self.stop(),
                    Do::New(id) => {
                        self.owe(FromPhone::New { id: Some(id) });
                        owing = true;
                    }
                    Do::NetworkChanged => {
                        self.dial.network_changed().await;
                        say.push(ping());
                    }
                    Do::Disconnect => return Some(Left::ByUs),
                },
                _ = tokio::time::sleep_until(due.map_or(look, |d| d + QUIET)) => {
                    if due.is_some() {
                        return Some(Left::Broken);
                    }
                    look = Instant::now() + LOOK;
                    if self.asked.is_some() {
                        say.push(ping());
                    }
                }
            }
        }
    }

    /// Everything owed has arrived, and everything the computer had to say
    /// by then is here.
    fn settled(&mut self) {
        self.owed.clear();
        let Some(a) = &mut self.asked else { return };
        for ask in std::mem::take(&mut a.gone) {
            a.asks.retain(|open| *open != ask);
            self.listener.heard(Event::PermissionClosed { ask });
        }
    }

    fn heard(&mut self, m: FromComputer) {
        if let Some(a) = &mut self.asked {
            a.since = Instant::now();
        }
        let m = match m {
            FromComputer::Turn(t) => {
                self.turns.insert(t.key, t);
                return;
            }
            FromComputer::Conversation { keys } => {
                let turns: Vec<Turn> = keys.iter().filter_map(|k| self.turns.get(k).cloned()).collect();
                self.turns.retain(|k, _| keys.contains(k));
                return self.listener.heard(Event::Conversation { turns });
            }
            m => m,
        };
        let Some(a) = &mut self.asked else { return };
        match m {
            FromComputer::Text { id, text } if id == a.question.id => {
                a.have += text.chars().count();
                self.listener.heard(Event::Text { id, text });
            }
            FromComputer::Sound { id, packets } if id == a.question.id => {
                a.heard += packets.len();
                match unpack(&mut a.unpacker, &packets) {
                    Ok(pcm) => self.listener.heard(Event::Sound { id, pcm }),
                    Err(e) => eprintln!("fsc-phone: {e:#}"),
                }
            }
            FromComputer::Hearing { id, text } if id == a.question.id => self.listener.heard(Event::Hearing { id, text }),
            FromComputer::Quiet { id } if id == a.question.id => self.listener.heard(Event::Quiet { id }),
            FromComputer::Said { id, text } if id == a.question.id => self.listener.heard(Event::Said { id, text }),
            FromComputer::Permission { id, ask, question, detail, whole } if id == a.question.id => {
                a.gone.retain(|g| *g != ask);
                // (Told again over a new line: they see it already. Or have
                // just answered it.)
                let answered = self.owed.iter().any(|m| matches!(m, FromPhone::Answer { ask: said, .. } if *said == ask));
                if !answered && !a.asks.contains(&ask) {
                    a.asks.push(ask.clone());
                    self.listener.heard(Event::Permission { id, ask, question, detail, whole });
                }
            }
            FromComputer::PermissionClosed { ask } if a.asks.contains(&ask) => {
                a.asks.retain(|open| *open != ask);
                self.listener.heard(Event::PermissionClosed { ask });
            }
            FromComputer::Done { id, error } if id == a.question.id => {
                self.asked = None;
                self.listener.heard(Event::Done { id, error, lost: None });
            }
            _ => {}
        }
    }
}

fn unpack(unpacker: &mut Option<Unpacker>, packets: &[String]) -> Result<Vec<u8>> {
    let unpacker = match unpacker {
        Some(u) => u,
        None => unpacker.insert(Unpacker::new()?),
    };
    let mut pcm = Vec::new();
    for p in packets {
        unpacker.unpack(&base64::engine::general_purpose::STANDARD.decode(p)?, &mut pcm)?;
    }
    Ok(pcm)
}

struct Abort(tokio::task::JoinHandle<()>);

impl Drop for Abort {
    fn drop(&mut self) {
        self.0.abort();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::sync::Mutex;
    use tokio::io::{BufReader, DuplexStream, ReadHalf, WriteHalf};

    /// What each connection in turn does.
    #[derive(Clone, Copy, PartialEq)]
    enum Computer {
        Works,
        /// Takes everything and says nothing.
        Dead,
        /// Says half the answer, then nothing.
        Halfway,
        /// Asks permission for each question, and then nothing.
        Asks,
        /// Can't be connected to.
        Away,
        /// Nor does it say so.
        Slow,
        Refuses,
    }

    struct Fake {
        next: Arc<Mutex<VecDeque<Computer>>>,
        /// The codes.
        dialled: Arc<Mutex<Vec<String>>>,
        /// (`text`, `have`) of each question that arrived.
        asked: Arc<Mutex<Vec<(String, usize)>>>,
        /// Everything but questions and pings.
        told: Arc<Mutex<Vec<FromPhone>>>,
        /// How often it could rest.
        rested: Arc<Mutex<usize>>,
    }

    /// Packets of sound in the answer said aloud.
    const SOUND: usize = 10;
    const ANSWER: &str = "Paris, naturally.";

    impl Dial for Fake {
        async fn dial(&self, code: &str) -> Result<Wire> {
            self.dialled.lock().unwrap().push(code.into());
            let how = {
                // The last one goes on as it is.
                let mut next = self.next.lock().unwrap();
                if next.len() > 1 { next.pop_front().unwrap() } else { next[0] }
            };
            match how {
                Computer::Away => anyhow::bail!("no route"),
                Computer::Slow => std::future::pending().await,
                Computer::Refuses => return Err(Refused.into()),
                _ => {}
            }
            let (ours, theirs) = tokio::io::duplex(4096);
            let (from, to) = tokio::io::split(ours);
            tokio::spawn(computer(tokio::io::split(theirs), how, self.asked.clone(), self.told.clone()));
            Ok(Wire::new(to, BufReader::new(from), ()))
        }

        async fn network_changed(&self) {}

        fn rest(&self) {
            *self.rested.lock().unwrap() += 1;
        }
    }

    async fn computer((from, mut to): (ReadHalf<DuplexStream>, WriteHalf<DuplexStream>), how: Computer, asked: Arc<Mutex<Vec<(String, usize)>>>, told: Arc<Mutex<Vec<FromPhone>>>) {
        let mut from = BufReader::new(from);
        let mut quiet = how == Computer::Dead;
        while let Ok(Some(m)) = message::read::<FromPhone>(&mut from).await {
            if let FromPhone::Ask { text, have, .. } = &m {
                asked.lock().unwrap().push((text.clone(), *have));
            } else if let FromPhone::Spoken { from, packets, .. } = &m {
                asked.lock().unwrap().push(("spoken".into(), from + packets.len()));
            } else if !matches!(m, FromPhone::Ping { .. }) {
                told.lock().unwrap().push(m.clone());
            }
            if quiet {
                continue;
            }
            let says = match m {
                FromPhone::Say { id, heard, .. } => {
                    let mut packer = crate::sound::Packer::new(48000).unwrap();
                    let packets = packer.push(&[0.1; 960 * SOUND]).unwrap();
                    let packets: Vec<_> = packets[heard..].iter().map(|p| base64::engine::general_purpose::STANDARD.encode(p)).collect();
                    if how == Computer::Halfway {
                        quiet = true;
                        vec![FromComputer::Sound { id, packets: packets[..4].to_vec() }]
                    } else {
                        vec![FromComputer::Sound { id, packets }, FromComputer::Done { id, error: None }]
                    }
                }
                FromPhone::Ask { id, .. } if how == Computer::Asks => {
                    quiet = true;
                    vec![FromComputer::Got { id }, FromComputer::Permission { id, ask: "a".into(), question: "May I run a command?".into(), detail: "ls".into(), whole: true }]
                }
                FromPhone::Ask { id, have, .. } => {
                    let rest: String = ANSWER.chars().skip(have).collect();
                    if how == Computer::Halfway {
                        quiet = true;
                        vec![FromComputer::Got { id }, FromComputer::Text { id, text: rest[..5].into() }]
                    } else {
                        vec![FromComputer::Got { id }, FromComputer::Text { id, text: rest }, FromComputer::Done { id, error: None }]
                    }
                }
                FromPhone::Ping { id } => vec![FromComputer::Pong { id }],
                FromPhone::Hear { id, .. } => vec![FromComputer::Got { id }],
                // The line goes in the middle of what they say.
                FromPhone::Spoken { from, .. } if how == Computer::Halfway => {
                    quiet = from > 0;
                    vec![]
                }
                FromPhone::Over { id } => vec![FromComputer::Quiet { id }, FromComputer::Said { id, text: "Hello.".into() }, FromComputer::Done { id, error: None }],
                _ => vec![],
            };
            for s in says {
                message::write(&mut to, &s).await.unwrap();
            }
        }
    }

    fn question(id: u64, text: &str, early: bool) -> Question {
        Question { id, what: What::Ask { text: text.into(), voice: None, early, typed: false, unlocked: true } }
    }

    struct Tell(mpsc::UnboundedSender<Event>);

    impl Listener for Tell {
        fn heard(&self, event: Event) {
            let _ = self.0.send(event);
        }
    }

    struct Rig {
        todo: mpsc::UnboundedSender<Do>,
        events: UnboundedReceiver<Event>,
        asked: Arc<Mutex<Vec<(String, usize)>>>,
        told: Arc<Mutex<Vec<FromPhone>>>,
        next: Arc<Mutex<VecDeque<Computer>>>,
        dialled: Arc<Mutex<Vec<String>>>,
        rested: Arc<Mutex<usize>>,
    }

    impl Rig {
        fn new(next: &[Computer]) -> Self {
            let (asked, told) = (Arc::default(), Arc::default());
            let (todo, doing) = mpsc::unbounded_channel();
            let (tell, events) = mpsc::unbounded_channel();
            let next = Arc::new(Mutex::new(next.iter().copied().collect()));
            let (dialled, rested) = (Arc::default(), Arc::default());
            let fake = Fake { next: Arc::clone(&next), dialled: Arc::clone(&dialled), asked: Arc::clone(&asked), told: Arc::clone(&told), rested: Arc::clone(&rested) };
            tokio::spawn(run(doing, Arc::new(fake), Arc::new(Tell(tell))));
            let _ = todo.send(Do::Connect("code".into()));
            Self { todo, events, asked, told, next, dialled, rested }
        }

        fn ask(&self, id: u64) {
            let _ = self.todo.send(Do::Ask(question(id, "What's the capital of France?", false)));
        }

        /// The answer to `id` as it came, why it failed, and how long it took.
        async fn answer(&mut self, id: u64) -> (String, Option<Why>, Duration) {
            let began = Instant::now();
            let mut all = String::new();
            loop {
                match tokio::time::timeout(Duration::from_secs(120), self.events.recv()).await.expect("it never ended").unwrap() {
                    Event::Text { id: i, text } if i == id => all += &text,
                    Event::Done { id: i, lost, .. } if i == id => return (all, lost, began.elapsed()),
                    _ => {}
                }
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn asks_and_hears() {
        let mut r = Rig::new(&[Computer::Works]);
        r.ask(1);
        assert_eq!(r.answer(1).await.0, ANSWER);
        r.ask(2);
        assert_eq!(r.answer(2).await.0, ANSWER);
        assert_eq!(r.asked.lock().unwrap().len(), 2);
    }

    /// Asked over a line that's dead without a word, as when the phone went
    /// from Wi-Fi to a hotspot: it's asked again over a new one.
    #[tokio::test(start_paused = true)]
    async fn a_dead_line_is_noticed() {
        let mut r = Rig::new(&[Computer::Dead, Computer::Works]);
        r.ask(1);
        let (all, error, took) = r.answer(1).await;
        assert_eq!((all.as_str(), error), (ANSWER, None));
        assert!(took < Duration::from_secs(5), "{took:?}");
    }

    /// Connected before there's anything to ask: opening the app looks
    /// whether the line is there, so it's a new one by the time it's asked.
    #[tokio::test(start_paused = true)]
    async fn opening_the_app_looks() {
        let mut r = Rig::new(&[Computer::Dead, Computer::Works]);
        tokio::time::sleep(Duration::from_secs(60)).await;
        let _ = r.todo.send(Do::Connect("code".into()));
        tokio::time::sleep(Duration::from_secs(3)).await;
        r.ask(1);
        let (all, _, took) = r.answer(1).await;
        assert_eq!(all, ANSWER);
        assert!(took < Duration::from_millis(1500), "{took:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn the_rest_of_an_answer_follows() {
        let mut r = Rig::new(&[Computer::Halfway, Computer::Works]);
        r.ask(1);
        assert_eq!(r.answer(1).await.0, ANSWER);
        assert_eq!(r.asked.lock().unwrap().iter().map(|a| a.1).collect::<Vec<_>>(), [0, 5]);
    }

    #[tokio::test(start_paused = true)]
    async fn the_rest_of_the_sound_follows() {
        let mut r = Rig::new(&[Computer::Halfway, Computer::Works]);
        let _ = r.todo.send(Do::Ask(Question { id: 1, what: What::Say { text: "Hello.".into(), voice: "alan".into() } }));
        let mut bytes = 0;
        loop {
            match tokio::time::timeout(Duration::from_secs(60), r.events.recv()).await.expect("it never ended").unwrap() {
                Event::Sound { pcm, .. } => bytes += pcm.len(),
                Event::Done { error, .. } => break assert_eq!(error, None),
                _ => {}
            }
        }
        assert_eq!(bytes, SOUND * 960 * 2);
    }

    /// What they say arrives whole, though the line breaks in the middle, and
    /// what was said before there was one.
    #[tokio::test(start_paused = true)]
    async fn what_they_say_outlives_the_line() {
        let mut r = Rig::new(&[Computer::Away, Computer::Halfway, Computer::Works]);
        let _ = r.todo.send(Do::Ask(Question { id: 1, what: What::Hear { language: "en-US".into(), ends: true, patient: false } }));
        for _ in 0..100 {
            let _ = r.todo.send(Do::Spoken(1, vec![0.1; 1600]));
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        let _ = r.todo.send(Do::Over(1));
        let mut said = String::new();
        loop {
            match tokio::time::timeout(Duration::from_secs(60), r.events.recv()).await.expect("it never ended").unwrap() {
                Event::Said { text, .. } => said = text,
                Event::Done { error, lost, .. } => break assert_eq!((error, lost), (None, None)),
                _ => {}
            }
        }
        assert_eq!(said, "Hello.");
        let packets: Vec<usize> = r.asked.lock().unwrap().iter().map(|a| a.1).collect();
        // (A little silence at the end pushes the last of it out.)
        assert!((500..=502).contains(packets.last().unwrap()), "{packets:?}");
        assert!(packets.windows(2).any(|w| w[1] < w[0] || w[1] - w[0] == PACKETS), "said again from the beginning: {packets:?}");
        // Sound for one that's over goes nowhere.
        r.asked.lock().unwrap().clear();
        let _ = r.todo.send(Do::Spoken(1, vec![0.1; 16000]));
        tokio::time::sleep(Duration::from_secs(1)).await;
        assert!(r.asked.lock().unwrap().is_empty());
    }

    /// Said over a line that's dead, it's said again over the next: also
    /// that an early question stands, though its answer is here already.
    #[tokio::test(start_paused = true)]
    async fn what_must_arrive_does() {
        let mut r = Rig::new(&[Computer::Asks, Computer::Works]);
        let _ = r.todo.send(Do::Ask(question(1, "Tidy up", true)));
        let _ = r.todo.send(Do::Stands(1));
        while !matches!(r.events.recv().await.unwrap(), Event::Permission { .. }) {}
        let _ = r.todo.send(Do::Answer { ask: "a".into(), allow: true });
        assert_eq!(r.answer(1).await.0, ANSWER);
        tokio::time::sleep(Duration::from_secs(60)).await;
        let told = std::mem::take(&mut *r.told.lock().unwrap());
        let (stands, answer) = (FromPhone::Stands { id: 1 }, FromPhone::Answer { ask: "a".into(), allow: true });
        assert_eq!(told, [stands.clone(), stands.clone(), answer.clone(), stands.clone(), answer], "said until it's certain, and no more");
        let _ = r.todo.send(Do::Stands(1));
        tokio::time::sleep(Duration::from_secs(1)).await;
        assert_eq!(*r.told.lock().unwrap(), [stands]);
    }

    /// The line breaks while they're asked: the question stays as it is if
    /// it's still open, and goes if it isn't.
    #[tokio::test(start_paused = true)]
    async fn a_permission_question_outlives_the_line() {
        let mut r = Rig::new(&[Computer::Asks, Computer::Asks, Computer::Works]);
        r.ask(1);
        let mut events = Vec::new();
        loop {
            match tokio::time::timeout(Duration::from_secs(60), r.events.recv()).await.expect("it never ended").unwrap() {
                Event::Permission { ask, .. } => events.push(format!("asks {ask}")),
                Event::PermissionClosed { ask } => events.push(format!("closed {ask}")),
                Event::Done { .. } => break,
                _ => {}
            }
        }
        assert_eq!(events[0], "asks a");
        assert!(events.len() == 1 || events[1..] == ["closed a"], "{events:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn gives_up_and_says_so() {
        for away in [Computer::Away, Computer::Dead] {
            let mut r = Rig::new(&[away]);
            r.ask(1);
            let (_, error, took) = r.answer(1).await;
            assert_eq!(error, Some(Why::Unreachable));
            assert!(took > Duration::from_secs(25) && took < Duration::from_secs(45), "{took:?}");
        }
    }

    /// Whatever ends the connection: left open, the way to connect costs 5 MB an hour.
    #[tokio::test(start_paused = true)]
    async fn rests_when_its_not_needed() {
        let mut r = Rig::new(&[Computer::Works]);
        r.ask(1);
        assert_eq!(r.answer(1).await.0, ANSWER);
        tokio::time::sleep(Duration::from_secs(60)).await;
        assert_eq!(*r.rested.lock().unwrap(), 0, "still connected");
        // In another language: gone and back at once.
        let _ = r.todo.send(Do::Disconnect);
        let _ = r.todo.send(Do::Connect("code".into()));
        tokio::time::sleep(Duration::from_secs(5)).await;
        assert_eq!((*r.rested.lock().unwrap(), r.dialled.lock().unwrap().len()), (0, 2));
        let _ = r.todo.send(Do::Disconnect);
        tokio::time::sleep(Duration::from_secs(5)).await;
        assert_eq!(*r.rested.lock().unwrap(), 1);
        r.ask(2);
        assert_eq!(r.answer(2).await.0, ANSWER);
        let r = Rig::new(&[Computer::Away]);
        tokio::time::sleep(Duration::from_secs(60)).await;
        assert_eq!(*r.rested.lock().unwrap(), 1, "given up on");
    }

    #[tokio::test(start_paused = true)]
    async fn refused_is_said_at_once() {
        let mut r = Rig::new(&[Computer::Refuses]);
        r.ask(1);
        let (_, error, took) = r.answer(1).await;
        assert_eq!(error, Some(Why::Refused));
        assert!(took < Duration::from_secs(1));
    }

    #[tokio::test(start_paused = true)]
    async fn back_after_being_away() {
        let mut r = Rig::new(&[Computer::Away, Computer::Away, Computer::Works]);
        r.ask(1);
        assert_eq!(r.answer(1).await.0, ANSWER);
    }

    #[tokio::test(start_paused = true)]
    async fn a_new_conversation_comes_before_whats_asked_in_it() {
        let mut r = Rig::new(&[Computer::Away, Computer::Works]);
        let new = FromPhone::New { id: Some(1) };
        let _ = r.todo.send(Do::New(1));
        r.ask(2);
        assert_eq!(r.answer(2).await.0, ANSWER);
        assert_eq!(*r.told.lock().unwrap(), std::slice::from_ref(&new));
        // Not again over the next connection.
        let _ = r.todo.send(Do::Disconnect);
        r.ask(3);
        assert_eq!(r.answer(3).await.0, ANSWER);
        assert_eq!(*r.told.lock().unwrap(), [new]);
    }

    /// Over a line that's dead, or gone: they aren't lost, and are said until
    /// it's certain.
    #[tokio::test(start_paused = true)]
    async fn stop_and_new_arrive() {
        let r = Rig::new(&[Computer::Dead, Computer::Away, Computer::Works]);
        r.ask(1);
        tokio::time::sleep(Duration::from_millis(100)).await;
        let _ = r.todo.send(Do::Stop);
        let _ = r.todo.send(Do::New(2));
        tokio::time::sleep(Duration::from_secs(20)).await;
        let (stop, new) = (FromPhone::Stop { id: Some(1) }, FromPhone::New { id: Some(2) });
        let told = std::mem::take(&mut *r.told.lock().unwrap());
        assert_eq!(told[told.len() - 2..], [stop.clone(), new]);
        tokio::time::sleep(Duration::from_secs(60)).await;
        assert!(r.told.lock().unwrap().is_empty(), "no more than it takes");
        // Asked, and then the line is gone for longer than it's tried: "stop"
        // is for that one still.
        let mut r = Rig::new(&[Computer::Dead, Computer::Away]);
        r.ask(1);
        assert_eq!(r.answer(1).await.1, Some(Why::Unreachable));
        r.told.lock().unwrap().clear();
        let _ = r.todo.send(Do::Stop);
        tokio::time::sleep(Duration::from_secs(60)).await;
        *r.next.lock().unwrap() = [Computer::Works].into();
        let _ = r.todo.send(Do::Connect("code".into()));
        tokio::time::sleep(Duration::from_secs(5)).await;
        assert_eq!(*r.told.lock().unwrap(), [stop]);
    }

    /// The code of another computer is read while the first is dialled, or
    /// just connected.
    #[tokio::test(start_paused = true)]
    async fn another_computers_code_counts_at_once() {
        for first in [Computer::Slow, Computer::Works] {
            let mut r = Rig::new(&[first, Computer::Works]);
            tokio::time::sleep(Duration::from_millis(100)).await;
            let _ = r.todo.send(Do::Connect("other".into()));
            tokio::time::sleep(Duration::from_millis(100)).await;
            assert_eq!(*r.dialled.lock().unwrap(), ["code", "other"]);
            r.ask(1);
            let (all, _, took) = r.answer(1).await;
            assert_eq!(all, ANSWER);
            assert!(took < Duration::from_secs(1));
            assert_eq!(r.dialled.lock().unwrap().len(), 2);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn stopped_while_trying() {
        let mut r = Rig::new(&[Computer::Away, Computer::Away, Computer::Works]);
        r.ask(1);
        tokio::time::sleep(Duration::from_millis(200)).await;
        let _ = r.todo.send(Do::Stop);
        tokio::time::sleep(Duration::from_secs(60)).await;
        assert!(r.asked.lock().unwrap().is_empty());
        r.ask(2);
        assert_eq!(r.answer(2).await.0, ANSWER);
    }
}
