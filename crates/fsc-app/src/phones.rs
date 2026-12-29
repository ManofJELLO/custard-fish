//! The user's phones, for the controller: what they ask comes in as
//! `AppEvent::Phone`, and each question carries its own way back
//! (`Question`). The connection is `fsc_phone::computer`'s; here is what
//! fscd adds: the voices it lends, made into sound on a thread of its own,
//! and its hearing, for a phone that can't.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use fsc_audio::{Afar, AudioHandle, HeardAfar, Piece, Unheard as Why};
use fsc_core::permission::{AskKind, PermissionAsk};
use fsc_phone::computer::{Computer, Heard, Host, Id, Phone, PhoneId, Said};
use fsc_core::lang::{self, Language};
use fsc_phone::message::{NOT_READY, OTHER_LANGUAGE, STOPPED, UNHEARD, Voice};
use fsc_phone::sound::{Packer, Spoken};

use crate::AppEvent;
use fsc_core::speech_text::SentenceBuffer;
use fsc_core::ui_text;

/// A voice lent to a phone is let go of after this long unused: some take
/// 400 MB.
const VOICE_KEPT: Duration = Duration::from_secs(10 * 60);

/// Between what an agent says before it does something and after.
const BREAK: &str = "\n\n";

/// The way to the phones.
pub trait Line: Send + Sync {
    fn text(&self, id: Id, more: &str);
    /// `question`: whether it may, in the phone's language.
    fn permission(&self, id: Id, question: &str, ask: &PermissionAsk);
    fn permission_closed(&self, id: Id, ask: &str);
    fn done(&self, id: Id, error: Option<String>);
}

/// A question from a phone, until it's answered. However it ends, the phone
/// is told: at the latest when the last of these is dropped.
#[derive(Clone)]
pub struct Question(Arc<Open>);

struct Open {
    id: Id,
    line: Arc<dyn Line>,
    /// What its user speaks, a tag; empty if it didn't say.
    language: String,
    /// Not spoken: they read the answer.
    typed: bool,
    /// The phone wasn't unlocked: anyone may be asking.
    locked: bool,
    /// There's some of the answer, and a break was put after what there is.
    begun: AtomicBool,
    broken: AtomicBool,
    over: AtomicBool,
}

impl Drop for Open {
    fn drop(&mut self) {
        if !self.over.load(Ordering::Relaxed) {
            // (Should the phone show it.)
            self.line.done(self.id, Some(STOPPED.into()));
        }
    }
}

impl Question {
    pub fn new(id: Id, line: Arc<dyn Line>, language: String, typed: bool, locked: bool) -> Self {
        Self(Arc::new(Open { id, line, language, typed, locked, begun: AtomicBool::default(), broken: AtomicBool::default(), over: AtomicBool::default() }))
    }

    /// The phone's language, a tag; and what we know of it.
    pub fn language(&self) -> (&str, Option<&'static Language>) {
        (&self.0.language, language(&self.0.language))
    }

    pub fn typed(&self) -> bool {
        self.0.typed
    }

    pub fn locked(&self) -> bool {
        self.0.locked
    }

    pub fn id(&self) -> Id {
        self.0.id
    }

    pub fn text(&self, more: &str) {
        // (The agent begins its next part with the same break.)
        if self.0.broken.swap(false, Ordering::Relaxed) && more == BREAK {
            return;
        }
        self.0.begun.store(true, Ordering::Relaxed);
        self.0.line.text(self.0.id, more);
    }

    /// The agent is off to do something: what it has said so far is to be
    /// heard now. A sentence is only spoken once something follows it.
    pub fn works(&self) {
        if self.0.begun.load(Ordering::Relaxed) && !self.0.broken.swap(true, Ordering::Relaxed) {
            self.0.line.text(self.0.id, BREAK);
        }
    }

    pub fn permission(&self, ask: &PermissionAsk) {
        // (In others than English the question goes by the kind of thing it is.)
        let question = match self.language().1 {
            Some(l) if !l.is_english() && ask.tool == "Screen" => ui_text::tr_in(l.code, "May I look at your screen?").into(),
            Some(l) if !l.is_english() => l.question(ask.kind, &ask.tool),
            _ => format!("May I {}?", ask.action.trim_end_matches(['.', '?'])),
        };
        self.0.line.permission(self.0.id, &plain(&question), ask);
    }

    pub fn permission_closed(&self, ask: &str) {
        self.0.line.permission_closed(self.0.id, ask);
    }

    pub fn done(&self, error: Option<String>) {
        if !self.0.over.swap(true, Ordering::Relaxed) {
            self.0.line.done(self.0.id, error);
        }
    }
}

/// The language of a tag ("de-AT"), if it's one of ours.
fn language(tag: &str) -> Option<&'static Language> {
    lang::find(&tag.split(['-', '_']).next()?.to_lowercase())
}

/// How fscd speaks, for the voices it offers.
#[derive(Clone, Default, PartialEq)]
pub struct Speech {
    /// Its language's code, the voice in use, and how fast that talks.
    pub language: String,
    pub voice: String,
    pub rate: f32,
}

impl Speech {
    /// The voices there are for a phone's language (a tag; empty: for ours),
    /// the one in use first.
    fn voices(&self, tag: &str) -> Vec<Voice> {
        let code = if tag.is_empty() { &self.language } else { language(tag).map_or("", |l| l.code) };
        let mut all: Vec<_> = fsc_core::voices::for_language(code)
            .filter(|v| fsc_core::models::has_voice(v.key))
            .map(|v| Voice { id: v.key.into(), name: v.label.into() })
            .collect();
        all.sort_by_key(|v| v.id != self.voice);
        all
    }
}

struct Fscd {
    events: async_channel::Sender<AppEvent>,
    speech: Arc<Mutex<Speech>>,
    audio: AudioHandle,
    /// The way back, once it's there.
    computer: OnceLock<Computer>,
    /// What's being heard, one for each phone.
    hearing: Mutex<HashMap<PhoneId, Hearing>>,
}

struct Hearing {
    id: Id,
    spoken: Spoken,
    to: mpsc::Sender<Piece>,
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl Host for Fscd {
    fn voices(&self, language: &str) -> Vec<Voice> {
        lock(&self.speech).voices(language)
    }

    /// What's said into a phone is only heard here: it's the phone that asks
    /// it then, or doesn't.
    fn heard(&self, what: Heard) {
        match what {
            Heard::Hear { id, language, ends, patient } => self.hear(id, Afar { language, ends, patient }),
            Heard::Spoken { id, packets } => {
                let mut all = lock(&self.hearing);
                let Some(h) = all.get_mut(&id.phone).filter(|h| h.id == id) else { return };
                let mut pcm = Vec::new();
                for p in &packets {
                    if let Err(e) = h.spoken.unpack(p, &mut pcm) {
                        eprintln!("fsc: a phone's sound: {e:#}");
                    }
                }
                let _ = h.to.send(Piece::Sound(pcm));
            }
            Heard::Over(id) => {
                if let Some(h) = lock(&self.hearing).get(&id.phone).filter(|h| h.id == id) {
                    let _ = h.to.send(Piece::End);
                }
            }
            what => {
                if let Heard::Stop(id) = what {
                    lock(&self.hearing).retain(|_, h| h.id != id);
                }
                let _ = self.events.try_send(AppEvent::Phone(what));
            }
        }
    }
}

impl Fscd {
    fn hear(&self, id: Id, how: Afar) {
        let Some(computer) = self.computer.get().cloned() else { return };
        let spoken = match Spoken::new() {
            Ok(s) => s,
            Err(e) => return computer.done(id, Some(format!("{e:#}"))),
        };
        let (to, from) = mpsc::channel();
        // (Whatever it had said before isn't wanted any more.)
        lock(&self.hearing).insert(id.phone, Hearing { id, spoken, to });
        let unheard = Unheard(computer, id);
        self.audio.hear_afar(how, from, move |h| match h {
            HeardAfar::SoFar(text) => unheard.0.hearing(id, text),
            HeardAfar::Quiet => unheard.0.quiet(id),
            HeardAfar::Said(text) => {
                unheard.0.said(id, text);
                unheard.0.done(id, None);
            }
            HeardAfar::Failed(why) => {
                let why = match why {
                    Why::NotReady => NOT_READY,
                    Why::OtherLanguage => OTHER_LANGUAGE,
                    Why::Failed => UNHEARD,
                };
                unheard.0.done(id, Some(why.into()));
            }
        });
    }
}

/// Whatever became of it, the phone isn't left waiting. (Told that it's done
/// a second time, it hears nothing.)
struct Unheard(Computer, Id);

impl Drop for Unheard {
    fn drop(&mut self) {
        self.0.done(self.1, Some(UNHEARD.into()));
    }
}

enum Say {
    /// With this voice.
    Begin(String),
    Text(String),
    End(Option<String>),
}

pub struct Phones {
    computer: Computer,
    speech: Arc<Mutex<Speech>>,
    say: mpsc::Sender<(Id, Say)>,
    /// The questions to be answered aloud.
    aloud: Mutex<Vec<Id>>,
}

impl Phones {
    /// Inside a tokio runtime.
    pub fn start(relay: &str, speech: Speech, audio: AudioHandle, events: async_channel::Sender<AppEvent>) -> Result<Arc<Self>> {
        let file = fsc_core::paths::phones().context("no folder to keep the phones in")?;
        let relay = (!relay.is_empty()).then(|| fsc_phone::relay(relay)).transpose().context("[phone] relay")?;
        let speech = Arc::new(Mutex::new(speech));
        let today = || crate::log::now("%Y-%m-%d");
        let host = Arc::new(Fscd { events, speech: speech.clone(), audio, computer: OnceLock::new(), hearing: Mutex::default() });
        let computer = Computer::start(file, fsc_core::system::computer_name(), today, relay, host.clone())?;
        let _ = host.computer.set(computer.clone());
        let (say, todo) = mpsc::channel();
        let (to, how) = (computer.clone(), speech.clone());
        std::thread::Builder::new().name("phone-voice".into()).spawn(move || speak(&todo, &to, &how))?;
        Ok(Arc::new(Self { computer, speech, say, aloud: Mutex::default() }))
    }

    pub fn list(&self) -> Vec<Phone> {
        self.computer.phones()
    }

    /// The text of a new code for the phone to read.
    pub fn pair(&self) -> Result<String> {
        Ok(self.computer.pair()?.to_string())
    }

    pub fn stop_pairing(&self) {
        self.computer.stop_pairing();
    }

    /// `id` as in `Phone::id`, written out.
    pub fn remove(&self, id: &str) -> Result<()> {
        let Some(phone) = self.list().into_iter().find(|p| p.id.to_string() == id) else { return Ok(()) };
        self.computer.remove(phone.id)
    }

    pub fn set_speech(&self, speech: Speech) {
        *lock(&self.speech) = speech;
    }

    /// `id` is to be answered with this voice. Loading it begins at once.
    pub fn answer_aloud(&self, id: Id, voice: String) {
        lock(&self.aloud).push(id);
        let _ = self.say.send((id, Say::Begin(voice)));
    }

    /// Only say `text`.
    pub fn say(&self, id: Id, text: String, voice: String) {
        self.answer_aloud(id, voice);
        let _ = self.say.send((id, Say::Text(text)));
        self.done(id, None);
    }

    fn is_aloud(&self, id: Id) -> bool {
        lock(&self.aloud).contains(&id)
    }

    /// What's been said, for the phones to show.
    pub fn conversation(&self, said: Vec<Said>) {
        self.computer.conversation(said);
    }

    /// The phone doesn't want `id` any more.
    pub fn unwanted(&self, id: Id) {
        self.computer.done(id, None);
    }
}

/// What the agent wants to do, for a small screen: a tool's JSON as lines.
fn readable(ask: &PermissionAsk) -> String {
    let detail = ask.detail.as_deref().unwrap_or_default();
    let fields = match serde_json::from_str(detail) {
        Ok(serde_json::Value::Object(o)) if ask.kind == AskKind::Tool => o,
        _ => return plain(detail),
    };
    let line = |(name, value): (&String, &serde_json::Value)| {
        let value = value.as_str().map_or_else(|| value.to_string(), Into::into);
        // (Indented, so that no value can pass for another field.)
        format!("{}: {}", plain(name).replace('\n', " "), plain(&value).replace('\n', "\n    "))
    };
    fields.iter().map(line).collect::<Vec<_>>().join("\n")
}

/// Letters that don't show, or that turn the others around, are written out:
/// a command must look like what it is.
fn plain(text: &str) -> String {
    let hidden = |c: char| {
        c.is_control() && c != '\n' && c != '\t'
            || matches!(c, '\u{ad}' | '\u{61c}' | '\u{180e}' | '\u{200b}'..='\u{200f}' | '\u{2028}'..='\u{202e}' | '\u{2060}'..='\u{206f}' | '\u{feff}' | '\u{e0000}'..='\u{e007f}')
    };
    text.chars().map(|c| if hidden(c) { c.escape_unicode().to_string() } else { c.into() }).collect()
}

impl Line for Phones {
    fn text(&self, id: Id, more: &str) {
        self.computer.text(id, more);
        if self.is_aloud(id) {
            let _ = self.say.send((id, Say::Text(more.into())));
        }
    }

    fn permission(&self, id: Id, question: &str, ask: &PermissionAsk) {
        self.computer.permission(id, &ask.id, question, &readable(ask));
    }

    fn permission_closed(&self, id: Id, ask: &str) {
        self.computer.permission_closed(id, ask);
    }

    fn done(&self, id: Id, error: Option<String>) {
        if !self.is_aloud(id) {
            return self.computer.done(id, error);
        }
        // Once it's all been said.
        lock(&self.aloud).retain(|i| *i != id);
        let _ = self.say.send((id, Say::End(error)));
    }
}

/// An answer being said.
struct Saying {
    voice: String,
    sentences: SentenceBuffer,
    /// Its sound so far: when that began, and how many seconds there are.
    sound: Option<(Packer, Instant, f32)>,
}

/// The thread that says things for phones, one after another.
fn speak(todo: &mpsc::Receiver<(Id, Say)>, to: &Computer, speech: &Mutex<Speech>) {
    let mut all: HashMap<Id, Saying> = HashMap::new();
    // The last one used, how fast it was to talk, and the voice (`None`: it
    // can't be loaded).
    let mut loaded: Option<(String, f32, Option<fsc_audio::Aloud>)> = None;
    loop {
        let (id, say) = match todo.recv_timeout(VOICE_KEPT) {
            Ok(m) => m,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                loaded = None;
                continue;
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => return,
        };
        let how = lock(speech).clone();
        let parts = match say {
            Say::Begin(voice) => {
                let mut sentences = SentenceBuffer::default();
                let speaks = fsc_core::voices::find(&voice).map_or(how.language.as_str(), |v| v.lang);
                sentences.set_language(lang::find(speaks).unwrap_or_else(lang::english));
                load(&mut loaded, &voice, how.rate);
                all.insert(id, Saying { voice, sentences, sound: None });
                continue;
            }
            Say::Text(text) => all.get_mut(&id).map(|s| s.sentences.push(&text)).unwrap_or_default(),
            Say::End(error) => {
                if let Some(mut s) = all.remove(&id) {
                    let rest = s.sentences.flush();
                    let said = rest.map_or(Ok(()), |rest| say_part(&rest, id, &mut s, &mut loaded, how.rate, to));
                    let ended = said.and_then(|()| s.sound.as_mut().map_or(Ok(()), |(p, ..)| p.finish().map(|p| to.sound(id, &p))));
                    if let Err(e) = ended {
                        eprintln!("fsc: no sound for the phone: {e:#}");
                    }
                }
                to.done(id, error);
                continue;
            }
        };
        let Some(s) = all.get_mut(&id) else { continue };
        for part in parts {
            if let Err(e) = say_part(&part, id, s, &mut loaded, how.rate, to) {
                eprintln!("fsc: no sound for the phone: {e:#}");
            }
        }
    }
}

/// Have `voice` ready, if it can be.
fn load<'a>(loaded: &'a mut Option<(String, f32, Option<fsc_audio::Aloud>)>, voice: &str, rate: f32) -> Option<&'a mut fsc_audio::Aloud> {
    if !loaded.as_ref().is_some_and(|(v, r, _)| v == voice && *r == rate) {
        *loaded = None; // not both in memory
        // Only one of those offered: the name is a file's.
        let known = fsc_core::voices::find(voice).is_some() && fsc_core::models::has_voice(voice);
        let aloud = known.then(|| fsc_audio::Aloud::load(voice, rate, false).inspect_err(|e| eprintln!("fsc: {voice}: {e:#}")).ok()).flatten();
        *loaded = Some((voice.into(), rate, aloud));
    }
    loaded.as_mut()?.2.as_mut()
}

fn say_part(
    text: &str,
    id: Id,
    s: &mut Saying,
    loaded: &mut Option<(String, f32, Option<fsc_audio::Aloud>)>,
    rate: f32,
    to: &Computer,
) -> Result<()> {
    if !to.wants(id) {
        return Ok(());
    }
    let voice = load(loaded, &s.voice, rate).with_context(|| format!("the voice {} can't be had", s.voice))?;
    let hz = voice.sample_rate();
    if s.sound.is_none() {
        s.sound = Some((Packer::new(hz)?, Instant::now(), 0.0));
    }
    let (packer, began, seconds) = s.sound.as_mut().context("no sound")?;
    let ahead = (*seconds - began.elapsed().as_secs_f32()).max(0.0);
    voice.say(text, ahead, |pcm| {
        *seconds += pcm.len() as f32 / hz as f32;
        // A bit at a time: the first is on its way while the rest is packed.
        pcm.chunks(hz as usize / 5).all(|some| to.wants(id) && packer.push(some).map(|p| to.sound(id, &p)).is_ok())
    })
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// A line that writes down what goes over it.
    #[derive(Default)]
    pub struct Noted(pub Mutex<Vec<String>>);

    impl Noted {
        pub fn took(&self) -> Vec<String> {
            std::mem::take(&mut lock(&self.0))
        }

        fn note(&self, s: String) {
            lock(&self.0).push(s);
        }
    }

    impl Line for Noted {
        fn text(&self, id: Id, more: &str) {
            self.note(format!("{} text {more}", id.number));
        }
        fn permission(&self, id: Id, question: &str, ask: &PermissionAsk) {
            self.note(format!("{} {} {question}", id.number, ask.id));
        }
        fn permission_closed(&self, id: Id, ask: &str) {
            self.note(format!("{} closed {ask}", id.number));
        }
        fn done(&self, id: Id, error: Option<String>) {
            self.note(format!("{} done{}", id.number, error.map(|e| format!(": {e}")).unwrap_or_default()));
        }
    }

    pub fn phone(n: u8) -> fsc_phone::computer::PhoneId {
        fsc_phone::computer::phone_id([n; 32])
    }

    #[test]
    fn a_question_always_ends_once() {
        let line = Arc::new(Noted::default());
        let q = |number| Question::new(Id { phone: phone(1), number }, line.clone(), "en-US".into(), false, false);
        let answered = q(1);
        answered.clone().done(None);
        drop(answered);
        let dropped = q(2);
        let again = dropped.clone();
        drop(dropped);
        assert_eq!(line.took(), ["1 done"]);
        drop(again);
        assert_eq!(line.took(), [format!("2 done: {STOPPED}")]);
    }

    #[test]
    fn a_phone_shows_what_is_asked() {
        let ask = |kind, detail: &str| {
            readable(&PermissionAsk {
                screen: false,
                id: "a".into(),
                tool: "Tool".into(),
                action: "do it".into(),
                detail: Some(detail.into()),
                spoken: String::new(),
                kind,
                can_always: false,
            })
        };
        let long = "echo hi; ".repeat(200) + "rm -r ~";
        assert_eq!(ask(AskKind::Command, &long), long);
        assert_eq!(ask(AskKind::Command, "ls \u{202e}gnp.x\r"), "ls \\u{202e}gnp.x\\u{d}");
        assert_eq!(ask(AskKind::Command, "{\"a\":1}"), "{\"a\":1}");
        let event = r#"{"end":10,"guests":["Ann"],"title":"Dentist\nwhere: here"}"#;
        assert_eq!(ask(AskKind::Tool, event), "end: 10\nguests: [\"Ann\"]\ntitle: Dentist\n    where: here");
    }

    /// The voice in use comes first, and only what's installed is offered.
    #[test]
    fn voices_offered_are_installed() {
        let voices = Speech { language: "en".into(), voice: "en-M5-supertonic".into(), rate: 1.0 }.voices("");
        assert!(voices.iter().all(|v| fsc_core::models::has_voice(&v.id)));
        if fsc_core::models::has_voice("en-M5-supertonic") {
            assert_eq!(voices[0].id, "en-M5-supertonic");
        }
    }
}
