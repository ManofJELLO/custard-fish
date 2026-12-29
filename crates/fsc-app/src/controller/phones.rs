//! What the user asks on a phone (`crate::phones`). It's part of the same
//! conversation, shown here as it goes, but nothing here is spoken, opened
//! or stopped for it, and its permission questions go to the phone.
//!
//! A phone asks early, before it's certain that its user has finished. Until
//! it says so (`Stands`) the agent may only think, and nothing shows here;
//! dropped, it leaves no trace but in the agent's own memory of the session.
//!
//! Asked while the phone is locked, it may be anybody's: the agent then asks
//! before it changes anything, whatever its mode, and to say yes the phone
//! has to be unlocked.

use super::*;
use crate::phones::Speech;
use crate::settings::PHONE_PAGE;
use fsc_phone::computer::{CODE_LASTS, Heard, PhoneId, Said};

/// An early question is given up after this long: the phone is certain, or
/// has dropped it, within a few seconds, unless it's gone.
const SURE_WITHIN: Duration = Duration::from_secs(60);

/// Before a question asked on a phone, in the conversation.
const PHONE_MARK: &str = "󰄜";

/// The "Phone" page of the settings window.
#[derive(Default)]
pub(super) struct Page {
    /// The code to read, as a picture (a data URL). Which of them it is.
    code: String,
    nth: u64,
    /// What to say in its place.
    said: String,
    /// The phone chosen in the list.
    chosen: Option<PhoneId>,
}

#[cfg(test)]
impl Page {
    pub(super) fn show_code(&mut self, code: &str) {
        self.code = code.into();
    }
}

impl Controller {
    /// Let phones in, if there are any. Without them nothing listens.
    pub fn start_phones(&mut self) {
        match Phones::start(&self.cfg.phone.relay, self.speech(), self.audio.clone(), self.events.clone()) {
            Ok(p) => {
                self.line = Some(p.clone());
                self.phones = Some(p);
            }
            Err(e) => eprintln!("fsc: no phones: {e:#}"),
        }
    }

    fn speech(&self) -> Speech {
        Speech { language: self.st.spoken.code.into(), voice: self.st.voice_name.clone(), rate: self.cfg.voice.speech_rate }
    }

    /// The voice, its language or its speed may have changed.
    /// So may the conversation.
    pub(super) fn tell_phones(&mut self) {
        let Some(p) = &self.phones else { return };
        p.set_speech(self.speech());
        let now = self.history.changes();
        if std::mem::replace(&mut self.st.told_phones, now) != now {
            p.conversation(self.said());
        }
    }

    /// The conversation, as a phone shows it.
    pub(super) fn said(&self) -> Vec<Said> {
        let said = |(group, question, answer)| Said { key: group, from: self.st.from_phones.get(&group).copied(), question, answer };
        self.history.exchanges().into_iter().map(said).collect()
    }

    // --- pairing ----------------------------------------------------------

    /// "Connect a phone…": show a code for it to read.
    pub(super) fn connect_phone(&mut self) -> Reply {
        let Some(phones) = self.phones.clone() else {
            return Reply::err("phones can't be connected: see the log (fsc log)");
        };
        let code = match phones.pair() {
            Ok(c) => c,
            Err(e) => return Reply::err(format!("{e:#}")),
        };
        // The next session is ready for what's asked early.
        AgentHandle::expect_early(true);
        let page = &mut self.st.phone_page;
        page.code = picture(&code).unwrap_or_default();
        page.said.clear();
        page.nth += 1;
        let nth = page.nth;
        self.timer(CODE_LASTS, Timer::PhoneCode(nth));
        if !self.headless()
            && let Err(e) = self.show_own_settings(Some(PHONE_PAGE))
        {
            eprintln!("fsc: {e:#}");
        }
        Reply::state(code)
    }

    /// The code is no use any more: used, too old, or not looked at.
    pub(super) fn drop_code(&mut self, nth: Option<u64>, said: &str) {
        let page = &mut self.st.phone_page;
        if page.code.is_empty() || nth.is_some_and(|n| n != page.nth) {
            return;
        }
        page.code.clear();
        page.said = said.into();
        if let Some(p) = &self.phones {
            p.stop_pairing();
        }
        self.push_settings();
    }

    pub(super) fn phones_shown(&self) -> crate::settings::PhonesShown {
        let page = &self.st.phone_page;
        let list = self.phones.as_ref().map(|p| p.list()).unwrap_or_default();
        let chosen = page.chosen.and_then(|id| list.iter().position(|p| p.id == id));
        let list = list.into_iter().map(|p| (p.id.to_string(), p.name, p.added)).collect();
        crate::settings::PhonesShown { list, chosen, code: page.code.clone(), said: page.said.clone() }
    }

    pub(super) fn choose_phone(&mut self, id: &str) {
        self.st.phone_page.chosen = self.phones.as_ref().and_then(|p| p.list().into_iter().find(|p| p.id.to_string() == id)).map(|p| p.id);
    }

    /// Whatever it asked ends too. No other is chosen in its place: a second
    /// click would remove that.
    pub(super) fn remove_phone(&mut self, id: &str) -> Result<(), String> {
        let Some(phones) = self.phones.clone() else { return Ok(()) };
        if let Some(p) = phones.list().into_iter().find(|p| p.id.to_string() == id) {
            self.stop_phone(p.id);
            eprintln!("fsc: removed the phone {}", p.name);
        }
        self.st.phone_page.chosen = None;
        phones.remove(id).map_err(|e| format!("{e:#}"))
    }

    // --- questions --------------------------------------------------------

    pub(super) fn phone_event(&mut self, h: Heard) {
        match h {
            Heard::Paired(p) => {
                eprintln!("fsc: paired with {}", p.name);
                // (The code is used up already.)
                let page = &mut self.st.phone_page;
                page.code.clear();
                page.said = fill("{name} is connected.", &[("name", &p.name)]);
                notify(&page.said);
                self.push_settings();
            }
            Heard::Ask { id, text, language, voice, early, typed, unlocked } => {
                if let (Some(p), Some(voice)) = (&self.phones, voice) {
                    p.answer_aloud(id, voice);
                }
                let Some(line) = self.line.clone() else { return };
                self.phone_ask(Question::new(id, line, language, typed, !unlocked), &text, early);
            }
            Heard::Say { id, text, voice } => {
                if let Some(p) = &self.phones {
                    p.say(id, text, voice);
                }
            }
            // (Heard in `crate::phones`, without this.)
            Heard::Hear { .. } | Heard::Spoken { .. } | Heard::Over(_) => {}
            Heard::Stands(id) => self.phone_stands(id),
            Heard::Stop(id) => self.phone_stops(id),
            Heard::New => {
                eprintln!("fsc: a new conversation, asked for on a phone");
                self.new_conversation();
            }
            Heard::Answer { phone, ask, allow } => {
                // Only what that phone was asked, and never "always".
                if self.st.asks.iter().any(|a| a.ask.id == ask && a.phone.as_ref().is_some_and(|q| q.id().phone == phone)) {
                    eprintln!("fsc: answered on the phone");
                    self.answer_ask(&ask, if allow { Answer::Once } else { Answer::Deny });
                }
            }
        }
        self.refresh();
    }

    /// For the agent, with a question asked on a phone: the time, and that
    /// its user isn't here.
    pub(super) fn phone_note(&self, question: &str, phone: &Question) -> String {
        // One of the agent's commands. Not from a locked phone: it may be one
        // of the user's own, which can allow itself things.
        if question.starts_with('/') && !phone.locked() {
            return String::new();
        }
        let typed = phone.typed();
        // The agent was told what's spoken at this computer.
        let speaks = match phone.language() {
            ("", _) => String::new(),
            (_, Some(l)) if l.code == self.st.spoken.code && self.st.spoken.whisper == l.code => String::new(),
            (_, Some(l)) => format!(" They speak {} there: reply in {} unless they ask for another language.", l.name, l.name),
            (_, None) => " Reply in the language they ask in.".into(),
        };
        format!(
            "(It's {}. The user {} from their phone and {} the answer there: they may not be at this computer, \
             nor see its screen.{speaks})\n\n",
            (self.now)(),
            if typed { "types this" } else { "asks this" },
            if typed { "reads" } else { "hears" },
        )
    }

    fn phone_ask(&mut self, phone: Question, text: &str, early: bool) {
        let id = phone.id();
        let text = text.trim().to_string();
        if text.is_empty() {
            return phone.done(None);
        }
        // Whatever it still had going was given up for this.
        self.stop_phone(id.phone);
        if self.st.quitting {
            return;
        }
        if early {
            self.timer(SURE_WITHIN, Timer::PhoneSure(id));
        }
        let w = Waiting { text, voice: true, speak: false, cut: None, image: None, group: 0, note: None, in_turn: None, phone: Some(phone), early };
        self.take_from_phone(w);
    }

    /// Ask it now if the agent is free; else, once it's certain, beside what
    /// the agent does, or after that.
    fn take_from_phone(&mut self, mut w: Waiting) {
        let free = !self.st.claude.busy() && self.st.asks.is_empty();
        if !w.early {
            self.show_from_phone(&mut w);
        }
        if free {
            return self.send(w, false);
        }
        if !w.early {
            if !self.st.stopping && self.aside_free() {
                return self.start_aside(w);
            }
            w.note = self.history.append_to_group(w.group, Kind::Note, &format!("— {}", tr("WAITING ITS TURN")));
        }
        self.st.waiting.push_back(w);
    }

    fn show_from_phone(&mut self, w: &mut Waiting) {
        w.group = self.history.new_group();
        self.came_from(w.group, w.phone.as_ref());
        self.history.push(w.group, Kind::Prompt, &format!("{PHONE_MARK} {}", w.text));
        self.effects.push(Effect::HistoryShown(true));
    }

    /// The question in `group` is this phone's, which knows it by its number.
    fn came_from(&mut self, group: u64, q: Option<&Question>) {
        // (Of what's shown: older ones were trimmed away.)
        let shown: Vec<u64> = self.history.groups().collect();
        self.st.from_phones.retain(|g, _| shown.contains(g));
        self.st.from_phones.extend(q.map(|q| (group, q.id())));
    }

    /// Send the next question from a phone that's waiting, if the agent is
    /// free: it doesn't matter to it who speaks or listens here. Whether one
    /// was sent.
    pub(super) fn send_phones(&mut self) -> bool {
        let st = &self.st;
        if st.claude.busy() || !st.asks.is_empty() || st.quitting {
            return false;
        }
        let its_turn = |w: &Waiting| w.phone.is_some() && w.in_turn.is_none_or(|last| !st.asides.iter().any(|a| a.runs() && a.id() <= last));
        let Some(w) = st.waiting.iter().position(its_turn).and_then(|i| self.st.waiting.remove(i)) else { return false };
        self.send(w, false);
        true
    }

    /// The question was all of it.
    fn phone_stands(&mut self, id: Id) {
        let is = |q: &Option<Question>| q.as_ref().is_some_and(|q| q.id() == id);
        if let Some(i) = self.st.waiting.iter().position(|w| w.early && is(&w.phone)) {
            let Some(mut w) = self.st.waiting.remove(i) else { return };
            w.early = false;
            return self.take_from_phone(w);
        }
        let mut done = None;
        // (Answered already, the agent is at another one, which this says
        // nothing about.)
        let cur = if self.st.current.as_ref().is_some_and(|c| c.early && is(&c.phone)) {
            self.claude.stands();
            self.st.current.take()
        } else {
            self.st.unsure.take_if(|(c, _)| is(&c.phone)).map(|(c, error)| {
                done = Some(error);
                c
            })
        };
        let Some(mut cur) = cur else { return };
        cur.early = false;
        cur.group = self.history.new_group();
        self.came_from(cur.group, cur.phone.as_ref());
        self.history.push(cur.group, Kind::Prompt, &format!("{PHONE_MARK} {}", cur.question));
        cur.reply = self.new_reply(cur.group);
        cur.stale = true;
        // (Answered already, with another question under way since: that's
        // the last one recorded, and stays it.)
        let Some(error) = done else {
            self.st.unrecorded = false;
            self.record_question(&cur.question, true);
            self.st.current = Some(cur);
            self.show_current();
            return self.scroll_to_end(false);
        };
        let text = cur.text.trim().to_string();
        self.history.set_text(cur.reply, &text);
        self.history.set_visible(cur.reply, !text.is_empty());
        self.history.update(cur.reply, |b| b.finished = true);
        if let Some(e) = &error {
            self.history.append_to_group(cur.group, Kind::Error, &format!("! {e}"));
        } else if text.is_empty() {
            self.history.append_to_group(cur.group, Kind::Note, &format!("— {}", tr("NO REPLY")));
        }
        self.record_aside(&cur.question, true, &text, error.map(|e| format!("! {e}")));
        if !text.is_empty() {
            self.st.last_told = Some(cur.reply);
            self.remember(&cur.question, &text);
        }
        self.scroll_to_end(false);
    }

    /// The user went on talking, or pressed stop.
    fn phone_stops(&mut self, id: Id) {
        let is = |q: &Option<Question>| q.as_ref().is_some_and(|q| q.id() == id);
        if let Some(p) = &self.phones {
            p.unwanted(id);
        }
        self.st.unsure.take_if(|(c, _)| is(&c.phone));
        for w in std::mem::take(&mut self.st.waiting) {
            if !is(&w.phone) {
                self.st.waiting.push_back(w);
            } else if let Some(note) = w.note {
                self.history.set_text(note, &format!("— {}", tr("NOT ASKED")));
            }
        }
        for a in self.st.asides.iter_mut().filter(|a| is(&a.w.phone)) {
            a.stop();
        }
        // (Not a word of what's being said here is this one's.)
        if self.st.current.as_ref().is_some_and(|c| is(&c.phone)) && !self.st.stopping {
            self.st.stopping = true;
            self.claude.interrupt();
        }
    }

    /// Stop everything this phone asked.
    fn stop_phone(&mut self, phone: PhoneId) {
        let st = &self.st;
        let asked = st.current.iter().chain(st.unsure.iter().map(|(c, _)| c)).filter_map(|c| c.phone.as_ref());
        let waits = st.waiting.iter().filter_map(|w| w.phone.as_ref());
        let beside = st.asides.iter().filter(|a| a.runs()).filter_map(|a| a.w.phone.as_ref());
        let all: Vec<Id> = asked.chain(waits).chain(beside).map(Question::id).filter(|id| id.phone == phone).collect();
        for id in all {
            self.phone_stops(id);
        }
    }

    /// Long after it was asked early, `id` may still be: the phone is gone.
    pub(super) fn phone_unsure(&mut self, id: Id) {
        let is = |c: &Exchange| c.early && c.phone.as_ref().is_some_and(|q| q.id() == id);
        let waits = self.st.waiting.iter().any(|w| w.early && w.phone.as_ref().is_some_and(|q| q.id() == id));
        if waits || self.st.current.iter().chain(self.st.unsure.iter().map(|(c, _)| c)).any(is) {
            eprintln!("fsc: the phone never said whether that was all of its question");
            self.phone_stops(id);
        }
    }

    // --- permission -------------------------------------------------------

    /// The question from a phone that the agent's `ask` belongs to.
    pub(super) fn phone_asked(&self, ask: &str) -> Option<Question> {
        match self.aside_of(ask) {
            Some(n) => self.st.asides.iter().find(|a| a.id() == n).and_then(|a| a.w.phone.clone()),
            None => self.st.current.as_ref().and_then(|c| c.phone.clone()),
        }
    }

    /// The agent is at something asked on a phone.
    pub(super) fn for_phone(&self) -> bool {
        self.st.claude.busy() && !self.st.stopping && self.st.current.as_ref().is_some_and(|c| c.phone.is_some())
    }

    /// Something asked on a locked phone is being answered.
    pub(super) fn for_locked_phone(&self) -> bool {
        let beside = self.st.asides.iter().filter(|a| a.runs()).filter_map(|a| a.w.phone.as_ref());
        self.st.current.iter().filter_map(|c| c.phone.as_ref()).chain(beside).any(Question::locked)
    }

    /// Nobody answered on the phone: that's a no, or the agent would wait
    /// for good.
    pub(super) fn phone_silent(&mut self, card: u64) {
        if let Some(id) = self.st.asks.iter().find(|a| a.card == card).map(|a| a.ask.id.clone()) {
            self.answer_ask_noted(&id, Answer::Deny, &format!("— {}", tr("NOT ANSWERED")));
        }
    }
}

/// `code` as a QR code: a PNG with a pixel for each square, in a data URL.
fn picture(code: &str) -> Option<String> {
    use qrcodegen::{QrCode, QrCodeEcc};
    /// White around it: scanners need that.
    const EDGE: i32 = 4;
    let qr = QrCode::encode_text(code, QrCodeEcc::Medium).ok()?;
    let side = (qr.size() + 2 * EDGE) as u32;
    let mut map = tiny_skia::Pixmap::new(side, side)?;
    let (black, white) = (tiny_skia::ColorU8::from_rgba(0, 0, 0, 255).premultiply(), tiny_skia::ColorU8::from_rgba(255, 255, 255, 255).premultiply());
    for (i, p) in map.pixels_mut().iter_mut().enumerate() {
        let (x, y) = (i as i32 % side as i32 - EDGE, i as i32 / side as i32 - EDGE);
        *p = if qr.get_module(x, y) { black } else { white };
    }
    Some(format!("data:image/png;base64,{}", fsc_core::agent::base64(&map.encode_png().ok()?)))
}
