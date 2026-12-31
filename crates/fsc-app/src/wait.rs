//! Where the wait for an answer went: the agent thinking, its tools (mostly
//! looking things up), the user being asked for permission, or fscd hearing
//! the question and making the speech. Logged once per question, so a slow
//! answer can be told from a slow app. No events are known here: the
//! controller says what happened and when.

use std::time::{Duration, Instant};

use fsc_core::timings::{Step, took};

/// How many tools the line names.
const NAMED: usize = 8;

/// Who was being waited for.
#[derive(Clone, Copy)]
enum On {
    Agent,
    Tools,
    User,
    Fsc,
}

type Spent = [Duration; 4];

struct Running {
    id: String,
    kind: String,
    since: Instant,
    /// How long the user was asked for permission meanwhile.
    asked: Duration,
    /// Other tools ran just then, so there's no telling which it was for; or
    /// it was refused.
    unsure: bool,
}

/// A tool that ended.
struct Ran {
    kind: String,
    took: Duration,
    /// Less what it waited for permission, if that's known.
    worked: Option<Duration>,
}

pub struct Wait {
    /// When `spent` was last brought up to date.
    mark: Instant,
    spent: Spent,
    running: Vec<Running>,
    ran: Vec<Ran>,
    asking: bool,
    /// The wait up to the answer's first words. Words before a tool ("Let me
    /// look that up") aren't the answer: the next tool takes this back.
    began: Option<Spent>,
    /// The answer's first words went to the voice, and aren't heard yet.
    saying: Option<Instant>,
    over: bool,
    /// Something has been said aloud since the question.
    pub said: bool,
    /// It's been long enough to say that it's being looked up.
    pub due: bool,
}

impl Wait {
    /// The question was sent at `now`, having ended at `ended` (a spoken one
    /// is transcribed in between).
    pub fn new(ended: Instant, now: Instant) -> Self {
        let mut spent = Spent::default();
        spent[On::Fsc as usize] = now.saturating_duration_since(ended);
        Self { mark: now, spent, running: Vec::new(), ran: Vec::new(), asking: false, began: None, saying: None, over: false, said: false, due: false }
    }

    fn lap(&mut self, now: Instant) {
        let on = if self.asking {
            On::User
        } else if self.running.is_empty() {
            On::Agent
        } else {
            On::Tools
        };
        let since = now.saturating_duration_since(self.mark);
        self.spent[on as usize] += since;
        self.mark = now;
        if self.asking && !since.is_zero() {
            let several = self.running.len() > 1;
            for r in &mut self.running {
                r.asked += since;
                r.unsure |= several;
            }
        }
    }

    pub fn tool_runs(&mut self, id: String, kind: String, now: Instant) {
        if let Some(r) = self.running.iter_mut().find(|r| r.id == id) {
            r.kind = kind;
            return;
        }
        self.lap(now);
        self.running.push(Running { id, kind, since: now, asked: Duration::ZERO, unsure: false });
        self.began = None;
        self.saying = None;
    }

    pub fn tool_ends(&mut self, id: &str, now: Instant) {
        let Some(i) = self.running.iter().position(|r| r.id == id) else { return };
        self.lap(now);
        let r = self.running.remove(i);
        let took = now.saturating_duration_since(r.since);
        self.ran.push(Ran { kind: r.kind, took, worked: (!r.unsure).then(|| took.saturating_sub(r.asked)) });
    }

    /// A permission question is open, or none is any more.
    pub fn asks(&mut self, asking: bool, now: Instant) {
        self.lap(now);
        self.asking = asking;
    }

    /// The user said no: what was asked about ends without having run.
    pub fn refused(&mut self) {
        self.running.iter_mut().for_each(|r| r.unsure = true);
    }

    /// The answer's first words: shown, or with `to_voice` given to the
    /// voice, which `speaks` later.
    pub fn answers(&mut self, to_voice: bool, now: Instant) {
        if self.began.is_none() {
            self.lap(now);
            self.began = Some(self.spent);
            self.saying = to_voice.then_some(now);
        }
    }

    pub fn speaks(&mut self, now: Instant) {
        if let (Some(since), Some(began)) = (self.saying.take(), self.began.as_mut()) {
            began[On::Fsc as usize] += now.saturating_duration_since(since);
        }
    }

    /// Nothing more will be heard of it.
    pub fn silenced(&mut self) {
        self.saying = None;
    }

    pub fn ends(&mut self, now: Instant) {
        self.lap(now);
        self.over = true;
    }

    /// The turn is over and its first words, if spoken, were heard.
    pub fn known(&self) -> bool {
        self.over && self.saying.is_none()
    }

    /// Keep the times of an answer, for the performance report.
    pub fn time(&self) {
        self.times().into_iter().for_each(|(step, d)| took(step, d));
    }

    fn times(&self) -> Vec<(Step, Duration)> {
        let Some(spent) = self.began else { return Vec::new() };
        let parts = [(On::Agent, Step::AnswerAi), (On::Tools, Step::AnswerTools), (On::User, Step::AnswerPermission), (On::Fsc, Step::AnswerFsc)];
        // Only where there were tools, or permission was asked.
        let parts = parts.into_iter().map(|(on, step)| (step, spent[on as usize])).filter(|(_, d)| !d.is_zero());
        let tools = self.ran.iter().filter_map(|r| Some((Step::of_tool(&r.kind), r.worked?)));
        [(Step::AnswerAll, spent.iter().sum())].into_iter().chain(parts).chain(tools).collect()
    }

    /// For the log. Anything that isn't a number comes after a semicolon:
    /// `fsc report` leaves that out.
    pub fn line(&self, agent: &str) -> String {
        let spent = self.began.unwrap_or(self.spent);
        let s = |d: Duration| format!("{:.1}s", d.as_secs_f32());
        let mut line = format!(
            "{} {}: {agent} {}",
            if self.began.is_some() { "answered after" } else { "no answer in" },
            s(spent.iter().sum()),
            s(spent[On::Agent as usize])
        );
        for (on, what) in [(On::Tools, "its tools"), (On::User, "your permission"), (On::Fsc, "fsc")] {
            if spent[on as usize] >= Duration::from_millis(50) {
                line.push_str(&format!(", {what} {}", s(spent[on as usize])));
            }
        }
        if !self.ran.is_empty() {
            let named: Vec<_> = self.ran.iter().take(NAMED).map(|r| format!("{} {}", r.kind, s(r.took))).collect();
            line.push_str(&format!("; {}", named.join(", ")));
            if self.ran.len() > NAMED {
                line.push_str(&format!(" and {} more", self.ran.len() - NAMED));
            }
        }
        line
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clock() -> impl Fn(u64) -> Instant {
        let t = Instant::now();
        move |ms| t + Duration::from_millis(ms)
    }

    #[test]
    fn a_spoken_question_with_two_lookups_at_once() {
        let t = clock();
        let mut w = Wait::new(t(0), t(300));
        // Words before the lookups aren't the answer.
        w.answers(true, t(1300));
        w.speaks(t(1500));
        w.tool_runs("a".into(), "Bash".into(), t(2300));
        w.tool_runs("b".into(), "WebFetch".into(), t(2300));
        w.tool_ends("a", t(5300));
        w.tool_ends("b", t(12300));
        w.tool_ends("never started", t(12300));
        w.answers(true, t(14300));
        // Only the first words count.
        w.answers(true, t(15000));
        w.ends(t(14400));
        assert!(!w.known());
        w.speaks(t(14500));
        assert!(w.known());
        assert_eq!(w.line("Claude"), "answered after 14.5s: Claude 4.0s, its tools 10.0s, fsc 0.5s; Bash 3.0s, WebFetch 10.0s");
    }

    #[test]
    fn waiting_for_permission_is_the_users() {
        let t = clock();
        let mut w = Wait::new(t(0), t(0));
        w.tool_runs("a".into(), "Bash".into(), t(1000));
        w.asks(true, t(1000));
        w.asks(false, t(6000));
        w.tool_ends("a", t(7000));
        w.answers(false, t(8000));
        w.ends(t(9000));
        assert!(w.known());
        assert_eq!(w.line("Codex"), "answered after 8.0s: Codex 2.0s, its tools 1.0s, your permission 5.0s; Bash 6.0s");
        assert_eq!(w.times().last(), Some(&(Step::ToolCommand, Duration::from_secs(1))), "how long the user took isn't the tool's");
    }

    /// It isn't known which of them it was for.
    #[test]
    fn tools_that_ran_beside_a_question_arent_timed() {
        let t = clock();
        let mut w = Wait::new(t(0), t(0));
        w.tool_runs("a".into(), "WebFetch".into(), t(1000));
        w.tool_runs("b".into(), "Bash".into(), t(1000));
        w.asks(true, t(1000));
        w.asks(false, t(6000));
        w.tool_ends("a", t(7000));
        w.tool_ends("b", t(7000));
        w.tool_runs("c".into(), "Read".into(), t(7000));
        w.tool_ends("c", t(7500));
        w.answers(false, t(8000));
        w.ends(t(9000));
        let tools: Vec<_> = w.times().into_iter().filter(|(s, _)| s.name().starts_with("tool: ")).collect();
        assert_eq!(tools, [(Step::ToolFiles, Duration::from_millis(500))]);
    }

    #[test]
    fn a_refused_tool_isnt_timed() {
        let t = clock();
        let mut w = Wait::new(t(0), t(0));
        w.tool_runs("a".into(), "Bash".into(), t(1000));
        w.asks(true, t(1000));
        w.refused();
        w.asks(false, t(6000));
        w.tool_ends("a", t(6010));
        // (What this one is came after its start.)
        w.tool_runs("b".into(), "other".into(), t(6010));
        w.tool_runs("b".into(), "search".into(), t(6500));
        w.tool_ends("b", t(7010));
        w.answers(false, t(8000));
        w.ends(t(9000));
        let tools: Vec<_> = w.times().into_iter().filter(|(s, _)| s.name().starts_with("tool: ")).collect();
        assert_eq!(tools, [(Step::ToolSearch, Duration::from_millis(1000))]);
    }

    #[test]
    fn stopped_before_an_answer() {
        let t = clock();
        let mut w = Wait::new(t(0), t(0));
        w.ends(t(2000));
        assert!(w.known());
        assert_eq!(w.line("Claude"), "no answer in 2.0s: Claude 2.0s");
        assert!(w.times().is_empty());
    }
}
