//! Text to speech with Supertonic (supertonic.rs), on ONNX Runtime: how
//! quick it is here, on the graphics or the CPU, and what to do about that.
//!
//! `Voice` runs it on a thread of its own, ahead of the speaker: a slow PC
//! takes seconds over a long sentence.

use crate::quick;
use crate::shortcut::Shortcut;
use crate::supertonic::{self, On, Supertonic};
use crate::voice_place::Place;
use anyhow::{Context, Result, anyhow};
use ort::session::{RunOptions, Session};
use std::path::Path;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, mpsc};
use std::time::Instant;

pub struct Tts {
    engine: Supertonic,
    rate: f32,
    /// In the fewest steps it can do it in (`all_steps_take` has the rest).
    pace: Pace,
    /// What it said lately that's short, for the next time: "Let me
    /// check" should start at once. The newest is last.
    said: Vec<(String, f32, Vec<f32>)>,
}

/// How this PC does with this voice, for each letter, in seconds.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Pace {
    /// To make it.
    work: f32,
    /// To say it.
    speech: f32,
}

/// Making speech this many times as fast as it's said is plenty: there's no
/// need to look whether the CPU would be quicker than the graphics.
const PLENTY: f32 = 8.0;
/// The graphics do the work even if the CPU would be this much quicker at it:
/// whisper, the wake phrase and the agent need the CPU while a reply is said,
/// and this takes 14 times as much of it without them (2026-12-26).
const WORTH_THE_CPU: f32 = 1.5;
/// Slower than this, and a reply would stop now and then.
const KEEPS_UP: f32 = 1.5;
/// Of what it says, this many short things are kept, each no longer
/// than this many letters.
const KEPT: usize = 12;
const KEPT_LETTERS: usize = 40;
/// A sentence that's ready within this many seconds is made whole.
const SOON: f32 = 0.4;
/// The least of a sentence said on its own, in letters (about a second's
/// worth): less sounds clipped.
pub(crate) const LEAST_PART: usize = 16;

/// Where to cut a sentence so its start can be said while the rest is made:
/// after the first comma (or the like) that gives enough time to make the
/// rest. `None`: say it whole, as a pause inside it would be worse than one
/// before it. A byte index.
fn cut(sentence: &str, pace: Pace, buffered: f32) -> Option<usize> {
    let total = sentence.chars().count();
    let Pace { work, speech } = pace;
    if work * total as f32 <= buffered.max(SOON) {
        return None;
    }
    sentence.char_indices().enumerate().find_map(|(i, (at, c))| {
        let said = i + 1;
        let rest = total - said;
        // Not the comma in "3,000".
        let pauses = sentence[at + c.len_utf8()..].starts_with(' ');
        // 0.7: the rest may take longer than usual.
        let in_time = work * rest as f32 <= speech * said as f32 * 0.7;
        (matches!(c, ',' | ';' | ':') && pauses && said >= LEAST_PART && rest >= LEAST_PART && in_time).then_some(at + c.len_utf8())
    })
}

/// Each run gives back the memory it worked in. ONNX Runtime keeps it
/// otherwise, for the longest sentence so far: 200 MB or more on top of the
/// voice's own, for as long as fscd runs. Taking it anew costs next to nothing.
fn give_back() -> Result<RunOptions> {
    let mut options = RunOptions::new()?;
    options.set("memory.enable_memory_arena_shrinkage", "cpu:0")?;
    Ok(options)
}

/// A model from its file, for the CPU.
fn session(env: &ort::environment::Environment, model: &Path) -> Result<Session> {
    for_cpu(env)?.commit_from_file(model).with_context(|| format!("loading {}", model.display()))
}

/// The same, for the graphics or the CPU.
fn big_session(env: &ort::environment::Environment, model: &Path, on: On, shortcut: Option<&Shortcut>) -> Result<Session> {
    let loading = || format!("loading {}", model.display());
    let read = || {
        let m = std::fs::read(model).with_context(loading)?;
        match shortcut {
            Some(s) => s.put_into(m),
            None => Ok(m),
        }
    };
    if on == On::Graphics {
        #[cfg(not(feature = "voice-gpu"))]
        return Err(anyhow!("built without the graphics for it")).with_context(loading);
        #[cfg(feature = "voice-gpu")]
        return Session::builder(env)?
            .with_intra_threads(1)
            .map_err(|e| anyhow!("{e}"))?
            .with_execution_providers([ort::ep::WebGPU::default().build().error_on_failure()])
            .map_err(|e| anyhow!("{e}"))?
            .commit_from_memory(&read()?)
            .with_context(loading);
    }
    let quick = read().and_then(|m| quick::for_every_core(&m)).and_then(|m| {
        // Threads that wait without spinning: as quick on an idle PC, and on
        // one with a build running it goes on at 2.8 times as fast as it's
        // said where it came nearly to a stop (2026-12-26, 4 cores).
        let quiet = for_cpu(env)?.with_config_entry("session.intra_op.allow_spinning", "0").map_err(|e| anyhow!("{e}"))?;
        Ok({ quiet }.commit_from_memory(&m)?)
    });
    // Without what it was taught it would need other steps.
    quick.or_else(|e| {
        if shortcut.is_some() {
            return Err(e);
        }
        eprintln!("fsc: {} as it is, which is slower: {e:#}", model.display());
        session(env, model)
    })
}

fn for_cpu(env: &ort::environment::Environment) -> Result<ort::session::builder::SessionBuilder> {
    Session::builder(env)?
        // On the CPU, everywhere. ONNX Runtime's own pick would be Core ML on
        // macOS, which crashes running these models (and they're small).
        .with_auto_device(ort::session::builder::AutoDevicePolicy::PreferCPU)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .with_intra_threads(crate::cpu::speech_threads())
        .map_err(|e| anyhow::anyhow!("{e}"))
}

impl Tts {
    /// `load_knowing`, with nothing known or kept.
    #[cfg(test)]
    pub fn load(env: &ort::environment::Environment, name: &str, rate: f32, gpu: bool) -> Result<Self> {
        Self::load_knowing(env, name, rate, gpu, None)
    }

    /// The voice of that name, from its files. `gpu`: it may use the graphics,
    /// going by what `file` says of this PC, and keeping there what's found
    /// out (`Place`).
    pub fn load_knowing(env: &ort::environment::Environment, name: &str, rate: f32, gpu: bool, file: Option<&Path>) -> Result<Self> {
        let mut place = Place::read(file);
        let tts = Self::load_in(env, name, rate, gpu, &mut place);
        place.tried();
        tts
    }

    fn load_in(env: &ort::environment::Environment, name: &str, rate: f32, gpu: bool, place: &mut Place) -> Result<Self> {
        let (lang, style) = fsc_core::voices::parts(name).with_context(|| format!("no voice {name:?}"))?;
        let load = |on| {
            let env = env.clone();
            let one = move |m: &Path, on, shortcut: Option<&Shortcut>| big_session(&env, m, on, shortcut);
            Supertonic::load(Box::new(one), on, give_back()?, lang, style)
        };
        let graphics = if !gpu {
            Err(anyhow!("voice.gpu is off"))
        } else if !cfg!(feature = "voice-gpu") {
            Err(anyhow!("fscd was built without the graphics for it"))
        } else if place.graphics_end_it() {
            Err(anyhow!("fscd ended each time it tried the graphics"))
        } else if place.best() == Some(On::Cpu) {
            Err(anyhow!("that was quicker here"))
        } else {
            place.trying();
            load(On::Graphics)
        };
        let engine = match graphics {
            Ok(engine) => engine,
            Err(e) => {
                eprintln!("fsc: the voice runs on the CPU: {e:#}");
                load(On::Cpu)?
            }
        };
        let mut tts = Self { engine, rate: rate.clamp(0.5, 2.0), pace: Pace { work: 0.0, speech: 0.0 }, said: Vec::new() };
        // A runtime without such memory to give back refuses to run.
        if let Err(e) = tts.synth("One.") {
            eprintln!("fsc: the voice keeps the memory it works in: {e:#}");
            tts.engine.options = RunOptions::new()?;
        }
        if !tts.hopeless()? {
            tts.time()?;
        }
        if tts.on() == On::Graphics {
            // They were fine once: slow now is a game, say, unless it can't
            // keep up at all.
            let known = place.best() == Some(On::Graphics);
            if tts.speed() >= if known { KEEPS_UP } else { PLENTY } {
                place.found(On::Graphics);
            } else if let Some(best) = tts.compare()
                && !known
            {
                place.found(best);
            }
        }
        Ok(tts)
    }

    /// Slow graphics, such as those built into a laptop's processor: is the
    /// CPU better? Goes on with the better of the two, and says which, if
    /// both could be timed.
    fn compare(&mut self) -> Option<On> {
        let (graphics, pace) = (self.speed(), self.pace);
        let timed = self.engine.change(On::Cpu).and_then(|()| self.time());
        let cpu = self.speed();
        // Too slow to keep up is worth nothing.
        let stay = timed.is_err() || graphics * WORTH_THE_CPU >= cpu && (graphics > KEEPS_UP || graphics >= cpu);
        match &timed {
            Ok(()) => eprintln!("fsc: the voice on the graphics: {graphics:.1} times as fast as it's said, on the CPU: {cpu:.1}; it runs on the {}", if stay { "graphics" } else { "CPU" }),
            Err(e) => eprintln!("fsc: the voice stays on the graphics: {e:#}"),
        }
        if stay {
            // If that fails, `say` tries again, and then the CPU.
            if let Err(e) = self.engine.change(On::Graphics) {
                eprintln!("fsc: the voice didn't get back on the graphics: {e:#}");
            }
            self.pace = pace;
        }
        timed.ok().map(|()| self.on())
    }

    /// What does the work.
    pub fn on(&self) -> On {
        self.engine.on
    }

    /// Graphics so slow that timing them properly would take a minute or more,
    /// with nothing said meanwhile: Windows does the work on the processor
    /// where there are none (0.1 times as fast as it's said, 2026-12-26).
    fn hopeless(&mut self) -> Result<bool> {
        if self.on() != On::Graphics {
            return Ok(false);
        }
        // Not the first time, which has more to get ready.
        self.pace = Pace { work: 0.0, speech: 0.0 };
        self.said.clear();
        self.synth("One.")?;
        Ok(self.on() == On::Graphics && self.speed() < 0.5)
    }

    /// How fast this PC is with it. The first run is slower than the rest;
    /// the second says.
    fn time(&mut self) -> Result<()> {
        for _ in 0..2 {
            self.pace = Pace { work: 0.0, speech: 0.0 };
            self.said.clear();
            self.synth("One, two, three, four, five, six.")?;
        }
        Ok(())
    }

    /// Seconds of speech made in a second.
    pub fn speed(&self) -> f32 {
        self.pace.speech / (self.pace.work * self.engine.all_steps_take()).max(f32::EPSILON)
    }

    /// Synthesize `text`. Returns mono f32 at `supertonic::SAMPLE_RATE`.
    pub fn synth(&mut self, text: &str) -> Result<Vec<f32>> {
        let mut audio = Vec::new();
        // As if there were no hurry, so each sentence is made whole.
        self.synth_parts(text, f32::INFINITY, |pcm| {
            audio.extend(pcm);
            true
        })?;
        Ok(audio)
    }

    /// `synth`, handing over each part as it's made. `buffered`: seconds of
    /// speech still to be played, which is how long there is to make more.
    /// Stops early when `out` returns false.
    pub(crate) fn synth_parts(&mut self, text: &str, mut buffered: f32, mut out: impl FnMut(Vec<f32>) -> bool) -> Result<()> {
        let sentences = supertonic::sentences(text, self.engine.lang);
        let rate = supertonic::SAMPLE_RATE as f32;
        let gap = supertonic::SAMPLE_RATE as usize / 8;
        for sentence in sentences {
            let (start, rest) = sentence.split_at(cut(&sentence, self.pace, buffered).unwrap_or(0));
            for (part, ends) in [(start, false), (rest, true)] {
                if part.trim().is_empty() {
                    continue;
                }
                let t = Instant::now();
                let mut pcm = match self.again(part) {
                    Some(pcm) => pcm,
                    None => {
                        // 0.7, as in `cut`.
                        let letters = part.chars().count();
                        let whole = self.pace.work * self.engine.all_steps_take() * letters as f32;
                        let hurry = whole > (buffered * 0.7).max(SOON);
                        let pcm = self.engine.say(part, self.rate, hurry)?;
                        if pcm.is_empty() {
                            continue;
                        }
                        let work = t.elapsed().as_secs_f32() / if hurry { 1.0 } else { self.engine.all_steps_take() };
                        self.pace = self.pace.after(letters, work, pcm.len() as f32 / rate);
                        self.keep(part, &pcm);
                        pcm
                    }
                };
                if ends {
                    pcm.resize(pcm.len() + gap, 0.0);
                }
                buffered = (buffered - t.elapsed().as_secs_f32()).max(0.0) + pcm.len() as f32 / rate;
                if !out(pcm) {
                    return Ok(());
                }
            }
        }
        Ok(())
    }

    /// It said just this not long ago.
    fn again(&mut self, part: &str) -> Option<Vec<f32>> {
        let i = self.said.iter().position(|(text, rate, _)| text == part && *rate == self.rate)?;
        let kept = self.said.remove(i);
        self.said.push(kept);
        self.said.last().map(|(_, _, pcm)| pcm.clone())
    }

    fn keep(&mut self, part: &str, pcm: &[f32]) {
        if part.chars().count() > KEPT_LETTERS {
            return;
        }
        if self.said.len() == KEPT {
            self.said.remove(0);
        }
        self.said.push((part.to_string(), self.rate, pcm.to_vec()));
    }
}

impl Pace {
    /// Having made `letters` in `work` seconds: mostly how it's been going, as
    /// the PC may be busy with something else for a moment.
    fn after(self, letters: usize, work: f32, speech: f32) -> Self {
        let now = Self { work: work / letters as f32, speech: speech / letters as f32 };
        if self.work == 0.0 {
            return now;
        }
        let mix = |old: f32, new: f32| old * 0.6 + new * 0.4;
        Self { work: mix(self.work, now.work), speech: mix(self.speech, now.speech) }
    }
}

/// A `Tts` on its own thread. One text is asked for at a time (`make`), and
/// comes back in parts (`made`).
pub struct Voice {
    jobs: mpsc::Sender<Job>,
    made: mpsc::Receiver<(u64, Made)>,
    /// Goes up at each `stop`: what was being made before it is dropped.
    turn: Arc<AtomicU64>,
    /// How fast it talks (`f32` bits), from the next text on.
    speed: Arc<AtomicU32>,
}

struct Job {
    turn: u64,
    text: String,
    buffered: f32,
}

pub enum Made {
    Part(Vec<f32>),
    /// That was all of the text.
    End(Result<()>),
}

impl Voice {
    pub fn start(mut tts: Tts) -> Result<Self> {
        let (jobs, todo) = mpsc::channel::<Job>();
        let (tx, made) = mpsc::channel();
        let turn = Arc::new(AtomicU64::new(0));
        let speed = Arc::new(AtomicU32::new(tts.rate.to_bits()));
        let (now, pace) = (turn.clone(), speed.clone());
        std::thread::Builder::new().name("fsc-voice".into()).spawn(move || {
            for job in todo {
                let wanted = || now.load(Ordering::Relaxed) == job.turn;
                if !wanted() {
                    continue;
                }
                tts.rate = f32::from_bits(pace.load(Ordering::Relaxed)).clamp(0.5, 2.0);
                let end = tts.synth_parts(&job.text, job.buffered, |pcm| tx.send((job.turn, Made::Part(pcm))).is_ok() && wanted());
                if tx.send((job.turn, Made::End(end))).is_err() {
                    return;
                }
            }
        })?;
        Ok(Self { jobs, made, turn, speed })
    }

    /// Talk faster (> 1) or slower, from the next text on.
    pub fn set_speed(&self, speed: f32) {
        self.speed.store(speed.to_bits(), Ordering::Relaxed);
    }

    /// Start on `text`, with `buffered` seconds of speech still to be played.
    pub fn make(&self, text: String, buffered: f32) {
        // If the thread is gone, `made` says so.
        let _ = self.jobs.send(Job { turn: self.turn.load(Ordering::Relaxed), text, buffered });
    }

    /// The next part of what was asked for, if it's ready.
    pub fn made(&self) -> Option<Made> {
        loop {
            match self.made.try_recv() {
                Ok((turn, made)) if turn == self.turn.load(Ordering::Relaxed) => return Some(made),
                Ok(_) => {}
                Err(mpsc::TryRecvError::Empty) => return None,
                Err(mpsc::TryRecvError::Disconnected) => return Some(Made::End(Err(anyhow!("the voice stopped working")))),
            }
        }
    }

    /// Drop what's being made.
    pub fn stop(&self) {
        self.turn.fetch_add(1, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Speaking doesn't leave fscd bigger. Alone, as other tests' memory
    /// counts too: `cargo test -p fsc-audio --release -- --ignored memory_`
    #[cfg(target_os = "linux")]
    #[test]
    #[ignore]
    fn memory_is_given_back() {
        let mb = || {
            let status = std::fs::read_to_string("/proc/self/status").unwrap();
            let line = status.lines().find(|l| l.starts_with("VmRSS")).unwrap();
            line.split_whitespace().nth(1).unwrap().parse::<u64>().unwrap() / 1024
        };
        let env = ort::init().with_name("fsc-test").build().unwrap();
        let voice = std::env::var("FSC_TEST_VOICE").unwrap_or_else(|_| fsc_core::config::VoiceConfig::default().voice());
        let mut tts = Tts::load(&env, &voice, 1.0, true).unwrap();
        let before = mb();
        for _ in 0..3 {
            tts.synth("It should be dry and bright for most of the day, though it will still feel quite cool in the shade, so dress in layers if you plan to walk around.").unwrap();
        }
        let after = mb();
        eprintln!("{before} MB before, {after} MB after, {:.1} times as fast as it's said", tts.speed());
        assert!(after < before + 50, "{before} MB before, {after} MB after");
    }

    /// 12 letters a second, made `speed` times as fast as they're said.
    fn pace(speed: f32) -> Pace {
        Pace { work: 1.0 / 12.0 / speed, speech: 1.0 / 12.0 }
    }

    const SENTENCE: &str = "aaaaaaaaa, aaaaaaaaaaaaaaaaaaa, aaaaaaaaaaaaaaaaaaaaaaaaaaaaaa, aaaaaaaaaaaaaaaaaaaaaaaaaa.";

    fn said_first(speed: f32, buffered: f32) -> Option<usize> {
        cut(SENTENCE, pace(speed), buffered)
    }

    #[test]
    fn a_quick_pc_says_sentences_whole() {
        assert_eq!(said_first(30.0, 0.0), None);
    }

    #[test]
    fn a_slow_pc_says_the_start_while_it_makes_the_rest() {
        // Not the first part, which is too short to say alone.
        assert_eq!(said_first(5.0, 0.0), Some(31));
        // Slower: there's only time for the rest after a longer start.
        assert_eq!(said_first(2.0, 0.0), Some(63));
        // With enough still playing there's no hurry.
        assert_eq!(said_first(2.0, 10.0), None);
        // Too slow for any: whole, rather than a pause inside it.
        assert_eq!(said_first(0.4, 0.0), None);
        assert_eq!(cut("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.", pace(2.0), 0.0), None);
    }

    #[test]
    fn pace_follows_slowly() {
        let first = Pace { work: 0.0, speech: 0.0 }.after(10, 1.0, 2.0);
        assert_eq!(first, Pace { work: 0.1, speech: 0.2 });
        let next = first.after(10, 2.0, 2.0);
        assert!((next.work - 0.14).abs() < 1e-6 && (next.speech - 0.2).abs() < 1e-6);
    }
}
