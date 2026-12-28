//! Text to speech on ONNX Runtime, with a Piper (VITS) voice or Supertonic
//! (supertonic.rs). With Piper:
//!
//! text --espeak-ng--> IPA phonemes --voice id map--> ids --onnx--> PCM
//!
//! The id sequence follows Piper: BOS, PAD, then each phoneme followed by
//! PAD, then EOS.
//!
//! `Voice` runs it on a thread of its own, ahead of the speaker: a slow PC
//! takes seconds over a long sentence.

use crate::supertonic::{self, On, Supertonic};
use crate::quick;
use crate::voice_place::Place;
use anyhow::{Context, Result, anyhow};
use ort::session::{RunOptions, Session};
use ort::value::Tensor;
use fsc_core::models;
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Instant;

#[derive(Deserialize)]
struct VoiceFile {
    audio: Audio,
    espeak: Espeak,
    inference: Inference,
    phoneme_id_map: HashMap<String, Vec<i64>>,
    #[serde(default)]
    num_speakers: u32,
}

#[derive(Deserialize)]
struct Audio {
    sample_rate: u32,
}

#[derive(Deserialize)]
struct Espeak {
    voice: String,
}

#[derive(Deserialize)]
struct Inference {
    noise_scale: f32,
    length_scale: f32,
    noise_w: f32,
}

pub struct Tts {
    engine: Engine,
    rate: f32,
    /// In as little work as the engine can do it with (`Engine::unhurried`).
    pace: Pace,
    /// What Supertonic said lately that's short, for the next time: "Let me
    /// check" should start at once. The newest is last.
    said: Vec<(String, f32, Vec<f32>)>,
}

enum Engine {
    Piper(Box<Piper>),
    Supertonic(Box<Supertonic>),
}

struct Piper {
    session: Session,
    /// How each run goes: see `give_back`.
    options: RunOptions,
    voice: VoiceFile,
    ids: HashMap<char, Vec<i64>>,
}

/// How this PC does with this voice, per phoneme id, in seconds.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Pace {
    /// To make it.
    work: f32,
    /// To say it.
    speech: f32,
}

/// espeak-ng keeps its voice and its place in the text in globals.
static ESPEAK: Mutex<()> = Mutex::new(());

/// `text` as phonemes, a string a sentence, with its punctuation. Voices
/// learnt to pause and to raise or drop their tone from that, and espeak-ng
/// leaves it out, running the words on either side together.
fn phonemize(text: &str, voice: &str) -> Result<Vec<String>> {
    use espeak_rs_sys as sys;
    let _one_at_a_time = ESPEAK.lock().unwrap_or_else(|e| e.into_inner());
    // With no text: starts espeak-ng the first time, and sets the voice.
    espeak_rs::text_to_phonemes("", voice, None).map_err(|e| anyhow!("espeak: {e:?}"))?;
    let mut sentences = Vec::new();
    let mut sentence = String::new();
    for line in text.lines() {
        let line = line.replace('\0', "");
        let c_line = std::ffi::CString::new(line.as_str())?;
        let start = c_line.as_ptr();
        let mut next: *const std::ffi::c_void = start.cast();
        let mut at = 0;
        while at < line.len() {
            // SAFETY: espeak-ng is started and locked. `next` points into
            // `c_line`, which outlives the loop; the string returned is
            // espeak-ng's own until the next call, and copied here.
            let phonemes = unsafe {
                let p = sys::espeak_TextToPhonemes(&mut next, sys::espeakCHARS_UTF8 as i32, sys::espeakINITIALIZE_PHONEME_IPA as i32);
                if p.is_null() { None } else { Some(std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned()) }
            };
            let Some(phonemes) = phonemes else { return Err(anyhow!("espeak: no phonemes for {line:?}")) };
            // One clause done: `next` is past it, or null after the last.
            let end = if next.is_null() { line.len() } else { (next as usize).saturating_sub(start as usize).min(line.len()) };
            let so_far = line.get(..end).unwrap_or("");
            let last = next.is_null() || end == line.len();
            if !next.is_null() && end <= at {
                return Err(anyhow!("espeak: stuck on {line:?}"));
            }
            at = end;
            let phonemes = without_switches(&phonemes);
            if !phonemes.trim().is_empty() {
                sentence.push_str(phonemes.trim());
                match mark(so_far, last, line.get(end..).unwrap_or("")) {
                    ' ' => sentence.push(' '),
                    // Too short to say alone: with what's next.
                    c if !last && (!matches!(c, '.' | '?' | '!') || sentence.chars().count() < LEAST_PART) => sentence.extend([c, ' ']),
                    c => {
                        sentence.push(c);
                        sentences.push(std::mem::take(&mut sentence));
                    }
                }
            }
        }
        // The last clause had nothing to say.
        if !sentence.is_empty() {
            sentences.push(std::mem::take(&mut sentence).trim_end().to_string());
        }
    }
    Ok(sentences)
}

/// Without the "(en)" espeak-ng puts where it says a word in another language.
fn without_switches(phonemes: &str) -> String {
    let mut depth = 0;
    phonemes
        .chars()
        .filter(|c| {
            depth += (*c == '(') as i32;
            let keep = depth == 0;
            depth = (depth - (*c == ')') as i32).max(0);
            keep
        })
        .collect()
}

/// The punctuation a clause ends with, as Piper's voices know it; ' ' when
/// the next one carries straight on. `so_far` is the text up to there:
/// unless it's the `last`, with the first letter of the next, and `after` is
/// the rest of that.
fn mark(so_far: &str, last: bool, after: &str) -> char {
    let mut clause = so_far.trim_end();
    if !last {
        clause = clause.strip_suffix(|_| true).unwrap_or(clause);
    }
    let clause = clause.trim_end_matches(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | '“' | '”' | '„' | '‘' | '’' | '«' | '»' | '(' | ')' | '[' | ']'));
    let nothing = if last { '.' } else { ' ' };
    let before = |c: char| clause.trim_end_matches(c);
    match clause.chars().next_back() {
        Some('.') if !last && fsc_core::short_words::goes_on(before('.'), &next(so_far, after)) => ' ',
        Some('.') if !last && clause.ends_with("..") => ',',
        Some('…') if !last => ',',
        Some('.' | '…' | '。' | '।') => '.',
        Some('?' | '？' | '؟') => '?',
        Some('!' | '！') => '!',
        // A question mark in Greek (the first is a character of its own).
        Some('\u{37e}') => '?',
        Some(';' | '；') if before(';').chars().next_back().is_some_and(|c| ('\u{370}'..'\u{400}').contains(&c)) => '?',
        Some(';' | '；' | '؛') => ';',
        Some(':' | '：') => ':',
        Some(',' | '，' | '、' | '،' | '—' | '–' | '-') => if last { '.' } else { ',' },
        _ => nothing,
    }
}

/// The word after a clause: its first letter is at the end of `so_far`.
fn next(so_far: &str, after: &str) -> String {
    let first = so_far.chars().next_back().filter(|c| c.is_alphanumeric());
    first.into_iter().chain(after.chars().take_while(|c| !c.is_whitespace())).collect()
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
/// Of what Supertonic says, this many short things are kept, each no longer
/// than this many letters.
const KEPT: usize = 12;
const KEPT_LETTERS: usize = 40;
/// A sentence that's ready within this many seconds is made whole.
const SOON: f32 = 0.4;
/// The least of a sentence said on its own, in phonemes (about a second's
/// worth): less sounds clipped.
pub(crate) const LEAST_PART: usize = 16;

/// Where to cut a sentence so its start can be said while the rest is made:
/// after the first comma (or the like) that gives enough time to make the
/// rest. `None`: say it whole, as a pause inside it would be worse than one
/// before it. A byte index.
fn cut(phonemes: &str, pace: Pace, buffered: f32) -> Option<usize> {
    let total = phonemes.chars().count();
    // Each phoneme is followed by a pad.
    let (work, speech) = (pace.work * 2.0, pace.speech * 2.0);
    if work * total as f32 <= buffered.max(SOON) {
        return None;
    }
    phonemes.char_indices().enumerate().find_map(|(i, (at, c))| {
        let said = i + 1;
        let rest = total - said;
        // Not the comma in "3,000", which phonemes have none of.
        let pauses = phonemes[at + c.len_utf8()..].starts_with(' ');
        // 0.7: the rest may take longer than usual.
        let in_time = work * rest as f32 <= speech * said as f32 * 0.7;
        (matches!(c, ',' | ';' | ':') && pauses && said >= LEAST_PART && rest >= LEAST_PART && in_time).then_some(at + c.len_utf8())
    })
}

/// Piper takes letters and their marks apart before its voices learn them, so
/// they know "ç" (the "ch" in German "ich") as a "c" and a
/// cedilla. The id "ç" has of its own was never taught anything: with it, a
/// German voice said "Immörde nicht" for "Ich möchte nicht" (2026-12-23). Of
/// what espeak-ng writes, only "ç" is one letter where it could be two.
fn split_cedilla(ids: &mut HashMap<char, Vec<i64>>) {
    let get = |c: char| ids.get(&c).cloned();
    if let (Some(mut both), Some(pad), Some(cedilla)) = (get('c'), get('_'), get('\u{327}')) {
        both.extend(pad);
        both.extend(cedilla);
        ids.insert('ç', both);
    }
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

/// One of Supertonic's, for the graphics or the CPU.
fn big_session(env: &ort::environment::Environment, model: &Path, on: On) -> Result<Session> {
    let loading = || format!("loading {}", model.display());
    if on == On::Graphics {
        #[cfg(not(feature = "voice-gpu"))]
        return Err(anyhow!("built without the graphics for it")).with_context(loading);
        #[cfg(feature = "voice-gpu")]
        return Session::builder(env)?
            .with_intra_threads(1)
            .map_err(|e| anyhow!("{e}"))?
            .with_execution_providers([ort::ep::WebGPU::default().build().error_on_failure()])
            .map_err(|e| anyhow!("{e}"))?
            .commit_from_file(model)
            .with_context(loading);
    }
    let quick = std::fs::read(model).map_err(Into::into).and_then(|m| quick::for_every_core(&m)).and_then(|m| {
        // Threads that wait without spinning: as quick on an idle PC, and on
        // one with a build running it goes on at 2.8 times as fast as it's
        // said where it came nearly to a stop (2026-12-26, 4 cores).
        let quiet = for_cpu(env)?.with_config_entry("session.intra_op.allow_spinning", "0").map_err(|e| anyhow!("{e}"))?;
        Ok({ quiet }.commit_from_memory(&m)?)
    });
    quick.or_else(|e| {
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
        let engine = match fsc_core::voices::supertonic(name) {
            Some((lang, style)) => {
                let load = |on| {
                    let env = env.clone();
                    let one = move |m: &Path, on| big_session(&env, m, on);
                    anyhow::Ok(Engine::Supertonic(Box::new(Supertonic::load(Box::new(one), on, give_back()?, lang, style)?)))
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
                match graphics {
                    Ok(engine) => engine,
                    Err(e) => {
                        eprintln!("fsc: the voice runs on the CPU: {e:#}");
                        load(On::Cpu)?
                    }
                }
            }
            None => Engine::Piper(Box::new(Piper::load(env, &models::piper_path(name), &models::piper_config_path(name))?)),
        };
        let mut tts = Self { engine, rate: rate.clamp(0.5, 2.0), pace: Pace { work: 0.0, speech: 0.0 }, said: Vec::new() };
        // A runtime without such memory to give back refuses to run.
        if let Err(e) = tts.synth("One.") {
            eprintln!("fsc: the voice keeps the memory it works in: {e:#}");
            *tts.engine.options() = RunOptions::new()?;
        }
        if !tts.hopeless()? {
            tts.time()?;
        }
        if tts.on() == Some(On::Graphics) {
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
        let timed = self.change(On::Cpu).and_then(|()| self.time());
        let cpu = self.speed();
        // Too slow to keep up is worth nothing.
        let stay = timed.is_err() || graphics * WORTH_THE_CPU >= cpu && (graphics > KEEPS_UP || graphics >= cpu);
        match &timed {
            Ok(()) => eprintln!("fsc: the voice on the graphics: {graphics:.1} times as fast as it's said, on the CPU: {cpu:.1}; it runs on the {}", if stay { "graphics" } else { "CPU" }),
            Err(e) => eprintln!("fsc: the voice stays on the graphics: {e:#}"),
        }
        if stay {
            // If that fails, `say` tries again, and then the CPU.
            if let Err(e) = self.change(On::Graphics) {
                eprintln!("fsc: the voice didn't get back on the graphics: {e:#}");
            }
            self.pace = pace;
        }
        timed.ok().and(self.on())
    }

    fn change(&mut self, on: On) -> Result<()> {
        if let Engine::Supertonic(s) = &mut self.engine {
            s.change(on)?;
        }
        Ok(())
    }

    /// What does the work, for a voice that has the choice.
    pub fn on(&self) -> Option<On> {
        match &self.engine {
            Engine::Piper(_) => None,
            Engine::Supertonic(s) => Some(s.on),
        }
    }

    /// Graphics so slow that timing them properly would take a minute or more,
    /// with nothing said meanwhile: Windows does the work on the processor
    /// where there are none (0.1 times as fast as it's said, 2026-12-26).
    fn hopeless(&mut self) -> Result<bool> {
        if self.on() != Some(On::Graphics) {
            return Ok(false);
        }
        // Not the first time, which has more to get ready.
        self.pace = Pace { work: 0.0, speech: 0.0 };
        self.said.clear();
        self.synth("One.")?;
        Ok(self.on() == Some(On::Graphics) && self.speed() < 0.5)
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
        self.pace.speech / (self.pace.work * self.engine.unhurried()).max(f32::EPSILON)
    }

    pub fn sample_rate(&self) -> u32 {
        match &self.engine {
            Engine::Piper(p) => p.voice.audio.sample_rate,
            Engine::Supertonic(_) => supertonic::SAMPLE_RATE,
        }
    }

    /// Synthesize `text`. Returns mono f32 at `sample_rate()`.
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
        let sentences = self.engine.sentences(text)?;
        let rate = self.sample_rate() as f32;
        let gap = self.sample_rate() as usize / 8;
        for sentence in sentences {
            let (start, rest) = sentence.split_at(cut(&sentence, self.pace, buffered).unwrap_or(0));
            for (part, ends) in [(start, false), (rest, true)] {
                let t = Instant::now();
                let mut pcm = match self.again(part) {
                    Some(pcm) => pcm,
                    None => {
                        // 0.7, as in `cut`.
                        let whole = self.pace.work * self.engine.unhurried() * part.chars().count() as f32 * 2.0;
                        let hurry = whole > (buffered * 0.7).max(SOON);
                        let (n, pcm) = self.engine.say(part, self.rate, hurry)?;
                        if pcm.is_empty() {
                            continue;
                        }
                        let work = t.elapsed().as_secs_f32() / if hurry { 1.0 } else { self.engine.unhurried() };
                        self.pace = self.pace.after(n, work, pcm.len() as f32 / rate);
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
        // Piper says everything a little differently each time.
        if matches!(self.engine, Engine::Piper(_)) || part.chars().count() > KEPT_LETTERS {
            return;
        }
        if self.said.len() == KEPT {
            self.said.remove(0);
        }
        self.said.push((part.to_string(), self.rate, pcm.to_vec()));
    }
}

impl Engine {
    fn options(&mut self) -> &mut RunOptions {
        match self {
            Self::Piper(p) => &mut p.options,
            Self::Supertonic(s) => &mut s.options,
        }
    }

    /// `text` a sentence at a time, as `say` takes it: in phonemes, or letters.
    fn sentences(&self, text: &str) -> Result<Vec<String>> {
        match self {
            Self::Piper(p) => phonemize(text, &p.voice.espeak.voice),
            Self::Supertonic(s) => Ok(supertonic::sentences(text, s.lang)),
        }
    }

    /// A sentence, or part of one, and how much there was to say: two for
    /// each phoneme (it and its pad) or letter.
    /// `hurry`: with less work, if it can.
    fn say(&mut self, part: &str, rate: f32, hurry: bool) -> Result<(usize, Vec<f32>)> {
        match self {
            Self::Piper(p) => {
                let ids = p.to_ids(part);
                let n = ids.len();
                Ok((n, if n <= 3 { Vec::new() } else { p.infer(ids, rate)? }))
            }
            Self::Supertonic(_) if part.trim().is_empty() => Ok((0, Vec::new())),
            Self::Supertonic(s) => Ok((part.chars().count() * 2, s.say(part, rate, hurry)?)),
        }
    }

    /// The work it takes without a hurry, for each bit of what it takes with one.
    fn unhurried(&self) -> f32 {
        match self {
            Self::Piper(_) => 1.0,
            Self::Supertonic(_) => supertonic::ALL_STEPS_TAKE,
        }
    }
}

impl Piper {
    fn load(env: &ort::environment::Environment, model: &Path, config: &Path) -> Result<Self> {
        let voice: VoiceFile = serde_json::from_str(
            &std::fs::read_to_string(config).with_context(|| format!("reading {}", config.display()))?,
        )?;
        let mut ids: HashMap<char, Vec<i64>> = voice
            .phoneme_id_map
            .iter()
            .filter_map(|(k, v)| {
                let mut chars = k.chars();
                match (chars.next(), chars.next()) {
                    (Some(c), None) => Some((c, v.clone())),
                    _ => None,
                }
            })
            .collect();
        split_cedilla(&mut ids);
        Ok(Self { session: session(env, model)?, options: give_back()?, voice, ids })
    }

    fn to_ids(&self, phonemes: &str) -> Vec<i64> {
        let id = |c: char| self.ids.get(&c).cloned().unwrap_or_default();
        let pad = id('_');
        let mut out = id('^');
        out.extend(&pad);
        for c in phonemes.chars() {
            if let Some(v) = self.ids.get(&c) {
                out.extend(v);
                out.extend(&pad);
            }
        }
        out.extend(id('$'));
        out
    }

    fn infer(&mut self, ids: Vec<i64>, rate: f32) -> Result<Vec<f32>> {
        let n = ids.len();
        let inf = &self.voice.inference;
        let (noise_scale, noise_w) = (inf.noise_scale, inf.noise_w);
        // The voice's noise is random each time, so the same words never
        // sound quite the same; paced tests (`FSC_TEST_PACED`), which must
        // come out the same every time, go without.
        #[cfg(test)]
        let (noise_scale, noise_w) = if std::env::var_os("FSC_TEST_PACED").is_some() { (0.0, 0.0) } else { (noise_scale, noise_w) };
        let scales = vec![noise_scale, inf.length_scale / rate, noise_w];
        let input = Tensor::from_array(([1usize, n], ids))?;
        let lengths = Tensor::from_array(([1usize], vec![n as i64]))?;
        let scales = Tensor::from_array(([3usize], scales))?;
        // A voice with several speakers speaks as its first.
        let outputs = if self.voice.num_speakers > 1 {
            let sid = Tensor::from_array(([1usize], vec![0i64]))?;
            self.session.run_with_options(ort::inputs!["input" => input, "input_lengths" => lengths, "scales" => scales, "sid" => sid], &self.options)?
        } else {
            self.session.run_with_options(ort::inputs!["input" => input, "input_lengths" => lengths, "scales" => scales], &self.options)?
        };
        let (_, pcm) = outputs[0].try_extract_tensor::<f32>()?;
        Ok(pcm.iter().map(|s| s.clamp(-1.0, 1.0)).collect())
    }
}

impl Pace {
    /// Having made `ids` in `work` seconds: mostly how it's been going, as
    /// the PC may be busy with something else for a moment.
    fn after(self, ids: usize, work: f32, speech: f32) -> Self {
        let now = Self { work: work / ids as f32, speech: speech / ids as f32 };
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
    rate: u32,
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
        let (rate, now, pace) = (tts.sample_rate(), turn.clone(), speed.clone());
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
        Ok(Self { rate, jobs, made, turn, speed })
    }

    /// Talk faster (> 1) or slower, from the next text on.
    pub fn set_speed(&self, speed: f32) {
        self.speed.store(speed.to_bits(), Ordering::Relaxed);
    }

    pub fn sample_rate(&self) -> u32 {
        self.rate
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

    /// 12 phonemes a second, made `speed` times as fast as they're said.
    fn pace(speed: f32) -> Pace {
        Pace { work: 1.0 / 24.0 / speed, speech: 1.0 / 24.0 }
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
    fn the_german_ch_is_a_c_and_a_cedilla() {
        let mut ids: HashMap<char, Vec<i64>> = [('_', vec![0]), ('c', vec![16]), ('ç', vec![40]), ('\u{327}', vec![140])].into();
        split_cedilla(&mut ids);
        // The pad after it comes with any letter's.
        assert_eq!(ids[&'ç'], [16, 0, 140]);
        // A voice that doesn't know the mark keeps what it has.
        let mut ids: HashMap<char, Vec<i64>> = [('_', vec![0]), ('c', vec![16]), ('ç', vec![40])].into();
        split_cedilla(&mut ids);
        assert_eq!(ids[&'ç'], [40]);
    }

    #[test]
    fn pace_follows_slowly() {
        let first = Pace { work: 0.0, speech: 0.0 }.after(10, 1.0, 2.0);
        assert_eq!(first, Pace { work: 0.1, speech: 0.2 });
        let next = first.after(10, 2.0, 2.0);
        assert!((next.work - 0.14).abs() < 1e-6 && (next.speech - 0.2).abs() < 1e-6);
    }

    /// Clauses as espeak-ng goes through them.
    #[test]
    fn marks_come_from_the_text() {
        for (clause, want) in [
            ("If you're out, D", ','),
            ("If you're out, Dr. S", ' '),
            ("coats: o", ':'),
            ("ne; t", ';'),
            ("wo (three) — f", ','),
            ("our... f", ','),
            ("Seven? \"", '?'),
            ("Eight!\"", '!'),
            ("Gut“, s", ','),
            ("公园。你", '。'),
            ("σύ; Ν", '?'),
            ("and J. S", ' '),
            ("one two", ' '),
        ] {
            let want = if want == '。' { '.' } else { want };
            assert_eq!(mark(clause, false, "mith"), want, "{clause:?}");
        }
        assert_eq!(mark("you need is C. I", false, "t is in"), '.');
        for (clause, want) in [("ive \"six.\"", '.'), ("on it?", '?'), ("the cable", '.'), ("these:", ':'), ("wait…", '.')] {
            assert_eq!(mark(clause, true, ""), want, "{clause:?}");
        }
    }

    #[test]
    fn language_switches_are_left_out() {
        assert_eq!(without_switches("das (en)a(de) b"), "das a b");
    }

    /// Needs espeak-ng's data: `-- --ignored phonemes_`.
    #[test]
    #[ignore]
    fn phonemes_keep_their_punctuation() {
        crate::prepare_env();
        let all = |t: &str| phonemize(t, "en-us").unwrap();
        for t in [
            "If you're heading out this evening, I'd take a jacket. Is that all right? Yes! Very much so.",
            "Ask Dr. Smith, or J. Jones, about 3,000 coats at 3.5 each: e.g. this one.",
            "She said \"It's done.\" Then she left... and came back",
            "Nothing here --",
            "...",
        ] {
            eprintln!("{t}\n  {:?}", all(t));
        }
        let s = all("If you're heading out this evening, I'd take a jacket. Is that all right?");
        assert_eq!(s.len(), 2);
        assert!(s[0].contains(", ") && s[0].ends_with('.') && s[1].ends_with('?'), "{s:?}");
        assert_eq!(all("If you're out, Dr. Smith has the coats.").len(), 1);
        assert_eq!(all("Yes. It should be dry today.").len(), 1);
    }
}
