//! What's said into a phone, heard here: the sound comes in over the network,
//! and nothing of it touches this PC's microphone or what that's doing. Its
//! end is found as for the microphone (`turn::Ender`), but counted in sound,
//! not by the clock: over a weak network that comes in lumps.

use std::path::Path;

use crate::listening::{Ahead, DICTATE_MAX, said};
use crate::turn::{Ender, HEARS, Shared};
#[allow(clippy::wildcard_imports)]
use super::*;

/// How to hear it.
#[derive(Debug, Clone, PartialEq)]
pub struct Afar {
    /// A code ("de"); what isn't one Whisper knows, it finds out by itself.
    pub language: String,
    /// Going quiet is the end; else only `Piece::End` is.
    pub ends: bool,
    /// They may take a while to begin.
    pub patient: bool,
}

/// The sound, bit by bit. Dropping the sender drops it all.
pub enum Piece {
    /// Mono, 16 kHz.
    Sound(Vec<f32>),
    /// That was all.
    End,
}

/// One of the last two ends it.
#[derive(Debug, Clone, PartialEq)]
pub enum HeardAfar {
    SoFar(String),
    /// They've stopped talking; the words follow.
    Quiet,
    /// All of it. Empty: they said nothing.
    Said(String),
    Failed(Unheard),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Unheard {
    /// The speech model isn't loaded (yet).
    NotReady,
    /// It doesn't know their language: it's the one for this PC's.
    OtherLanguage,
    Failed,
}

pub(crate) type Say = Box<dyn Fn(HeardAfar) + Send>;

/// With no sound for this long, the phone is gone for good.
const GONE: Duration = Duration::from_secs(60);
const PATIENT: Duration = Duration::from_secs(30);
/// Only a tap ends it: they get this long to think.
const THINKING: Duration = Duration::from_secs(60);
/// The words show while they talk if a run takes no longer than this, as
/// often as this. (One still going on holds up the one that counts.)
const QUICK: Duration = Duration::from_millis(400);
const EVERY: usize = MIC_RATE as usize;
const LOOK: Duration = Duration::from_millis(20);

fn samples(d: Duration) -> usize {
    (d.as_secs_f32() * MIC_RATE as f32) as usize
}

/// The language as Whisper is to be told it.
fn known(code: &str) -> String {
    let code = code.split(['-', '_']).next().unwrap_or_default().to_lowercase();
    // (Norwegian has several.)
    let code = fsc_core::lang::find(&code).map_or(code, |l| l.code.into());
    // (It comes from a phone. One that whisper.cpp doesn't know would be a
    // wrong index there.)
    if !code.is_empty() && code.bytes().all(|b| b.is_ascii_lowercase()) && whisper_rs::get_lang_id(&code).is_some() { code } else { "auto".into() }
}

pub(crate) struct Ears {
    pub(crate) stt: Arc<Stt>,
    pub(crate) turn: Option<Shared>,
    pub(crate) env: ort::environment::Environment,
    pub(crate) pause: usize,
    pub(crate) longest: usize,
    pub(crate) nobody: usize,
    /// Held while it's heard: models aren't loaded meanwhile.
    #[allow(dead_code)]
    pub(crate) phone: Arc<()>,
}

impl Ears {
    /// Hear `from` on a thread of its own.
    pub(crate) fn start(self, vad: &Path, how: Afar, from: mpsc::Receiver<Piece>, say: Say) {
        let vad = vad.to_path_buf();
        let run = move || {
            let heard = Vad::load(&self.env, &vad).and_then(|vad| self.hear(vad, &how, &from, &say));
            match heard {
                Ok(Some(text)) => say(HeardAfar::Said(text)),
                Ok(None) => {}
                Err(e) => {
                    went_wrong(Problem::Hearing);
                    eprintln!("fsc: couldn't hear the phone: {e:#}");
                    say(HeardAfar::Failed(Unheard::Failed));
                }
            }
        };
        // (`say` went with it: the phone hears of it as it does when it's dropped.)
        if let Err(e) = std::thread::Builder::new().name("fsc-afar".into()).spawn(run) {
            eprintln!("fsc: couldn't hear the phone: {e}");
        }
    }

    /// What was said; `None`: nobody wants it any more.
    fn hear(&self, mut vad: Vad, how: &Afar, from: &mpsc::Receiver<Piece>, say: &Say) -> anyhow::Result<Option<String>> {
        let stt = &self.stt;
        let language = known(&how.language);
        if !stt.knows(&language) {
            say(HeardAfar::Failed(Unheard::OtherLanguage));
            return Ok(None);
        }
        let mut pcm: Vec<f32> = Vec::new();
        // How much of it has been looked at.
        let mut seen = 0;
        let (mut onset, mut start, mut last) = (Onset::default(), None, 0);
        let mut ender = Ender::new(self.turn.clone().filter(|_| how.ends));
        let mut run: Option<Ahead> = None;
        let mut shown = String::new();
        let (mut ended, mut came) = (false, Instant::now());
        let begin = |pcm: &[f32], of| Ahead::start_in(stt, &language, pcm, of);
        while !ended {
            match from.recv_timeout(LOOK) {
                Ok(Piece::Sound(more)) => {
                    pcm.extend(more);
                    came = Instant::now();
                }
                Ok(Piece::End) => ended = true,
                Err(RecvTimeoutError::Timeout) if came.elapsed() > GONE => return Ok(None),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => return Ok(None),
            }
            while pcm.len() - seen >= CHUNK {
                let p = vad.prob(&pcm[seen..seen + CHUNK])?;
                seen += CHUNK;
                if onset.step(p) && start.is_none() {
                    start = Some(seen.saturating_sub(ONSET_CHUNKS as usize * CHUNK));
                }
                if p >= VAD_ON {
                    last = seen;
                }
            }
            let Some(start) = start else {
                let wait = if how.patient { samples(PATIENT) } else { self.nobody };
                ended |= seen > wait;
                continue;
            };
            let silence = seen - last;
            let of = said(start, last, pcm.len());
            if let Some(text) = run.as_mut().and_then(Ahead::text).map(str::trim)
                && !text.is_empty()
                && text != shown
            {
                shown = text.into();
                say(HeardAfar::SoFar(turn_words::without_thinking(text, &language)));
            }
            let words = run.as_mut().filter(|r| r.of == of).and_then(Ahead::text).map(|t| turn_words::ending(t, &language));
            let mut transcribe = false;
            if how.ends {
                let step = ender.step(silence, self.pause, || pcm[start.max(pcm.len().saturating_sub(HEARS))..].to_vec(), words);
                transcribe = step.transcribe;
                ended |= step.done || seen - start > self.longest;
            } else {
                ended |= silence > samples(THINKING) || seen - start > samples(DICTATE_MAX);
            }
            if ended {
                break;
            }
            // What's new since the last run, and how long that took: a long
            // one isn't done again for every pause.
            let (going, new) = run.as_ref().map_or((false, last - start), |r| (r.heard.is_none(), last.saturating_sub(r.of.1)));
            let takes = stt.takes();
            let paused = silence >= PAD && (silence >= stt.ahead_after() || transcribe);
            let again = run.as_ref().is_none_or(|r| r.of != of) && (how.ends || new > 3 * samples(takes));
            // (Not while the last one is still at it.)
            let meanwhile = !going && silence < PAD && !takes.is_zero() && takes < QUICK && new >= EVERY;
            if paused && again || meanwhile {
                run = begin(&pcm, of);
            }
        }
        let Some(start) = start else { return Ok(Some(String::new())) };
        say(HeardAfar::Quiet);
        let of = said(start, last, pcm.len());
        let t0 = Instant::now();
        let text = match run.filter(|r| r.of == of).and_then(Ahead::wait) {
            Some((text, _)) => text?,
            None => stt.hear_in(&language, &pcm[of.0..of.1], &Default::default())?,
        };
        eprintln!(
            "fsc: heard {:.1}s of a phone's sound ({language}), {:.2}s after its end",
            (of.1 - of.0) as f32 / MIC_RATE as f32,
            t0.elapsed().as_secs_f32()
        );
        Ok(Some(turn_words::without_thinking(text.trim(), &language)))
    }
}
