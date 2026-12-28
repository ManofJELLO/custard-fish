//! The visualiser: the popup's (`fsc_look::viz`), fed with what the phone
//! hears and says.

use std::collections::VecDeque;
use std::sync::{Mutex, MutexGuard};
use std::time::Instant;

use fsc_core::Phase;
use fsc_core::config::UiConfig;
use fsc_look::spectrum::Analyzer;
use fsc_look::viz::Viz;

/// What the assistant is doing, as far as the bars go.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum Doing {
    Nothing,
    Listening,
    Thinking,
    /// Waiting for them to allow something.
    Asking,
    Speaking,
    /// What was going on is held, and may go on.
    Held,
}

/// So much of a sound is looked at at a time.
const LOOKED_AT: usize = 1024;

#[derive(uniffi::Object)]
pub struct Bars(Mutex<Inner>);

struct Inner {
    viz: Viz,
    analyzer: Analyzer,
    /// What's to be said, piece by piece: it's there before it's heard.
    pieces: VecDeque<Piece>,
    /// The first piece is being heard since then, from this far into it (s).
    playing: Option<(Instant, f64)>,
    /// The last of the microphone's sound.
    mic: Vec<f32>,
}

struct Piece {
    id: String,
    rate: u32,
    sound: Vec<f32>,
}

fn samples(pcm: &[u8]) -> impl Iterator<Item = f32> + '_ {
    pcm.as_chunks().0.iter().map(|b| f32::from(i16::from_le_bytes(*b)) / 32768.0)
}

#[uniffi::export]
impl Bars {
    #[uniffi::constructor]
    pub fn new() -> Self {
        let viz = Viz::new(&UiConfig::default());
        Self(Mutex::new(Inner { viz, analyzer: Analyzer::default(), pieces: VecDeque::new(), playing: None, mic: Vec::new() }))
    }

    /// The microphone's next bit: 16 bits, mono.
    pub fn hear(&self, pcm: Vec<u8>, rate: u32) {
        let mut i = self.lock();
        if i.viz.phase != Phase::Listening {
            return;
        }
        i.mic.extend(samples(&pcm));
        let old = i.mic.len().saturating_sub(LOOKED_AT);
        i.mic.drain(..old);
        let Inner { viz, analyzer, mic, .. } = &mut *i;
        viz.set_spectrum(Some(analyzer.analyze(mic, rate)));
    }

    /// More of the piece `id` that's going to be said.
    pub fn say(&self, id: String, pcm: Vec<u8>, rate: u32) {
        let mut i = self.lock();
        match i.pieces.iter_mut().find(|p| p.id == id) {
            Some(p) => {
                p.rate = rate;
                p.sound.extend(samples(&pcm));
            }
            None => i.pieces.push_back(Piece { id, rate, sound: samples(&pcm).collect() }),
        }
    }

    /// The piece `id` can be heard now, from its beginning. (Android may say so
    /// before it has handed over any of it.)
    pub fn begins(&self, id: String) {
        let mut i = self.lock();
        match i.pieces.iter().position(|p| p.id == id) {
            Some(at) => drop(i.pieces.drain(..at)),
            None => {
                i.pieces.clear();
                i.pieces.push_back(Piece { id, rate: 0, sound: Vec::new() });
            }
        }
        i.playing = Some((Instant::now(), 0.0));
    }

    /// Nothing more of what was being said.
    pub fn forget(&self) {
        let mut i = self.lock();
        i.pieces.clear();
        i.playing = None;
    }

    pub fn doing(&self, what: Doing) {
        let mut i = self.lock();
        let phase = match what {
            Doing::Nothing | Doing::Held => Phase::Idle,
            Doing::Listening => Phase::Listening,
            Doing::Thinking => Phase::Thinking,
            Doing::Asking => Phase::Asking,
            Doing::Speaking => Phase::Speaking,
        };
        if matches!(what, Doing::Nothing | Doing::Listening) {
            i.pieces.clear();
            i.playing = None;
        }
        if i.viz.phase == phase {
            return;
        }
        // Held, a piece stands still; then it goes on from there.
        let spoke = i.viz.phase == Phase::Speaking;
        i.playing = i.playing.map(|(since, from)| (Instant::now(), from + if spoke { since.elapsed().as_secs_f64() } else { 0.0 }));
        // The two differ in loudness by far.
        i.analyzer.reset();
        i.mic.clear();
        i.viz.phase = phase;
        // (With nothing heard yet it makes a motion up.)
        i.viz.set_spectrum(matches!(what, Doing::Listening | Doing::Speaking).then(Vec::new));
    }

    /// `seconds` later: how high each bar is (0 to 1), or none at all when
    /// nothing moves any more.
    pub fn frame(&self, seconds: f32) -> Vec<f32> {
        let mut i = self.lock();
        if i.viz.phase == Phase::Speaking
            && let Some((since, from)) = i.playing
        {
            let Inner { viz, analyzer, pieces, .. } = &mut *i;
            let at = from + since.elapsed().as_secs_f64();
            let now = pieces.front().map(|p| {
                let end = ((at * f64::from(p.rate)) as usize).min(p.sound.len());
                analyzer.analyze(&p.sound[end.saturating_sub(LOOKED_AT)..end], p.rate)
            });
            viz.set_spectrum(Some(now.unwrap_or_default()));
        }
        i.viz.tick(seconds.min(0.1), 0.0);
        if i.viz.still() { Vec::new() } else { i.viz.levels().to_vec() }
    }
}

impl Default for Bars {
    fn default() -> Self {
        Self::new()
    }
}

impl Bars {
    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hum(rate: u32, ms: usize) -> Vec<u8> {
        let n = rate as usize * ms / 1000;
        (0..n).flat_map(|i| (((i as f32 * 400.0 * std::f32::consts::TAU / rate as f32).sin() * 9000.0) as i16).to_le_bytes()).collect()
    }

    fn highest(b: &Bars) -> f32 {
        (0..20).map(|_| b.frame(0.016).into_iter().fold(0.0, f32::max)).fold(0.0, f32::max)
    }

    #[test]
    fn the_bars_follow_what_is_heard() {
        let b = Bars::new();
        assert!(b.frame(0.016).is_empty());
        b.doing(Doing::Listening);
        assert!(highest(&b) < 0.05, "nothing's been said");
        b.hear(hum(16000, 100), 16000);
        assert!(highest(&b) > 0.5);
        b.doing(Doing::Nothing);
        (0..200).for_each(|_| drop(b.frame(0.016)));
        assert!(b.frame(0.016).is_empty());
    }

    #[test]
    fn what_is_said_is_shown_when_it_can_be_heard() {
        let b = Bars::new();
        b.doing(Doing::Speaking);
        // The first is silent, and the second isn't.
        b.say("1".into(), vec![0; 48000], 24000);
        b.say("2".into(), hum(24000, 500), 24000);
        b.begins("1".into());
        std::thread::sleep(std::time::Duration::from_millis(30));
        assert!(highest(&b) < 0.05);
        b.begins("2".into());
        std::thread::sleep(std::time::Duration::from_millis(60));
        assert!(highest(&b) > 0.5);
        // One that's heard before any of it was handed over.
        b.begins("3".into());
        b.say("3".into(), vec![0; 4800], 24000);
        b.say("4".into(), hum(24000, 500), 24000);
        (0..60).for_each(|_| drop(b.frame(0.016)));
        assert!(highest(&b) < 0.05, "still the one before");
        b.begins("5".into());
        b.say("5".into(), hum(24000, 500), 24000);
        std::thread::sleep(std::time::Duration::from_millis(60));
        assert!(highest(&b) > 0.5);
        // Held, and going on.
        b.doing(Doing::Held);
        (0..200).for_each(|_| drop(b.frame(0.016)));
        assert!(b.frame(0.016).is_empty());
        b.doing(Doing::Speaking);
        assert!(highest(&b) > 0.5);
    }
}
