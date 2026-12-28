//! What Parakeet (`parakeet`) and Cohere (`cohere`) have in common: how sound
//! is given to them, how words are taken apart, and how their files are run.

use anyhow::{Context, Result, anyhow};
use ort::session::{RunOptions, Session};
use rustfft::num_complex::Complex32;
use rustfft::{Fft, FftPlanner};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

/// What its numbers were made for.
const PRE_EMPHASIS: f32 = 0.97;
const FFT: usize = 512;
const FRAME: usize = 400;
const HOP: usize = 160;
pub const BANDS: usize = 128;

/// tokens.json: the pieces words are made of, and which two go together
/// first when a word is taken apart.
#[derive(serde::Deserialize)]
struct Tokens {
    pieces: Vec<String>,
    merges: Vec<(String, String)>,
}

pub struct Pieces {
    pieces: Vec<String>,
    numbers: HashMap<String, usize>,
    merges: HashMap<(String, String), usize>,
}

impl Pieces {
    pub fn read(file: &Path) -> Result<Self> {
        let read = std::fs::read_to_string(file).with_context(|| format!("reading {}", file.display()))?;
        let Tokens { pieces, merges } = serde_json::from_str(&read).with_context(|| format!("reading {}", file.display()))?;
        let numbers = pieces.iter().enumerate().map(|(i, p)| (p.clone(), i)).collect();
        let merges = merges.into_iter().enumerate().map(|(i, pair)| (pair, i)).collect();
        Ok(Self { pieces, numbers, merges })
    }

    pub fn len(&self) -> usize {
        self.pieces.len()
    }

    pub fn piece(&self, token: usize) -> &str {
        &self.pieces[token]
    }

    pub fn number(&self, piece: &str) -> Option<usize> {
        self.numbers.get(piece).copied()
    }

    /// `text` in the pieces the model writes it in.
    pub fn of(&self, text: &str) -> Vec<usize> {
        let mut pieces: Vec<String> = format!(" {text}").chars().map(|c| if c == ' ' { '▁'.to_string() } else { c.to_string() }).collect();
        loop {
            let pairs = pieces.windows(2).enumerate();
            let next = pairs.filter_map(|(i, p)| Some((*self.merges.get(&(p[0].clone(), p[1].clone()))?, i))).min();
            let Some((_, i)) = next else { break };
            let second = pieces.remove(i + 1);
            pieces[i].push_str(&second);
        }
        // A rare letter goes byte by byte, where there are pieces for that.
        let bytes = |p: &str| p.bytes().map(|b| self.number(&format!("<0x{b:02X}>"))).collect::<Option<Vec<_>>>();
        pieces.iter().flat_map(|p| self.number(p).map(|n| vec![n]).or_else(|| bytes(p)).unwrap_or_else(|| vec![0])).collect()
    }
}

/// A model from its file, for the CPU.
pub fn on_cpu(path: &Path, threads: usize) -> Result<Session> {
    let failed = |e: String| anyhow!("{e}");
    Session::builder(crate::onnx()?)?
        .with_auto_device(ort::session::builder::AutoDevicePolicy::PreferCPU)
        .map_err(|e| failed(e.to_string()))?
        .with_intra_threads(threads)
        .map_err(|e| failed(e.to_string()))?
        // Threads that wait without spinning leave a busy PC room.
        .with_config_entry("session.intra_op.allow_spinning", "0")
        .map_err(|e| failed(e.to_string()))?
        .commit_from_file(path)
        .with_context(|| format!("loading {}", path.display()))
}

/// The same for the graphics.
pub fn on_graphics(path: &Path) -> Result<Session> {
    let loading = || format!("loading {}", path.display());
    #[cfg(not(feature = "voice-gpu"))]
    return Err(anyhow!("built without the graphics for it")).with_context(loading);
    #[cfg(feature = "voice-gpu")]
    Session::builder(crate::onnx()?)?
        .with_intra_threads(1)
        .map_err(|e| anyhow!("{e}"))?
        .with_execution_providers([ort::ep::WebGPU::default().build().error_on_failure()])
        .map_err(|e| anyhow!("{e}"))?
        .commit_from_file(path)
        .with_context(loading)
}

/// For runs that give back the memory they worked in: a long question's
/// would stay for as long as fscd runs. A runtime without such memory refuses
/// to run so, which the first run finds out.
pub struct GivingBack {
    options: RunOptions,
    sure: bool,
}

impl GivingBack {
    pub fn new() -> Result<Self> {
        let mut options = RunOptions::new()?;
        options.set("memory.enable_memory_arena_shrinkage", "cpu:0")?;
        Ok(Self { options, sure: false })
    }

    pub fn run<T>(&mut self, mut run: impl FnMut(&RunOptions) -> Result<T>) -> Result<T> {
        let ran = run(&self.options);
        if ran.is_ok() || self.sure {
            self.sure = true;
            return ran;
        }
        let plain = RunOptions::new()?;
        // (Failing without them too, it isn't that.)
        let Ok(done) = run(&plain) else { return ran };
        (self.options, self.sure) = (plain, true);
        Ok(done)
    }
}

/// `text` is not to be changed into one of `known`: it's one already, or it's
/// a question ("Yes?" allows nothing).
pub fn settled(text: &str, language: &str, known: &[&str]) -> bool {
    use fsc_core::lang::{asks, is_word_char, lower};
    let plain = |s: &str| lower(s).chars().filter(|c| is_word_char(*c)).collect::<String>();
    let said = plain(text);
    text.contains(|c| asks(c, language)) || known.iter().any(|k| plain(k) == said)
}

/// `pcm` in pieces of at most `longest`, cut where it's quietest in the last
/// third or so of each: a recording may be minutes long.
pub fn parts(mut pcm: &[f32], longest: usize) -> Vec<&[f32]> {
    /// How long a quiet moment is.
    const QUIET: usize = 16_000 / 10;
    let mut parts = Vec::new();
    while pcm.len() > longest {
        let loud = |i: &usize| pcm[*i..*i + QUIET].iter().map(|s| s * s).sum::<f32>();
        let from = longest * 5 / 7;
        let cut = (from..longest - QUIET).step_by(QUIET / 2).min_by(|a, b| loud(a).total_cmp(&loud(b))).unwrap_or(from);
        let (part, rest) = pcm.split_at(cut + QUIET / 2);
        parts.push(part);
        pcm = rest;
    }
    parts.push(pcm);
    parts
}

/// How a word said on its own is written.
pub fn forms(word: &str) -> [String; 3] {
    let mut letters = word.chars();
    let capital: String = letters.next().into_iter().flat_map(char::to_uppercase).chain(letters).collect();
    [format!("{capital}."), capital, word.to_string()]
}

pub fn highest(weights: &[f32]) -> usize {
    weights.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i)
}

/// Turns sound into what the encoder takes: how loud each of 128 bands is
/// every 10 ms, compared with the rest of the clip.
pub struct Sound {
    fft: Arc<dyn Fft<f32>>,
    window: Vec<f32>,
    /// For each band, its first FFT bin and how much it takes of that and the
    /// following ones.
    bands: Vec<(usize, Vec<f32>)>,
}

impl Sound {
    pub fn new() -> Self {
        let window = (0..FRAME).map(|i| 0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / (FRAME - 1) as f64).cos()).map(|w| w as f32);
        Self { fft: FftPlanner::new().plan_fft_forward(FFT), window: window.collect(), bands: bands() }
    }

    /// `BANDS` rows of a number for each 10 ms, and how many that is.
    pub fn bands(&self, pcm: &[f32]) -> (Vec<f32>, usize) {
        let frames = (pcm.len() / HOP).max(1);
        let mut rows = vec![0.0; BANDS * frames];
        let sample = |i: isize| -> f32 {
            let at = |i: isize| usize::try_from(i).ok().and_then(|i| pcm.get(i)).copied().unwrap_or(0.0);
            // The first has none before it.
            if i == 0 { at(0) } else { at(i) - PRE_EMPHASIS * at(i - 1) }
        };
        let mut buf = vec![Complex32::default(); FFT];
        for frame in 0..frames {
            buf.fill(Complex32::default());
            // Each is around its time, the window in the middle of the FFT.
            let from = (frame * HOP) as isize - (FRAME / 2) as isize;
            for (i, w) in self.window.iter().enumerate() {
                let at = from + i as isize;
                // One past the end takes from the last, which isn't sound.
                let s = if at < pcm.len() as isize { sample(at) } else { 0.0 };
                buf[(FFT - FRAME) / 2 + i].re = s * w;
            }
            self.fft.process(&mut buf);
            for (band, (first, takes)) in self.bands.iter().enumerate() {
                let sum: f32 = takes.iter().zip(&buf[*first..]).map(|(w, c)| w * c.norm_sqr()).sum();
                rows[band * frames + frame] = (sum + 2f32.powi(-24)).ln();
            }
        }
        for row in rows.chunks_exact_mut(frames) {
            let mean = row.iter().sum::<f32>() / frames as f32;
            let spread = (row.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / (frames.max(2) - 1) as f32).sqrt() + 1e-5;
            row.iter_mut().for_each(|x| *x = (*x - mean) / spread);
        }
        (rows, frames)
    }
}

/// Bands spread as the ear hears, up to 8 kHz (Slaney's mel scale).
fn bands() -> Vec<(usize, Vec<f32>)> {
    const KNEE: f64 = 1000.0;
    let step = 6.4f64.ln() / 27.0;
    let mel = |hz: f64| if hz < KNEE { hz * 3.0 / 200.0 } else { 15.0 + (hz / KNEE).ln() / step };
    let hz = |mel: f64| if mel < 15.0 { mel * 200.0 / 3.0 } else { KNEE * ((mel - 15.0) * step).exp() };
    let edges: Vec<f64> = (0..BANDS + 2).map(|i| hz(mel(8000.0) * i as f64 / (BANDS + 1) as f64)).collect();
    let bin = 16_000.0 / FFT as f64;
    edges
        .windows(3)
        .map(|e| {
            let takes = |i: usize| {
                let f = i as f64 * bin;
                ((f - e[0]) / (e[1] - e[0])).min((e[2] - f) / (e[2] - e[1])).max(0.0) * 2.0 / (e[2] - e[0])
            };
            let first = (0..=FFT / 2).find(|i| takes(*i) > 0.0).unwrap_or(0);
            (first, (first..=FFT / 2).map(takes).take_while(|w| *w > 0.0).map(|w| w as f32).collect())
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tone_is_in_its_band() {
        let sound = Sound::new();
        assert_eq!(sound.bands.len(), BANDS);
        assert!(sound.bands.iter().all(|(_, takes)| !takes.is_empty()));
        // A second of 1 kHz, then one of 3 kHz: each is loudest where it's higher up or lower down.
        let tone = |hz: f32| (0..16_000).map(move |i| 0.3 * (std::f32::consts::TAU * hz * i as f32 / 16_000.0).sin());
        let pcm: Vec<f32> = tone(1000.0).chain(tone(3000.0)).collect();
        let (rows, frames) = sound.bands(&pcm);
        assert_eq!((rows.len(), frames), (BANDS * 200, 200));
        let band = |hz: f32| sound.bands.iter().position(|(first, takes)| *first + takes.len() / 2 >= (hz / 31.25) as usize).unwrap();
        let at = |band: usize, frame: usize| rows[band * frames + frame];
        assert!(at(band(1000.0), 50) > at(band(1000.0), 150) + 1.0);
        assert!(at(band(3000.0), 150) > at(band(3000.0), 50) + 1.0);
        // Nothing at all is no trouble.
        assert_eq!(sound.bands(&[]).1, 1);
        assert!(sound.bands(&[0.0; 1600]).0.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn long_speech_is_cut_where_its_quiet() {
        let longest = 16_000 * 35;
        let mut pcm = vec![0.5; 16_000 * 80];
        pcm[16_000 * 30..16_000 * 30 + 3200].fill(0.0);
        let cut: Vec<usize> = parts(&pcm, longest).iter().map(|p| p.len()).collect();
        assert!((16_000 * 30..16_000 * 30 + 3200).contains(&cut[0]), "{cut:?}");
        assert!(cut.iter().all(|n| *n <= longest) && cut.iter().sum::<usize>() == pcm.len(), "{cut:?}");
        assert_eq!(parts(&pcm[..longest], longest).len(), 1);
        assert_eq!(parts(&[], longest).len(), 1);
    }

    #[test]
    #[ignore = "needs ONNX Runtime"]
    fn a_runtime_that_keeps_its_memory_will_do() {
        crate::onnx().unwrap();
        // It refuses the first options, and takes the plain ones from then on.
        let (mut giving, mut runs) = (GivingBack::new().unwrap(), 0);
        let mut refuse = |giving: &mut GivingBack, which: &[u32]| {
            giving.run(|_| {
                runs += 1;
                if which.contains(&runs) { Err(anyhow!("refused")) } else { Ok(()) }
            })
        };
        assert!(refuse(&mut giving, &[1, 2]).is_err(), "it isn't that");
        assert!(refuse(&mut giving, &[3]).is_ok());
        assert!(refuse(&mut giving, &[5]).is_err());
        assert_eq!(runs, 5);
    }

    #[test]
    fn a_question_or_an_answer_heard_right_is_left_alone() {
        for (text, language) in [("Yes?", "en"), ("네?", "ko"), ("Ναι;", "el"), ("はい？", "ja"), ("نعم؟", "ar")] {
            assert!(settled(text, language, &[]), "{text}");
        }
        for (text, language) in [("はい。", "ja"), ("Oui.", "fr"), ("No problem.", "en"), ("没关系。", "zh"), ("Không sao.", "vi"), ("大丈夫。", "ja")] {
            assert!(settled(text, language, &crate::stt::said_alone(language, false)), "{text}");
        }
        assert!(!settled("Ui.", "fr", &crate::stt::said_alone("fr", false)));
    }

    #[test]
    fn a_word_alone_may_be_written_three_ways() {
        assert_eq!(forms("évidemment"), ["Évidemment.", "Évidemment", "évidemment"]);
    }
}
