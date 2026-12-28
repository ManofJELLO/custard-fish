//! Speech to text with Parakeet Ultra (Moondream's further training of
//! NVIDIA's Parakeet TDT 0.6B v3). It hears most European languages as well as
//! whisper's big model does, on the graphics in half the time and on the CPU
//! too in well under a second.
//!
//! An encoder turns the sound into a row of 1024 numbers every 80 ms. The
//! writer then goes along them: at each it writes a token (a piece of a word)
//! or none, and says how far to go on. It can't be told the language, or what
//! to expect, so a lone "oui" may come out as "Ui": see `known`.

use crate::supertonic::On;
use anyhow::{Context, Result, anyhow, ensure};
use ort::session::{RunOptions, Session};
use ort::value::Tensor;
use rustfft::num_complex::Complex32;
use rustfft::{Fft, FftPlanner};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Numbers the encoder gives for each step, and the writer's memory is made of.
const HEARD: usize = 1024;
const MEMORY: usize = 640;
/// How far on the writer may go at once: 0 to 4 steps.
const STRIDES: usize = 5;
/// The most tokens for one step.
const MOST_AT_ONCE: usize = 10;

/// A known answer (`known`) is taken when the sound is at most this much less
/// likely to be it (a natural logarithm) than what was heard. On 1145 real
/// yeses and noes in 9 languages, single words cut out of sentences, 56% were
/// understood then (whisper small: 53%, without this: 48%), and of 1800 other
/// words 1% were taken for one, as with whisper.
const AS_GOOD: f32 = 1.0;
/// Only what's this short is compared with them.
const FEW_WORDS: usize = 2;
const BRIEF: usize = 16_000 * 4;
/// How many of them are looked at closely.
const CLOSE: usize = 10;

/// What its numbers were made for.
const PRE_EMPHASIS: f32 = 0.97;
const FFT: usize = 512;
const FRAME: usize = 400;
const HOP: usize = 160;
const BANDS: usize = 128;

/// tokens.json: the pieces words are made of, and which two go together
/// first when a word is taken apart.
#[derive(serde::Deserialize)]
struct Tokens {
    pieces: Vec<String>,
    merges: Vec<(String, String)>,
}

/// Where the writer is: what it remembers of the tokens so far, and what
/// that makes it expect.
#[derive(Clone)]
struct Written {
    memory: [Vec<f32>; 2],
    expects: Vec<f32>,
}

/// A known answer, ready to be compared.
struct Known {
    text: String,
    tokens: Vec<usize>,
    /// What the writer expects before each of its tokens and after the last.
    expects: Vec<f32>,
}

pub struct Parakeet {
    dir: PathBuf,
    encoder: Session,
    /// Where that runs. (The rest is small, and always on the CPU.)
    on: On,
    predict: Session,
    join: Session,
    options: RunOptions,
    pieces: Vec<String>,
    numbers: HashMap<String, usize>,
    merges: HashMap<(String, String), usize>,
    sound: Sound,
    /// Nothing written yet.
    start: Written,
    known: HashMap<String, Arc<Known>>,
}

/// The encoder in `dir`, which does nearly all the work.
fn encoder(dir: &Path, on: On) -> Result<Session> {
    let path = dir.join(fsc_core::models::parakeet_encoder(on == On::Graphics));
    if on == On::Cpu {
        return session(&path, crate::cpu::hearing_threads());
    }
    let loading = || format!("loading {}", path.display());
    #[cfg(not(feature = "voice-gpu"))]
    return Err(anyhow!("built without the graphics for it")).with_context(loading);
    #[cfg(feature = "voice-gpu")]
    Session::builder(crate::onnx()?)?
        .with_intra_threads(1)
        .map_err(|e| anyhow!("{e}"))?
        .with_execution_providers([ort::ep::WebGPU::default().build().error_on_failure()])
        .map_err(|e| anyhow!("{e}"))?
        .commit_from_file(&path)
        .with_context(loading)
}

/// A model from its file, for the CPU.
fn session(path: &Path, threads: usize) -> Result<Session> {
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

impl Parakeet {
    /// The model in `dir`, to run there.
    pub fn load(dir: &Path, on: On) -> Result<Self> {
        let [predict, join, tokens] = fsc_core::models::PARAKEET_FILES.map(|f| dir.join(f));
        let read = std::fs::read_to_string(&tokens).with_context(|| format!("reading {}", tokens.display()))?;
        let Tokens { pieces, merges } = serde_json::from_str(&read).with_context(|| format!("reading {}", tokens.display()))?;
        let numbers = pieces.iter().enumerate().map(|(i, p)| (p.clone(), i)).collect();
        let merges = merges.into_iter().enumerate().map(|(i, pair)| (pair, i)).collect();
        // What it works in is given back after each run: a long question's
        // would stay for as long as fscd runs.
        let mut options = RunOptions::new()?;
        options.set("memory.enable_memory_arena_shrinkage", "cpu:0")?;
        let mut all = Self {
            dir: dir.to_path_buf(),
            encoder: encoder(dir, on)?,
            on,
            predict: session(&predict, 1)?,
            join: session(&join, 1)?,
            options,
            pieces,
            numbers,
            merges,
            sound: Sound::new(),
            start: Written { memory: [vec![0.0; 2 * MEMORY], vec![0.0; 2 * MEMORY]], expects: Vec::new() },
            known: HashMap::new(),
        };
        all.start = all.write(&all.start.clone(), all.pieces.len())?;
        Ok(all)
    }

    /// What's said in `pcm` (mono, 16 kHz). `known`: what may well be said on
    /// its own there, as "yes" may: see `AS_GOOD`. An error once `stop` is set.
    pub fn hear(&mut self, pcm: &[f32], known: &[&str], stop: &AtomicBool) -> Result<String> {
        let wanted = || if stop.load(Ordering::Relaxed) { Err(anyhow!("not wanted any more")) } else { Ok(()) };
        wanted()?;
        let heard = match self.encode(pcm) {
            // The graphics can go at any time: a driver that restarts, a
            // laptop that wakes up, a game that takes all of its memory.
            Err(e) if self.on == On::Graphics => {
                eprintln!("fsc: Parakeet has trouble with the graphics: {e:#}");
                self.recover()?;
                self.encode(pcm)?
            }
            heard => heard?,
        };
        wanted()?;
        let tokens = self.greedy(&heard, stop)?;
        let text = self.text(&tokens);
        let words = text.split_whitespace().count();
        if known.is_empty() || pcm.len() > BRIEF || !(1..=FEW_WORDS).contains(&words) {
            return Ok(text);
        }
        wanted()?;
        Ok(self.likeliest(&heard, &tokens, known)?.unwrap_or(text))
    }

    /// Go on with the CPU, or afresh on the graphics without the file for that.
    fn recover(&mut self) -> Result<()> {
        let on = if fsc_core::models::parakeet_ready(&self.dir, false) { On::Cpu } else { On::Graphics };
        self.encoder = encoder(&self.dir, on)?;
        self.on = on;
        Ok(())
    }

    /// `HEARD` numbers for every 80 ms.
    fn encode(&mut self, pcm: &[f32]) -> Result<Vec<f32>> {
        let (bands, frames) = self.sound.bands(pcm);
        let inputs = ort::inputs![
            "audio_signal" => Tensor::from_array(([1, BANDS, frames], bands))?,
            "length" => Tensor::from_array(([1], vec![frames as i64]))?,
        ];
        let out = self.encoder.run_with_options(inputs, &self.options)?;
        let (shape, data) = out["outputs"].try_extract_tensor::<f32>()?;
        ensure!(shape.len() == 3 && shape[1] as usize == HEARD, "the encoder gave {shape:?}");
        let steps = shape[2] as usize;
        let used = (out["encoded_lengths"].try_extract_tensor::<i64>()?.1[0].max(0) as usize).min(steps);
        let mut heard = vec![0.0; used * HEARD];
        for (t, step) in heard.as_chunks_mut::<HEARD>().0.iter_mut().enumerate() {
            for (i, v) in step.iter_mut().enumerate() {
                *v = data[i * steps + t];
            }
        }
        Ok(heard)
    }

    /// `token` is written after `before`.
    fn write(&mut self, before: &Written, token: usize) -> Result<Written> {
        let memory = |m: &Vec<f32>| Tensor::from_array(([2, 1, MEMORY], m.clone()));
        let inputs = ort::inputs![
            "targets" => Tensor::from_array(([1, 1], vec![token as i32]))?,
            "input_states_1" => memory(&before.memory[0])?,
            "input_states_2" => memory(&before.memory[1])?,
        ];
        let out = self.predict.run(inputs)?;
        let vec = |name: &str| anyhow::Ok(out[name].try_extract_tensor::<f32>()?.1.to_vec());
        Ok(Written { memory: [vec("output_states_1")?, vec("output_states_2")?], expects: vec("heard_words")? })
    }

    /// For each step of `heard` and each of `expects`: how much speaks for
    /// each token, for none, and for each stride.
    fn weigh(&mut self, heard: &[f32], expects: &[f32]) -> Result<Vec<f32>> {
        let (steps, n) = (heard.len() / HEARD, expects.len() / MEMORY);
        let mut turned = vec![0.0; heard.len()];
        for (t, step) in heard.as_chunks::<HEARD>().0.iter().enumerate() {
            for (i, v) in step.iter().enumerate() {
                turned[i * steps + t] = *v;
            }
        }
        let inputs = ort::inputs![
            "encoder_outputs" => Tensor::from_array(([1, HEARD, steps], turned))?,
            "heard_words" => Tensor::from_array(([1, n, MEMORY], expects.to_vec()))?,
        ];
        let out = self.join.run(inputs)?;
        let (shape, data) = out["outputs"].try_extract_tensor::<f32>()?;
        ensure!(data.len() == steps * n * (self.pieces.len() + 1 + STRIDES), "the writer gave {shape:?}");
        Ok(data.to_vec())
    }

    /// Write down what's heard, the likeliest token at each step.
    fn greedy(&mut self, heard: &[f32], stop: &AtomicBool) -> Result<Vec<usize>> {
        let none = self.pieces.len();
        let steps = heard.len() / HEARD;
        let (mut at, mut here) = (0, 0);
        let mut written = self.start.clone();
        let mut tokens = Vec::new();
        while at < steps {
            ensure!(!stop.load(Ordering::Relaxed), "not wanted any more");
            let weights = self.weigh(&heard[at * HEARD..(at + 1) * HEARD], &written.expects)?;
            let (token, mut stride) = (highest(&weights[..=none]), highest(&weights[none + 1..]));
            if token != none {
                written = self.write(&written, token)?;
                tokens.push(token);
                here += 1;
            }
            if token == none || here >= MOST_AT_ONCE {
                stride = stride.max(1);
            }
            if stride > 0 {
                here = 0;
            }
            at += stride;
        }
        Ok(tokens)
    }

    fn text(&self, tokens: &[usize]) -> String {
        // "<unk>" and the like say nothing.
        let pieces = tokens.iter().map(|t| self.pieces[*t].as_str()).filter(|p| !(p.starts_with('<') && p.ends_with('>') && p.len() > 2));
        pieces.collect::<String>().replace('▁', " ").trim().to_string()
    }

    /// The one of `known` that's as good as what was heard (`tokens`), if any is.
    fn likeliest(&mut self, heard: &[f32], tokens: &[usize], known: &[&str]) -> Result<Option<String>> {
        let none = self.pieces.len();
        let first = Weights::new(self.weigh(heard, &self.start.expects.clone())?, 1, none);
        let steps = heard.len() / HEARD;
        // All start alike, so how likely their first token is anywhere says
        // which are worth a closer look.
        let mut close = Vec::new();
        for word in known {
            for form in forms(word) {
                let known = self.know(form)?;
                let best = known.tokens.first().map(|t| (0..steps).map(|s| first.token(s, 0, *t)).fold(f32::MIN, f32::max));
                close.extend(best.map(|b| (b, known)));
            }
        }
        close.sort_by(|a, b| b.0.total_cmp(&a.0));
        close.truncate(CLOSE);
        let mut best: Option<(f32, String)> = None;
        for (_, known) in close {
            let how = self.likely(heard, &known.tokens, &known.expects)?;
            if best.as_ref().is_none_or(|(b, _)| how > *b) {
                best = Some((how, known.text.clone()));
            }
        }
        let expects = self.expected(tokens)?;
        let as_heard = self.likely(heard, tokens, &expects)?;
        Ok(best.filter(|(how, _)| *how >= as_heard - AS_GOOD).map(|(_, text)| text))
    }

    /// How likely (its logarithm) `heard` is to be written as `tokens`, over
    /// every way of spreading them out in time.
    fn likely(&mut self, heard: &[f32], tokens: &[usize], expects: &[f32]) -> Result<f32> {
        let none = self.pieces.len();
        let steps = heard.len() / HEARD;
        let n = tokens.len() + 1;
        let weights = Weights::new(self.weigh(heard, expects)?, n, none);
        // By step and by how many are written, the likelihood of being there.
        let mut there = vec![f32::NEG_INFINITY; (steps + STRIDES) * n];
        there[0] = 0.0;
        for at in 0..steps {
            for written in 0..n {
                let so_far = there[at * n + written];
                if so_far == f32::NEG_INFINITY {
                    continue;
                }
                for stride in 0..STRIDES {
                    let go = so_far + weights.stride(at, written, stride);
                    let stay = &mut there[(at + stride.max(1)) * n + written];
                    *stay = either(*stay, go + weights.token(at, written, none));
                    if let Some(token) = tokens.get(written) {
                        let on = &mut there[(at + stride) * n + written + 1];
                        *on = either(*on, go + weights.token(at, written, *token));
                    }
                }
            }
        }
        Ok((steps..steps + STRIDES).map(|at| there[at * n + n - 1]).fold(f32::NEG_INFINITY, either))
    }

    /// `Known::expects` for these.
    fn expected(&mut self, tokens: &[usize]) -> Result<Vec<f32>> {
        let mut written = self.start.clone();
        let mut expects = written.expects.clone();
        for token in tokens {
            written = self.write(&written, *token)?;
            expects.extend_from_slice(&written.expects);
        }
        Ok(expects)
    }

    fn know(&mut self, text: String) -> Result<Arc<Known>> {
        if let Some(known) = self.known.get(&text) {
            return Ok(known.clone());
        }
        let tokens = self.tokens(&text);
        let known = Arc::new(Known { text: text.clone(), expects: self.expected(&tokens)?, tokens });
        self.known.insert(text, known.clone());
        Ok(known)
    }

    /// `text` in the pieces the model writes it in.
    fn tokens(&self, text: &str) -> Vec<usize> {
        let mut pieces: Vec<String> = format!(" {text}").chars().map(|c| if c == ' ' { '▁'.to_string() } else { c.to_string() }).collect();
        loop {
            let pairs = pieces.windows(2).enumerate();
            let next = pairs.filter_map(|(i, p)| Some((*self.merges.get(&(p[0].clone(), p[1].clone()))?, i))).min();
            let Some((_, i)) = next else { break };
            let second = pieces.remove(i + 1);
            pieces[i].push_str(&second);
        }
        pieces.iter().map(|p| self.numbers.get(p).copied().unwrap_or(0)).collect()
    }
}

/// How a word said on its own is written.
fn forms(word: &str) -> [String; 3] {
    let mut letters = word.chars();
    let capital: String = letters.next().into_iter().flat_map(char::to_uppercase).chain(letters).collect();
    [format!("{capital}."), capital, word.to_string()]
}

fn highest(weights: &[f32]) -> usize {
    weights.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i)
}

/// The logarithm of one likelihood or the other.
fn either(a: f32, b: f32) -> f32 {
    let (more, less) = if a > b { (a, b) } else { (b, a) };
    if less == f32::NEG_INFINITY { more } else { more + (less - more).exp().ln_1p() }
}

/// What `weigh` gave, as likelihoods (their logarithms).
struct Weights {
    all: Vec<f32>,
    /// What the tokens and the strides at each place add up to.
    sums: Vec<[f32; 2]>,
    n: usize,
    none: usize,
}

impl Weights {
    fn new(all: Vec<f32>, n: usize, none: usize) -> Self {
        let sum = |w: &[f32]| {
            let most = w.iter().copied().fold(f32::MIN, f32::max);
            most + w.iter().map(|x| (x - most).exp()).sum::<f32>().ln()
        };
        let sums = all.chunks_exact(none + 1 + STRIDES).map(|w| [sum(&w[..=none]), sum(&w[none + 1..])]).collect();
        Self { all, sums, n, none }
    }

    fn token(&self, step: usize, written: usize, token: usize) -> f32 {
        let place = step * self.n + written;
        self.all[place * (self.none + 1 + STRIDES) + token] - self.sums[place][0]
    }

    fn stride(&self, step: usize, written: usize, stride: usize) -> f32 {
        let place = step * self.n + written;
        self.all[place * (self.none + 1 + STRIDES) + self.none + 1 + stride] - self.sums[place][1]
    }
}

/// Turns sound into what the encoder takes: how loud each of 128 bands is
/// every 10 ms, compared with the rest of the clip.
struct Sound {
    fft: Arc<dyn Fft<f32>>,
    window: Vec<f32>,
    /// For each band, its first FFT bin and how much it takes of that and the
    /// following ones.
    bands: Vec<(usize, Vec<f32>)>,
}

impl Sound {
    fn new() -> Self {
        let window = (0..FRAME).map(|i| 0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / (FRAME - 1) as f64).cos()).map(|w| w as f32);
        Self { fft: FftPlanner::new().plan_fft_forward(FFT), window: window.collect(), bands: bands() }
    }

    /// `BANDS` rows of a number for each 10 ms, and how many that is.
    fn bands(&self, pcm: &[f32]) -> (Vec<f32>, usize) {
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
    fn a_word_alone_may_be_written_three_ways() {
        assert_eq!(forms("évidemment"), ["Évidemment.", "Évidemment", "évidemment"]);
    }

    #[test]
    fn likelihoods_add_up() {
        assert!((either(0.5f32.ln(), 0.25f32.ln()) - 0.75f32.ln()).abs() < 1e-6);
        assert_eq!(either(f32::NEG_INFINITY, -2.0), -2.0);
        assert_eq!(either(f32::NEG_INFINITY, f32::NEG_INFINITY), f32::NEG_INFINITY);
    }

    /// `FSC_CLIPS` lists files of raw f32 at 16 kHz: a language and a path on
    /// each line. Prints what's heard, for comparing with the makers' way.
    /// `FSC_ON=gpu`, with the feature voice-gpu, has the graphics do it.
    #[test]
    #[ignore = "needs Parakeet, and clips"]
    fn hears_clips() {
        let dir = fsc_core::models::parakeet_path(&Default::default()).unwrap();
        let t = std::time::Instant::now();
        let on = if std::env::var("FSC_ON").is_ok_and(|on| on == "gpu") { On::Graphics } else { On::Cpu };
        let mut p = Parakeet::load(&dir, on).unwrap();
        println!("loaded in {:.2}s", t.elapsed().as_secs_f32());
        let (mut spent, mut said) = (0.0, 0.0);
        for line in std::fs::read_to_string(std::env::var("FSC_CLIPS").unwrap()).unwrap().lines() {
            let (language, path) = line.split_once('\t').unwrap();
            let pcm: Vec<f32> = std::fs::read(path).unwrap().as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
            let known = crate::stt::said_alone(language, false);
            let t = std::time::Instant::now();
            let text = p.hear(&pcm, &known, &AtomicBool::new(false)).unwrap();
            let took = t.elapsed().as_secs_f32();
            spent += took;
            said += pcm.len() as f32 / 16_000.0;
            println!("HEARD\t{path}\t{took:.3}\t{text}");
        }
        println!("{said:.0}s of speech in {spent:.1}s");
        if let Ok(s) = std::fs::read_to_string("/proc/self/status") {
            println!("{}", s.lines().filter(|l| l.starts_with("VmRSS") || l.starts_with("VmHWM")).collect::<Vec<_>>().join("  "));
        }
    }
}
