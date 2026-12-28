//! Speech to text with Parakeet Ultra (Moondream's further training of
//! NVIDIA's Parakeet TDT 0.6B v3). It hears most European languages as well as
//! whisper's big model does, on the graphics in half the time and on the CPU
//! too in well under a second.
//!
//! An encoder turns the sound into a row of 1024 numbers every 80 ms. The
//! writer then goes along them: at each it writes a token (a piece of a word)
//! or none, and says how far to go on. It can't be told the language, or what
//! to expect, so a lone "oui" may come out as "Ui": see `known`.

use crate::hearing::{BANDS, GivingBack, Pieces, Sound, forms, highest, on_cpu, on_graphics, parts, settled};
use crate::supertonic::On;
use fsc_core::models::Ear;
use anyhow::{Result, anyhow, ensure};
use ort::session::Session;
use ort::value::Tensor;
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

/// It takes more at once, but the memory for that grows with the square of it.
const LONGEST: usize = 16_000 * 60;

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
    options: GivingBack,
    pieces: Pieces,
    sound: Sound,
    /// Nothing written yet.
    start: Written,
    known: HashMap<String, Arc<Known>>,
}

/// The encoder in `dir`, which does nearly all the work.
fn encoder(dir: &Path, on: On) -> Result<Session> {
    let path = dir.join(Ear::Parakeet.encoder(on == On::Graphics));
    if on == On::Cpu {
        return on_cpu(&path, crate::cpu::hearing_threads());
    }
    on_graphics(&path)
}

impl Parakeet {
    /// The model in `dir`, to run there.
    pub fn load(dir: &Path, on: On) -> Result<Self> {
        let [predict, join, tokens] = fsc_core::models::PARAKEET_FILES.map(|f| dir.join(f));
        let mut all = Self {
            dir: dir.to_path_buf(),
            encoder: encoder(dir, on)?,
            on,
            predict: on_cpu(&predict, 1)?,
            join: on_cpu(&join, 1)?,
            options: GivingBack::new()?,
            pieces: Pieces::read(&tokens)?,
            sound: Sound::new(),
            start: Written { memory: [vec![0.0; 2 * MEMORY], vec![0.0; 2 * MEMORY]], expects: Vec::new() },
            known: HashMap::new(),
        };
        all.start = all.write(&all.start.clone(), all.pieces.len())?;
        Ok(all)
    }

    /// Where the encoder runs now.
    pub fn on(&self) -> On {
        self.on
    }

    /// What's said in `pcm` (mono, 16 kHz). `known`: what may well be said on
    /// its own there, as "yes" may: see `AS_GOOD`. An error once `stop` is set.
    pub fn hear(&mut self, pcm: &[f32], known: &[&str], stop: &AtomicBool) -> Result<String> {
        let known = if pcm.len() <= BRIEF { known } else { &[] };
        let mut said = parts(pcm, LONGEST).into_iter().map(|part| self.hear_part(part, known, stop)).collect::<Result<Vec<_>>>()?;
        said.retain(|s| !s.is_empty());
        Ok(said.join(" "))
    }

    fn hear_part(&mut self, pcm: &[f32], known: &[&str], stop: &AtomicBool) -> Result<String> {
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
        // (None of its languages has a question mark of its own.)
        if known.is_empty() || !(1..=FEW_WORDS).contains(&words) || settled(&text, "", known) {
            return Ok(text);
        }
        wanted()?;
        Ok(self.likeliest(&heard, &tokens, known)?.unwrap_or(text))
    }

    /// Go on with the CPU, or afresh on the graphics without the file for that.
    fn recover(&mut self) -> Result<()> {
        let on = if Ear::Parakeet.ready(&self.dir, false) { On::Cpu } else { On::Graphics };
        self.encoder = encoder(&self.dir, on)?;
        self.on = on;
        Ok(())
    }

    /// `HEARD` numbers for every 80 ms.
    fn encode(&mut self, pcm: &[f32]) -> Result<Vec<f32>> {
        let (bands, frames) = self.sound.bands(pcm);
        let (signal, length) = (Tensor::from_array(([1, BANDS, frames], bands))?, Tensor::from_array(([1], vec![frames as i64]))?);
        self.options.run(|options| {
            let out = self.encoder.run_with_options(ort::inputs!["audio_signal" => &signal, "length" => &length], options)?;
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
        })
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
        let pieces = tokens.iter().map(|t| self.pieces.piece(*t)).filter(|p| !(p.starts_with('<') && p.ends_with('>') && p.len() > 2));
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
        let tokens = self.pieces.of(&text);
        let known = Arc::new(Known { text: text.clone(), expects: self.expected(&tokens)?, tokens });
        self.known.insert(text, known.clone());
        Ok(known)
    }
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

#[cfg(test)]
mod tests {
    use super::*;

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
