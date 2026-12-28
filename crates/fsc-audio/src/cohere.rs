//! Speech to text with Cohere's Transcribe 2 Nano, for languages Parakeet
//! doesn't know: Chinese, Japanese, Korean, Arabic and Vietnamese. It hears
//! those as well as whisper's big model does, on a CPU too in half a second.
//!
//! An encoder turns the sound into a row of numbers every 80 ms. The writer
//! then writes one token (a piece of a word) after another, each time looking
//! at all of those and at what it has written so far, until it says that's all.
//! It's told the language first. It writes nothing for a silence or a hum.

use crate::hearing::{BANDS, Pieces, Sound, forms, giving_back, highest, on_cpu, on_graphics};
use crate::supertonic::On;
use anyhow::{Context, Result, anyhow, ensure};
use ort::session::{RunOptions, Session, SessionInputValue};
use ort::value::{DynValue, Tensor};
use std::borrow::Cow;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

/// The writer's layers, and what each remembers of a token: twice (keys and
/// values) this many times that many numbers.
const LAYERS: usize = 4;
const HEADS: usize = 4;
const WIDTH: usize = 128;

/// A known answer (`known`) is taken when the sound is at most this much less
/// likely to be it (a natural logarithm) than what was heard. Of 572 answers
/// said by Supertonic's voices in four languages, 85% were understood then,
/// not 77%.
const AS_GOOD: f32 = 1.0;
/// Only what's this short is compared with them, in samples and in tokens.
const BRIEF: usize = 16_000 * 4;
const FEW_TOKENS: usize = 8;
/// How many of them are looked at closely.
const CLOSE: usize = 10;

/// The most tokens for a second of speech, over a few to start with: it has
/// begun to repeat itself. (Arabic takes 7.)
const MOST_A_SECOND: usize = 12;
const MOST_AT_FIRST: usize = 20;

/// It was taught with clips of up to 35 s. A longer one is cut where it's
/// quietest between these.
const CUT_FROM: usize = 16_000 * 25;
const LONGEST: usize = 16_000 * 35;
/// How long a moment that is.
const QUIET: usize = 16_000 / 10;
/// Less than this is filled up with silence.
const LEAST: usize = 16_000 / 2;

pub struct Cohere {
    encoder: Session,
    /// Where that runs. The rest takes many small steps, quicker on the CPU.
    on: On,
    file: std::path::PathBuf,
    ready: Session,
    write: Session,
    options: RunOptions,
    pieces: Pieces,
    end: usize,
    sound: Sound,
}

/// Where the writer is: what it remembers of the tokens so far, and how likely
/// (the logarithm) each is to be next.
struct Written {
    memory: Vec<DynValue>,
    next: Vec<f32>,
}

/// "sound_keys_0", "sound_values_0", "sound_keys_1", ...
fn names(what: &str) -> impl Iterator<Item = String> {
    (0..LAYERS).flat_map(move |i| [format!("{what}keys_{i}"), format!("{what}values_{i}")])
}

impl Cohere {
    /// The model in `dir`, its encoder to run there.
    pub fn load(dir: &Path, on: On) -> Result<Self> {
        let [encoder, ready, write, tokens] = fsc_core::models::COHERE_FILES.map(|f| dir.join(f));
        let pieces = Pieces::read(&tokens)?;
        let end = pieces.number("<|endoftext|>").with_context(|| format!("{} lacks the end", tokens.display()))?;
        Ok(Self {
            encoder: load_encoder(&encoder, on)?,
            on,
            file: encoder,
            ready: on_cpu(&ready, 2)?,
            write: on_cpu(&write, crate::cpu::hearing_threads().min(4))?,
            options: giving_back()?,
            pieces,
            end,
            sound: Sound::new(),
        })
    }

    /// What's said in `pcm` (mono, 16 kHz) in `language` ("ja"). `known`: what
    /// may well be said on its own there, as "yes" may: see `AS_GOOD`. An error
    /// once `stop` is set.
    pub fn hear(&mut self, pcm: &[f32], language: &str, known: &[&str], stop: &AtomicBool) -> Result<String> {
        let mut said: Vec<String> = Vec::new();
        for part in parts(pcm) {
            let known = if pcm.len() <= BRIEF { known } else { &[] };
            said.push(self.hear_part(part, language, known, stop)?);
        }
        said.retain(|s| !s.is_empty());
        Ok(said.join(if matches!(language, "zh" | "ja") { "" } else { " " }))
    }

    fn hear_part(&mut self, pcm: &[f32], language: &str, known: &[&str], stop: &AtomicBool) -> Result<String> {
        let wanted = || if stop.load(Ordering::Relaxed) { Err(anyhow!("not wanted any more")) } else { Ok(()) };
        wanted()?;
        let pcm = if pcm.len() < LEAST { Cow::Owned([pcm, &vec![0.0; LEAST - pcm.len()]].concat()) } else { Cow::Borrowed(pcm) };
        let heard = match self.encode(&pcm) {
            // The graphics can go at any time: a driver that restarts, a
            // laptop that wakes up, a game that takes all of its memory.
            Err(e) if self.on == On::Graphics => {
                eprintln!("fsc: Cohere has trouble with the graphics: {e:#}");
                self.encoder = load_encoder(&self.file, On::Cpu)?;
                self.on = On::Cpu;
                self.encode(&pcm)?
            }
            heard => heard?,
        };
        wanted()?;
        let sound = {
            let mut out = self.ready.run(ort::inputs!["encoder_hidden_states" => &heard])?;
            taken(&mut out, "sound_")?
        };
        let (tokens, first, likely) = self.greedy(&sound, language, pcm.len(), stop)?;
        let text = self.text(&tokens);
        // Out of nothing it's not to make a "yes".
        if known.is_empty() || text.is_empty() || tokens.len() > FEW_TOKENS {
            return Ok(text);
        }
        wanted()?;
        Ok(self.likeliest(&sound, &first, likely, known)?.unwrap_or(text))
    }

    /// The encoder's numbers for every 80 ms.
    fn encode(&mut self, pcm: &[f32]) -> Result<DynValue> {
        let (bands, frames) = self.sound.bands(pcm);
        // It takes them moment by moment, not band by band.
        let mut turned = vec![0.0; bands.len()];
        for (band, row) in bands.chunks_exact(frames).enumerate() {
            for (frame, v) in row.iter().enumerate() {
                turned[frame * BANDS + band] = *v;
            }
        }
        let inputs = ort::inputs!["input_features" => Tensor::from_array(([1, frames, BANDS], turned))?];
        let mut out = self.encoder.run_with_options(inputs, &self.options)?;
        out.remove("last_hidden_state").context("the encoder gave nothing")
    }

    /// `tokens` are written after what's in `memory`: what's remembered then,
    /// and how likely each token is after each of them.
    fn write(&mut self, sound: &[DynValue], memory: &[DynValue], tokens: &[usize]) -> Result<(Vec<DynValue>, Vec<f32>)> {
        let ids: Vec<i64> = tokens.iter().map(|t| *t as i64).collect();
        let mut inputs: Vec<(String, SessionInputValue)> = vec![("input_ids".into(), Tensor::from_array(([1, ids.len()], ids))?.into())];
        inputs.extend(names("sound_").zip(sound.iter().map(Into::into)));
        inputs.extend(names("past_").zip(memory.iter().map(Into::into)));
        let mut out = self.write.run(inputs)?;
        let mut likely = out["logits"].try_extract_tensor::<f32>()?.1.to_vec();
        ensure!(likely.len() == tokens.len() * self.pieces.len(), "the writer gave {} numbers", likely.len());
        likely.chunks_exact_mut(self.pieces.len()).for_each(as_logarithms);
        Ok((taken(&mut out, "")?, likely))
    }

    /// Write down what's heard, the likeliest token each time. Also: how it was
    /// before the first, and how likely it all is.
    fn greedy(&mut self, sound: &[DynValue], language: &str, samples: usize, stop: &AtomicBool) -> Result<(Vec<usize>, Written, f32)> {
        // One it doesn't know, it's to find out for itself.
        let language = Some(format!("<|{language}|>")).filter(|l| fsc_core::models::cohere_knows(l.trim_matches(['<', '|', '>'])));
        let language = language.as_deref().unwrap_or("<|unklang|>");
        let start = ["▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", "<|verbatim|>", language];
        let start = start.map(|p| self.pieces.number(p).with_context(|| format!("it has no {p}")));
        let start = start.into_iter().collect::<Result<Vec<_>>>()?;
        let nothing = names("").map(|_| Ok(Tensor::from_array(([1, HEADS, 0, WIDTH], Vec::<f32>::new()))?.into_dyn())).collect::<Result<Vec<_>>>()?;
        let last = |likely: Vec<f32>, n: usize| likely[likely.len() - n..].to_vec();
        let n = self.pieces.len();
        let (memory, next) = self.write(sound, &nothing, &start)?;
        let first = Written { memory, next: last(next, n) };
        let mut now: Option<Written> = None;
        let (mut tokens, mut sum) = (Vec::new(), 0.0);
        let most = MOST_AT_FIRST + samples * MOST_A_SECOND / 16_000;
        while tokens.len() < most {
            ensure!(!stop.load(Ordering::Relaxed), "not wanted any more");
            let at = now.as_ref().unwrap_or(&first);
            let token = highest(&at.next);
            sum += at.next[token];
            if token == self.end {
                break;
            }
            let (memory, next) = self.write(sound, &at.memory, &[token])?;
            tokens.push(token);
            now = Some(Written { memory, next: last(next, n) });
        }
        Ok((tokens, first, sum))
    }

    fn text(&self, tokens: &[usize]) -> String {
        let mut bytes = Vec::new();
        for token in tokens {
            let piece = self.pieces.piece(*token);
            if let Some(byte) = piece.strip_prefix("<0x").and_then(|p| u8::from_str_radix(p.strip_suffix('>')?, 16).ok()) {
                // A letter there's no piece for is written byte by byte.
                bytes.push(byte);
            } else if !(piece.starts_with('<') && piece.ends_with('>') && piece.len() > 2) {
                // ("<|ja|>" and the like aren't said.)
                bytes.extend(piece.replace('▁', " ").bytes());
            }
        }
        String::from_utf8_lossy(&bytes).trim().to_string()
    }

    /// The one of `known` that's as good as what was heard, if any is: that's
    /// as likely as `heard`.
    fn likeliest(&mut self, sound: &[DynValue], first: &Written, heard: f32, known: &[&str]) -> Result<Option<String>> {
        let mut all: Vec<(f32, String, Vec<usize>)> = Vec::new();
        for word in known {
            // (With a full stop or without is looked at below.)
            for form in &forms(word)[1..] {
                let tokens = self.pieces.of(form);
                if !all.iter().any(|(_, _, t)| *t == tokens) {
                    all.push((first.next[tokens[0]], form.clone(), tokens));
                }
            }
        }
        // None is likelier than its first token, so few need a closer look.
        all.sort_by(|a, b| b.0.total_cmp(&a.0));
        all.truncate(CLOSE);
        let ends: Vec<usize> = [Some(self.end), self.pieces.number("."), self.pieces.number("。")].into_iter().flatten().collect();
        let n = self.pieces.len();
        let mut best: (f32, Option<String>) = (heard - AS_GOOD, None);
        for (begins, text, tokens) in all {
            if begins <= best.0 {
                break;
            }
            let (_, likely) = self.write(sound, &first.memory, &tokens)?;
            let goes_on: f32 = tokens[1..].iter().enumerate().map(|(i, t)| likely[i * n + t]).sum();
            let after = &likely[likely.len() - n..];
            let how = begins + goes_on + ends.iter().map(|t| after[*t].exp()).sum::<f32>().ln();
            if how > best.0 {
                best = (how, Some(text));
            }
        }
        Ok(best.1)
    }
}

fn load_encoder(file: &Path, on: On) -> Result<Session> {
    if on == On::Cpu { on_cpu(file, crate::cpu::hearing_threads()) } else { on_graphics(file) }
}

/// What a run gave under `names`.
fn taken(out: &mut ort::session::SessionOutputs, what: &str) -> Result<Vec<DynValue>> {
    names(what).map(|n| out.remove(&n).with_context(|| format!("it gave no {n}"))).collect()
}

/// How much speaks for each token, as how likely it is (the logarithm).
fn as_logarithms(weights: &mut [f32]) {
    let most = weights.iter().copied().fold(f32::MIN, f32::max);
    let sum = most + weights.iter().map(|w| (w - most).exp()).sum::<f32>().ln();
    weights.iter_mut().for_each(|w| *w -= sum);
}

/// `pcm` in pieces it can take, cut where it's quietest.
fn parts(mut pcm: &[f32]) -> Vec<&[f32]> {
    let mut parts = Vec::new();
    while pcm.len() > LONGEST {
        let loud = |i: &usize| pcm[*i..*i + QUIET].iter().map(|s| s * s).sum::<f32>();
        let cut = (CUT_FROM..LONGEST - QUIET).step_by(QUIET / 2).min_by(|a, b| loud(a).total_cmp(&loud(b))).unwrap_or(CUT_FROM);
        let (part, rest) = pcm.split_at(cut + QUIET / 2);
        parts.push(part);
        pcm = rest;
    }
    parts.push(pcm);
    parts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_speech_is_cut_where_its_quiet() {
        let mut pcm = vec![0.5; 16_000 * 80];
        pcm[16_000 * 30..16_000 * 30 + 3200].fill(0.0);
        let cut: Vec<usize> = parts(&pcm).iter().map(|p| p.len()).collect();
        assert!((16_000 * 30..16_000 * 30 + 3200).contains(&cut[0]), "{cut:?}");
        assert!(cut.iter().all(|n| *n <= LONGEST) && cut.iter().sum::<usize>() == pcm.len(), "{cut:?}");
        assert_eq!(parts(&pcm[..LONGEST]).len(), 1);
        assert_eq!(parts(&[]).len(), 1);
    }

    #[test]
    fn likelihoods_come_to_one() {
        let mut w = vec![3.0, -1.0, 0.5, 80.0];
        as_logarithms(&mut w);
        assert!((w.iter().map(|x| x.exp()).sum::<f32>() - 1.0).abs() < 1e-5 && w[3] > w[0]);
    }

    /// `FSC_CLIPS` lists files of raw f32 at 16 kHz: a language and a path on
    /// each line. Prints what's heard, for comparing with the makers' way.
    /// `FSC_ON=gpu`, with the feature voice-gpu, has the graphics do it.
    #[test]
    #[ignore = "needs Cohere, and clips"]
    fn hears_clips() {
        let dir = fsc_core::models::cohere_path(&Default::default()).unwrap();
        let t = std::time::Instant::now();
        let on = if std::env::var("FSC_ON").is_ok_and(|on| on == "gpu") { On::Graphics } else { On::Cpu };
        let mut c = Cohere::load(&dir, on).unwrap();
        println!("loaded in {:.2}s", t.elapsed().as_secs_f32());
        let (mut spent, mut said) = (0.0, 0.0);
        for line in std::fs::read_to_string(std::env::var("FSC_CLIPS").unwrap()).unwrap().lines() {
            let (language, path) = line.split_once('\t').unwrap();
            let pcm: Vec<f32> = std::fs::read(path).unwrap().as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
            let known = crate::stt::said_alone(language, false);
            let t = std::time::Instant::now();
            let text = c.hear(&pcm, language, &known, &AtomicBool::new(false)).unwrap();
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
