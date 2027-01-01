//! Supertonic 3 (Supertone; the model OpenRAIL-M), a voice that reads letters:
//! no list of how words are said, and the same ten voices in every language
//! it speaks. Its makers stopped working on it in 2026, so this is FSC's own
//! way of running it, and only the model comes from them.
//!
//! text --its number for each letter--> ids --four models--> PCM
//!
//! The first model says how long the text takes to say, the second turns it
//! into what the third goes by. That one starts from noise and makes it more
//! like speech with each step (`shortcut.rs`), and the last turns the result
//! into sound.

use crate::shortcut::Shortcut;
use anyhow::{Context, Result};
use fsc_core::models;
use ort::session::{RunOptions, Session};
use ort::value::Tensor;
use serde::{Deserialize, Serialize};
use std::path::Path;
use unicode_normalization::UnicodeNormalization;

pub const SAMPLE_RATE: u32 = 44_100;
/// One column of what the third model works on: this much sound, as this
/// many numbers.
const COLUMN: usize = 3072;
const CHANNELS: usize = 144;
/// More than any part of a text takes, even said slowly.
const LONGEST_SECS: f32 = 120.0;
/// How much faster than it was taught to its makers have it talk.
const USUAL_SPEED: f32 = 1.05;
/// It's quieter than FSC used to speak by about this.
const GAIN: f32 = 2.2;
/// It was taught on no more than this at once. Korean says more with each.
const LONGEST: usize = 300;
const LONGEST_DENSE: usize = 120;

/// How a voice sounds, and how it takes its time.
#[derive(Deserialize)]
struct Style {
    style_ttl: Numbers,
    style_dp: Numbers,
}

#[derive(Deserialize)]
struct Numbers {
    data: Vec<Vec<Vec<f32>>>,
    dims: [usize; 3],
}

impl Numbers {
    fn tensor(self) -> Result<Tensor<f32>> {
        let all: Vec<f32> = self.data.into_iter().flatten().flatten().collect();
        Ok(Tensor::from_array((self.dims, all))?)
    }
}

/// FSC's own voices (`fsc_core::voices::OWN`), as in a voice's file but
/// packed: its sound's numbers, then its timing's, each a little-endian f32.
fn own(style: &str) -> Option<&'static [u8]> {
    Some(match style {
        "BritishWoman" => include_bytes!("../voices/BritishWoman.f32"),
        "BritishMan" => include_bytes!("../voices/BritishMan.f32"),
        "NewYorkWoman" => include_bytes!("../voices/NewYorkWoman.f32"),
        "NewYorkMan" => include_bytes!("../voices/NewYorkMan.f32"),
        "NigerianWoman" => include_bytes!("../voices/NigerianWoman.f32"),
        "NigerianMan" => include_bytes!("../voices/NigerianMan.f32"),
        "AustralianWoman" => include_bytes!("../voices/AustralianWoman.f32"),
        "AustralianMan" => include_bytes!("../voices/AustralianMan.f32"),
        "FrenchWoman" => include_bytes!("../voices/FrenchWoman.f32"),
        "CanadianFrenchMan" => include_bytes!("../voices/CanadianFrenchMan.f32"),
        "GermanWoman" => include_bytes!("../voices/GermanWoman.f32"),
        "GermanMan" => include_bytes!("../voices/GermanMan.f32"),
        "PolishWoman" => include_bytes!("../voices/PolishWoman.f32"),
        "PolishMan" => include_bytes!("../voices/PolishMan.f32"),
        "RussianWoman" => include_bytes!("../voices/RussianWoman.f32"),
        "RussianMan" => include_bytes!("../voices/RussianMan.f32"),
        "ArabicWoman" => include_bytes!("../voices/ArabicWoman.f32"),
        "ArabicMan" => include_bytes!("../voices/ArabicMan.f32"),
        "LatinAmericanWoman" => include_bytes!("../voices/LatinAmericanWoman.f32"),
        "LatinAmericanMan" => include_bytes!("../voices/LatinAmericanMan.f32"),
        _ => return None,
    })
}

const SOUND_DIMS: [usize; 3] = [1, 50, 256];
const TIMING_DIMS: [usize; 3] = [1, 8, 16];

/// A packed voice's sound and timing.
fn unpacked(voice: &[u8]) -> (Vec<f32>, Vec<f32>) {
    let mut sound: Vec<f32> = voice.as_chunks().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    let timing = sound.split_off(SOUND_DIMS.iter().product());
    (sound, timing)
}

/// What does the two big models' work.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum On {
    Graphics,
    Cpu,
}

/// The two models that do nearly all the work.
struct Big {
    steps_on: Session,
    sound: Session,
}

/// Loads a model, for the CPU or the graphics, with what it was taught.
pub type Loader = Box<dyn Fn(&Path, On, Option<&Shortcut>) -> Result<Session> + Send>;

/// What the model that takes the steps was taught, and where each begins.
/// `None`: the makers' own 8, to compare with.
fn taught() -> Result<(Option<Shortcut<'static>>, Vec<f32>)> {
    #[cfg(test)]
    if let Ok(file) = std::env::var("FSC_TEST_SHORTCUT") {
        if file == "none" {
            return Ok((None, (0..=8).map(|step| step as f32 / 8.0).collect()));
        }
        let shortcut = Shortcut::read(std::fs::read(file)?.leak())?;
        let at = shortcut.at.clone();
        return Ok((Some(shortcut), at));
    }
    let shortcut = Shortcut::read(include_bytes!("../voices/shortcut.bin"))?;
    let at = shortcut.at.clone();
    Ok((Some(shortcut), at))
}

pub struct Supertonic {
    duration: Session,
    text: Session,
    /// `None` if they couldn't be loaded: they are when they're next needed.
    big: Option<Big>,
    pub on: On,
    session: Loader,
    shortcut: Option<Shortcut<'static>>,
    /// Where each step from noise (0) to speech (1) begins, and the last ends.
    steps: Vec<f32>,
    pub options: RunOptions,
    /// Its number for each letter, by the letter's own; -1 for none.
    letters: Vec<i64>,
    manner: Tensor<f32>,
    timing: Tensor<f32>,
    pub lang: &'static str,
}

fn big(session: &Loader, on: On, shortcut: Option<&Shortcut>) -> Result<Big> {
    let load = |file, shortcut| session(&models::supertonic_path(file), on, shortcut);
    Ok(Big { steps_on: load("vector_estimator.onnx", shortcut)?, sound: load("vocoder.onnx", None)? })
}

impl Supertonic {
    pub fn load(session: Loader, on: On, options: RunOptions, lang: &'static str, style: &str) -> Result<Self> {
        let read = |f: &str| {
            let path = models::supertonic_path(f);
            std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))
        };
        let (manner, timing) = match own(style) {
            Some(voice) => {
                let (sound, timing) = unpacked(voice);
                (Tensor::from_array((SOUND_DIMS, sound))?, Tensor::from_array((TIMING_DIMS, timing))?)
            }
            None => {
                let style: Style = serde_json::from_str(&read(&format!("{style}.json"))?)?;
                (style.style_ttl.tensor()?, style.style_dp.tensor()?)
            }
        };
        let (shortcut, steps) = taught()?;
        Ok(Self {
            // Next to no work: quickest where the text is.
            duration: session(&models::supertonic_path("duration_predictor.onnx"), On::Cpu, None)?,
            text: session(&models::supertonic_path("text_encoder.onnx"), On::Cpu, None)?,
            big: Some(big(&session, on, shortcut.as_ref())?),
            on,
            session,
            shortcut,
            steps,
            options,
            letters: serde_json::from_str(&read("unicode_indexer.json")?)?,
            manner,
            timing,
            lang,
        })
    }

    /// Have the other do the work from now on.
    pub fn change(&mut self, on: On) -> Result<()> {
        // Those in use go first, for their memory.
        self.big = None;
        self.on = on;
        self.big = Some(big(&self.session, on, self.shortcut.as_ref())?);
        Ok(())
    }

    /// `text` as mono f32 at `SAMPLE_RATE`, `rate` times as fast as usual.
    /// Nothing when there's nothing to say in it.
    pub fn say(&mut self, text: &str, rate: f32) -> Result<Vec<f32>> {
        let text = readable(text, self.lang);
        self.say_readable(&text, rate)
    }

    fn say_readable(&mut self, text: &str, rate: f32) -> Result<Vec<f32>> {
        if !text.chars().any(char::is_alphanumeric) {
            return Ok(Vec::new());
        }
        let ids: Vec<i64> = format!("<{0}>{text}</{0}>", self.lang).chars().filter_map(|c| self.letters.get(c as usize).copied().filter(|id| *id >= 0)).collect();
        let n = ids.len();
        let ids = Tensor::from_array(([1usize, n], ids))?;
        let ids_mask = Tensor::from_array(([1usize, 1, n], vec![1f32; n]))?;
        let secs = {
            let out = self.duration.run_with_options(ort::inputs!["text_ids" => &ids, "style_dp" => &self.timing, "text_mask" => &ids_mask], &self.options)?;
            let (_, secs) = out[0].try_extract_tensor::<f32>()?;
            secs.first().copied().unwrap_or(0.0) / (USUAL_SPEED * rate)
        };
        // Far more than the longest text it's given takes, but for one such as
        // a very long number: in halves, then.
        if secs > LONGEST_SECS && text.chars().count() > 1 {
            let (first, second) = halves(text);
            let mut pcm = self.say_readable(first, rate)?;
            pcm.extend(self.say_readable(second, rate)?);
            return Ok(pcm);
        }
        if !(secs > 0.0 && secs <= LONGEST_SECS) {
            eprintln!("fsc: the voice wants {secs} s for {} letters: left out", text.chars().count());
            return Ok(Vec::new());
        }
        let samples = (secs * SAMPLE_RATE as f32) as usize;
        let columns = samples.div_ceil(COLUMN).max(1);
        let words = {
            let out = self.text.run_with_options(ort::inputs!["text_ids" => &ids, "style_ttl" => &self.manner, "text_mask" => &ids_mask], &self.options)?;
            let (shape, data) = out[0].try_extract_tensor::<f32>()?;
            Tensor::from_array((shape.to_vec(), data.to_vec()))?
        };
        let part = Part { ids_mask, words, columns, start: noise(text, CHANNELS * columns) };
        let pcm = match self.make(&part) {
            // The graphics can go at any time: a driver that restarts, a
            // laptop that wakes up, a game that takes all of its memory.
            Err(e) if self.on == On::Graphics => {
                eprintln!("fsc: the voice leaves the graphics for the CPU: {e:#}");
                self.change(On::Cpu)?;
                fsc_core::timings::voice_on_cpu();
                self.make(&part)?
            }
            made => made?,
        };
        Ok(trimmed(&pcm[..samples.min(pcm.len())]).iter().map(|s| louder(*s)).collect())
    }

    /// The big models' work.
    fn make(&mut self, part: &Part) -> Result<Vec<f32>> {
        let big = match &mut self.big {
            Some(big) => big,
            none => none.insert(big(&self.session, self.on, self.shortcut.as_ref())?),
        };
        let shape = [1usize, CHANNELS, part.columns];
        let mask = Tensor::from_array(([1usize, 1, part.columns], vec![1f32; part.columns]))?;
        let mut speech = part.start.clone();
        for (from, to) in self.steps.iter().zip(&self.steps[1..]) {
            // It takes a step of 1 / total, from current / total.
            let total = 1.0 / (to - from);
            let out = big.steps_on.run_with_options(
                ort::inputs![
                    "noisy_latent" => Tensor::from_array((shape, speech))?,
                    "text_emb" => &part.words,
                    "style_ttl" => &self.manner,
                    "latent_mask" => &mask,
                    "text_mask" => &part.ids_mask,
                    "current_step" => Tensor::from_array(([1usize], vec![from * total]))?,
                    "total_step" => Tensor::from_array(([1usize], vec![total]))?,
                ],
                &self.options,
            )?;
            speech = out[0].try_extract_tensor::<f32>()?.1.to_vec();
        }
        let out = big.sound.run_with_options(ort::inputs!["latent" => Tensor::from_array((shape, speech))?], &self.options)?;
        Ok(out[0].try_extract_tensor::<f32>()?.1.to_vec())
    }
}

/// What the big models are given.
struct Part {
    ids_mask: Tensor<f32>,
    words: Tensor<f32>,
    /// How long the speech is to be.
    columns: usize,
    start: Vec<f32>,
}

/// `text` in two, at a space near the middle if there's one.
fn halves(text: &str) -> (&str, &str) {
    let middle = text.char_indices().nth(text.chars().count() / 2).map_or(0, |(i, _)| i);
    let at = text[..middle].rfind(' ').filter(|i| *i >= middle / 2).unwrap_or(middle);
    text.split_at(at)
}

/// Without the half second or so of quiet it leaves at both ends, which
/// would have each reply start late and stop for over a second between
/// sentences.
fn trimmed(pcm: &[f32]) -> &[f32] {
    /// 5 ms.
    const PIECE: usize = SAMPLE_RATE as usize / 200;
    /// Kept before and after, as a soft "f" or "s" is quieter than this looks for.
    const BEFORE: usize = 8 * PIECE;
    const AFTER: usize = 20 * PIECE;
    const QUIET: f32 = 0.003;
    let loud = |p: &[f32]| p.iter().map(|s| s * s).sum::<f32>() / p.len() as f32 > QUIET * QUIET;
    let Some(first) = pcm.chunks(PIECE).position(loud) else { return &[] };
    let last = pcm.chunks(PIECE).rposition(loud).unwrap_or(first);
    &pcm[(first * PIECE).saturating_sub(BEFORE)..((last + 1) * PIECE + AFTER).min(pcm.len())]
}

/// As loud as the other voices, with peaks rounded off rather than cut.
fn louder(s: f32) -> f32 {
    const ROUND_FROM: f32 = 0.7;
    let s = s * GAIN;
    let over = s.abs() - ROUND_FROM;
    if over <= 0.0 { s } else { s.signum() * (ROUND_FROM + (1.0 - ROUND_FROM) * (over / (1.0 - ROUND_FROM)).tanh()) }
}

/// `n` numbers of noise to start from. The same for the same text, so what
/// goes wrong once can be heard again.
fn noise(text: &str, n: usize) -> Vec<f32> {
    let mut state = text.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3));
    // SplitMix64, 0 to 1 without the 0.
    let mut next = || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (((z ^ (z >> 31)) >> 11) + 1) as f64 / (1u64 << 53) as f64
    };
    let mut out = Vec::with_capacity(n + 1);
    while out.len() < n {
        // Two evenly spread numbers make two normally spread ones (Box-Muller).
        let (r, a) = ((-2.0 * next().ln()).sqrt(), std::f64::consts::TAU * next());
        out.extend([(r * a.cos()) as f32, (r * a.sin()) as f32]);
    }
    out.truncate(n);
    out
}

/// `text` as it was taught to read: letters and their marks apart, plain
/// quotes and dashes, and always an end.
fn readable(text: &str, lang: &str) -> String {
    let mut out = String::with_capacity(text.len() + 8);
    for c in digits_apart(text, lang).nfkd() {
        match c {
            '–' | '—' | '‑' | '−' => out.push('-'),
            '“' | '”' | '„' => out.push('"'),
            '‘' | '’' | '´' | '`' => out.push('\''),
            '؛' => out.push(';'),
            '_' | '[' | ']' | '|' | '/' | '⁄' | '#' | '→' | '←' | '\\' => out.push(' '),
            '@' if lang == "en" => out.push_str(" at "),
            c if c.is_whitespace() => out.push(' '),
            c => out.push(c),
        }
    }
    let mut out = out.split_whitespace().collect::<Vec<_>>().join(" ");
    for mark in [",", ".", "!", "?", ";", ":"] {
        out = out.replace(&format!(" {mark}"), mark);
    }
    if !out.ends_with(|c: char| ".!?;:,'\")}»。」』؟،".contains(c)) {
        out.push('.');
    }
    out
}

/// Fractions as decimals, and raised and lowered digits apart from the others:
/// taken apart like letters and their marks, "1½" would be "11/2", and "10²"
/// "102". (`numbers` has put English ones in words by now.)
fn digits_apart(text: &str, lang: &str) -> String {
    let point = if matches!(lang, "en" | "ko" | "ja" | "hi" | "ar") { '.' } else { ',' };
    let small = |c: char| matches!(c, '²' | '³' | '¹' | '⁰' | '⁴'..='⁻' | '₀'..='₋');
    let mut out = String::with_capacity(text.len() + 8);
    let mut last = ' ';
    for c in text.chars() {
        if let Some(decimals) = decimals(c) {
            // "1½" and "1 ½" alike.
            let whole = out.trim_end().len();
            if out[..whole].ends_with(|c: char| c.is_ascii_digit()) {
                out.truncate(whole);
            } else {
                out.push('0');
            }
            out.push(point);
            out.push_str(decimals);
        } else {
            if small(last) && c.is_ascii_digit() || last.is_ascii_digit() && small(c) {
                out.push(' ');
            }
            out.push(c);
        }
        last = c;
    }
    out
}

fn decimals(fraction: char) -> Option<&'static str> {
    Some(match fraction {
        '½' => "5",
        '¼' => "25",
        '¾' => "75",
        '⅓' => "33",
        '⅔' => "67",
        '⅕' => "2",
        '⅖' => "4",
        '⅗' => "6",
        '⅘' => "8",
        '⅙' => "17",
        '⅚' => "83",
        '⅛' => "125",
        '⅜' => "375",
        '⅝' => "625",
        '⅞' => "875",
        '⅐' => "14",
        '⅑' => "11",
        '⅒' => "1",
        _ => return None,
    })
}

/// `text` a sentence at a time, none longer than it can say at once.
pub fn sentences(text: &str, lang: &str) -> Vec<String> {
    let longest = if matches!(lang, "ko" | "ja") { LONGEST_DENSE } else { LONGEST };
    let mut out = Vec::new();
    for line in text.lines() {
        let line = if lang == "en" { &crate::present::spelled(&crate::numbers::in_words(line)) } else { line };
        let mut start = 0;
        for (i, c) in line.char_indices() {
            let end = i + c.len_utf8();
            let spaced = matches!(c, '.' | '!' | '…' | '।') || fsc_core::lang::asks(c, lang);
            // Chinese and Japanese leave no space after a sentence.
            let close = matches!(c, '。' | '！' | '？') && !line[end..].starts_with(['。', '！', '？', '」', '』', '）']);
            if !(close || spaced && line[end..].starts_with(char::is_whitespace)) {
                continue;
            }
            let (so_far, before) = (line[start..end].trim(), &line[start..i]);
            // "14. März", "Dr. Smith", and "Yes.", which is too short to say alone.
            let goes_on = c == '.' && (before.ends_with(|c: char| c.is_ascii_digit()) || fsc_core::short_words::goes_on(before, &line[end..]));
            if !goes_on && so_far.chars().count() >= crate::tts::LEAST_PART {
                split_long(&crate::file_names::said(so_far, lang), longest, &mut out);
                start = end;
            }
        }
        split_long(&crate::file_names::said(line[start..].trim(), lang), longest, &mut out);
    }
    out
}

/// `text` in parts of at most `longest` characters: up to a comma where
/// there's one, else a space.
fn split_long(mut text: &str, longest: usize, out: &mut Vec<String>) {
    while let Some((most, _)) = text.char_indices().nth(longest) {
        let head = &text[..most];
        let at = head.rfind([',', ';', ':', '،']).map(|i| i + 1).filter(|i| *i >= most / 3);
        let at = at.map(|i| text.ceil_char_boundary(i)).filter(|i| text[*i..].starts_with(' '));
        let at = at.or_else(|| head.rfind('、').map(|i| i + '、'.len_utf8()).filter(|i| *i >= most / 3));
        let at = at.or_else(|| head.rfind(' ')).filter(|i| *i > 0).unwrap_or(most);
        out.push(text[..at].trim().to_string());
        text = text[at..].trim();
    }
    if !text.is_empty() {
        out.push(text.to_string());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn own_voices_are_whole() {
        for v in fsc_core::voices::OWN {
            let (_, style) = fsc_core::voices::parts(v.key).unwrap();
            let (sound, timing) = unpacked(own(style).unwrap_or_else(|| panic!("{style} isn't built in")));
            assert_eq!((sound.len(), timing.len()), (50 * 256, 8 * 16), "{style}");
            // As in Supertonic's own voices, every row's length is 1.
            for row in sound.chunks(256).chain(timing.chunks(16)) {
                let length = row.iter().map(|x| x * x).sum::<f32>().sqrt();
                assert!((length - 1.0).abs() < 1e-3, "{style}: {length}");
            }
        }
        assert!(own("F1").is_none());
    }

    #[test]
    fn text_is_made_readable() {
        assert_eq!(readable("It’s done — see “notes”… OK", "en"), "It's done - see \"notes\"... OK.");
        assert_eq!(readable("mail me@example.com , now !", "en"), "mail me at example.com, now!");
        assert_eq!(readable("Nimm 1½ Tassen, ¼ Liter und 10² Meter", "de"), "Nimm 1,5 Tassen, 0,25 Liter und 10 2 Meter.");
        assert_eq!(readable("H₂O, 2 ¾", "ja"), "H2O, 2.75.");
        // Letters and their marks apart.
        assert_eq!(readable("déjà", "fr"), "de\u{301}ja\u{300}.");
    }

    #[test]
    fn halves_are_smaller() {
        assert_eq!(halves("one two three"), ("one", " two three"));
        assert_eq!(halves("1234567"), ("123", "4567"));
        assert_eq!(halves("éé"), ("é", "é"));
    }

    #[test]
    fn sentences_end_where_they_should() {
        let all = |t: &str| sentences(t, "en");
        assert_eq!(all("The tests have passed. Shall I fix the rest?"), ["The tests have passed.", "Shall I fix the rest?"]);
        assert_eq!(all("Yes. It should be dry today."), ["Yes. It should be dry today."]);
        assert_eq!(all("Yesterday I asked Dr. Smith about it."), ["Yesterday I asked Dr. Smith about it."]);
        assert_eq!(all("The vitamin you need is C. It is in oranges.").len(), 2);
        assert_eq!(all("Does the U.S. ever start one? It meets at 9 a.m. on Friday.").len(), 2);
        assert_eq!(sentences("Das Treffen ist am 14. März um 15:30 Uhr.", "de").len(), 1);
        // No space after a sentence, nor any before its quote ends.
        let ja = sentences("明日の東京は朝から晴れるでしょう。彼は「ありがとうございました。」と言って帰りました。", "ja");
        assert_eq!(ja, ["明日の東京は朝から晴れるでしょう。", "彼は「ありがとうございました。」と言って帰りました。"]);
        assert_eq!(sentences("كيف سيكون الطقس غدا؟ سيكون مشمسا.", "ar").len(), 2);
        assert_eq!(sentences("Τι καιρό θα κάνει αύριο; Θα έχει ήλιο.", "el").len(), 2);
        assert_eq!(all("Version 3.5 is out now"), ["Version three point five is out now"]);
        assert_eq!(all("one line\nand another\n\n"), ["one line", "and another"]);
        assert_eq!(all("You can now run ./build.sh to start it."), ["You can now run build dot ess aitch to start it."]);
        // The last letter of a file's name isn't an initial.
        let de = sentences("Ich habe alles in notes.txt. Danach kommt der Rest.", "de");
        assert_eq!(de, ["Ich habe alles in notes Punkt T-X-T.", "Danach kommt der Rest."]);
        assert!(all(" ").is_empty());
    }

    #[test]
    fn long_sentences_are_cut_at_commas() {
        let text = format!("{}, {}", "word ".repeat(40).trim(), "word ".repeat(80).trim());
        let parts = sentences(&text, "en");
        assert!(parts.iter().all(|p| p.chars().count() <= LONGEST), "{parts:?}");
        assert!(parts[0].ends_with(','));
        assert_eq!(parts.join(" "), text);
        let parts = sentences(&format!("{}、{}", "あ".repeat(80), "い".repeat(90)), "ja");
        assert_eq!(parts.iter().map(|p| p.chars().count()).collect::<Vec<_>>(), [81, 90]);
        // Nowhere to cut, and letters longer than a byte.
        let parts = sentences(&"é".repeat(700), "en");
        assert_eq!(parts.iter().map(|p| p.chars().count()).collect::<Vec<_>>(), [300, 300, 100]);
    }

    #[test]
    fn noise_is_spread_as_it_should_be() {
        let n = noise("hello", 100_001);
        assert_eq!(n.len(), 100_001);
        let mean = n.iter().sum::<f32>() / n.len() as f32;
        let var = n.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / n.len() as f32;
        assert!(mean.abs() < 0.02 && (var - 1.0).abs() < 0.02, "{mean} {var}");
        assert_eq!(n[..9], noise("hello", 9));
        assert_ne!(n[..9], noise("hullo", 9));
    }

    #[test]
    fn quiet_ends_go_and_peaks_stay_below_one() {
        let mut pcm = vec![0.0005f32; 44_100];
        pcm[20_000..30_000].fill(0.3);
        let t = trimmed(&pcm);
        assert!((10_000..17_000).contains(&t.len()), "{}", t.len());
        assert!(trimmed(&[0.0; 5000]).is_empty() && trimmed(&[]).is_empty());
        assert_eq!(louder(0.1), 0.1 * GAIN);
        assert!(louder(1.0) <= 1.0 && louder(-1.0) >= -1.0 && louder(0.5) > louder(0.4));
    }
}
