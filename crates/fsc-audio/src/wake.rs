//! Wake phrase matching on whisper transcripts.
//!
//! Whisper spells an unusual phrase in many ways ("Fishsticks", "fish
//! sticks", "Fishtix"), so we compare with spaces removed and allow a few
//! character edits. The phrase must start within the first few words
//! ("hey fishsticks ..." is fine; a mention in the middle of a sentence is
//! not a wake-up). The phrase is `voice.wake_phrase`. FSC's own was
//! "fishsticks and custard" up to 0.31, and is "custard fish" since: with
//! either set, both wake it (`phrases`).

use fsc_core::config::{OLD_WAKE_PHRASE, WAKE_PHRASE};

/// Fillers allowed before the phrase at the start of speech ("okay, um,
/// hey fishsticks and custard").
pub const MAX_LEADING_WORDS: usize = 3;

/// What may come before the phrase.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Lead {
    /// Only up to `MAX_LEADING_WORDS` fillers, so "we had fish sticks and
    /// custard for tea" isn't a wake-up. For speech that started after a pause.
    #[default]
    Fillers,
    /// Up to this many words of anything: for audio cut from the middle of
    /// continuing speech, where the cut lands among other words.
    Any(usize),
}

/// Words people put before a name when they call it: English's (the usual
/// phrase is English, and "hey" is everywhere) and the spoken language's.
/// Not every language's: Polish "no" or Czech "to" before the phrase would
/// wake it in an English sentence.
fn is_filler(word: &str, language: &str) -> bool {
    ["en", language]
        .iter()
        .filter_map(|c| fsc_core::lang::find(c))
        .any(|l| l.wake_fillers.contains(&word))
}

/// Letters a wake phrase needs: shorter ones match ordinary speech.
const MIN_LETTERS: usize = 5;
/// Words a wake phrase may have.
const MAX_WORDS: usize = 5;
/// Chinese characters a wake phrase may have.
const MAX_CHARS: usize = 8;

/// `phrase` tidied (trimmed, single spaces), or why it can't be a wake phrase.
pub fn check_phrase(phrase: &str) -> Result<String, String> {
    let tidy = phrase.split_whitespace().collect::<Vec<_>>().join(" ");
    let norm = normalize(&tidy);
    // A Chinese character, or a Korean or Japanese syllable, says as much as
    // two letters.
    let letters = fsc_core::lang::weight(&norm);
    // Words as written: Chinese has no spaces, and is matched a character
    // at a time, up to `MAX_CHARS` of them.
    let words = tidy.split_whitespace().count();
    let han = norm.chars().filter(|c| fsc_core::lang::is_unspaced(*c)).count();
    if han > MAX_CHARS {
        return Err(format!("{tidy:?} is too long for a wake phrase (at most {MAX_CHARS} characters)"));
    }
    if letters < MIN_LETTERS {
        return Err(format!("{tidy:?} is too short for a wake phrase (at least {MIN_LETTERS} letters)"));
    }
    if words > MAX_WORDS {
        return Err(format!("{tidy:?} is too long for a wake phrase (at most {MAX_WORDS} words)"));
    }
    Ok(tidy)
}

/// Whether `phrase` is FSC's own, now or before its name changed.
pub fn is_ours(phrase: &str) -> bool {
    let tidy = normalize(phrase).split_whitespace().collect::<Vec<_>>().join(" ");
    tidy == WAKE_PHRASE || tidy == OLD_WAKE_PHRASE
}

/// What wakes it with `phrase` set: that, and FSC's other phrase with it if
/// it's one of FSC's own, so nobody has to learn the new one.
pub(crate) fn phrases(phrase: &str) -> impl Iterator<Item = &str> {
    let ours = is_ours(phrase).then_some([WAKE_PHRASE, OLD_WAKE_PHRASE]);
    let other = ours.into_iter().flatten().filter(|o| normalize(phrase).split_whitespace().ne(o.split_whitespace()));
    std::iter::once(phrase).chain(other.collect::<Vec<_>>())
}

/// What whisper's prompt calls the assistant. Both of FSC's own phrases, as
/// both wake it: with only "Custard Fish" there, the old one was heard 91% of
/// the time, with both 100%, and the new one as well as before (2026-12-25).
pub fn named(phrase: &str) -> String {
    if is_ours(phrase) {
        format!("{} or {}", spelling(WAKE_PHRASE), spelling(OLD_WAKE_PHRASE))
    } else {
        spelling(phrase)
    }
}

/// The phrase as whisper should spell it ("fishsticks" -> "Fishsticks"),
/// for its initial prompt.
fn spelling(phrase: &str) -> String {
    phrase
        .split_whitespace()
        .map(|w| {
            let mut c = w.chars();
            c.next().map(|f| f.to_uppercase().chain(c).collect()).unwrap_or_default()
        })
        .collect::<Vec<String>>()
        .join(" ")
}

/// Character edits allowed when matching `target` (spaces removed). A
/// short name gets one, or "travis" would wake "jarvis"; a long phrase is
/// hard to mistake, so it gets one in four letters. A Chinese
/// character, or a Korean or Japanese one, is a whole syllable, so one wrong is a
/// different word: none for up to three, then one per four.
fn max_edits(target: &str) -> usize {
    let dense = target.chars().filter(|c| fsc_core::lang::is_dense(*c)).count();
    if dense > 0 {
        return dense / 4;
    }
    let len = target.chars().count();
    match len {
        ..8 => 1,
        8..16 => (len / 5).max(2),
        _ => len / 4,
    }
}

/// Korean calls a name with "-야" or "-아" on the end ("자비스야"): the
/// joined words without it, if the phrase doesn't end that way itself.
fn without_vocative<'a>(joined: &'a str, target: &str) -> Option<&'a str> {
    let stripped = joined.strip_suffix('야').or_else(|| joined.strip_suffix('아'))?;
    let last = stripped.chars().last()?;
    (fsc_core::lang::is_hangul(last) && !target.ends_with(['야', '아'])).then_some(stripped)
}

/// If `text` starts with the wake phrase (after a few fillers at most),
/// returns whatever follows it (possibly empty). `None` if it doesn't.
pub fn match_wake(text: &str, phrase: &str) -> Option<String> {
    match_wake_after(text, phrase, Lead::Fillers, "en")
}

/// `match_wake` with `lead` deciding what may come before the phrase.
/// `language`: whose fillers may come before the phrase, besides English's.
pub fn match_wake_after(text: &str, phrase: &str, lead: Lead, language: &str) -> Option<String> {
    // The one said first: "Fishsticks and custard, what's a custard fish?"
    // is a question about the other.
    phrases(phrase).filter_map(|p| match_after(text, p, lead, language)).min_by_key(|(start, _)| *start).map(|(_, rest)| rest)
}

/// Whether `text` ends partway into the phrase ("hey, uh... fishsticks
/// and" for "fishsticks and custard"), so it may still be being said.
pub fn could_start(text: &str, phrase: &str) -> bool {
    phrases(phrase).any(|p| starts(text, p))
}

fn starts(text: &str, phrase: &str) -> bool {
    let target = target_of(phrase);
    let words: Vec<String> = normalize(text).split_whitespace().map(|w| heard(w, &target)).collect();
    let target: Vec<char> = target.chars().collect();
    let mut tail = String::new();
    for w in words.iter().rev().take(4) {
        tail.insert_str(0, w);
        let n = tail.chars().count();
        // Too short to mean anything, or as long as the whole phrase (which
        // `match_wake` would have found).
        if n < 4 || n >= target.len() {
            continue;
        }
        // Against phrase beginnings of about the same length, so a dropped
        // or extra letter ("fishstiks") still lines up.
        let close = (n.saturating_sub(2)..=(n + 2).min(target.len())).any(|m| {
            let head: String = target[..m].iter().collect();
            levenshtein(&tail, &head) <= (n / 4).max(1)
        });
        if close {
            return true;
        }
    }
    false
}

/// Fewer words than this from seconds of speech, and whisper stopped short.
const STOPPED_SHORT: usize = 4;

/// Whether `text`, heard at a glance in a stretch of speech, leaves it open
/// that the phrase was in it. Something like it or its start was heard (half
/// the letters right will do: "lendostics and custard"), or too little to
/// tell: whisper can stop at a word or two ("Ok."), with the phrase after
/// them. About one in six stretches of other talk does (2026-12-19).
pub fn nearly(text: &str, phrase: &str) -> bool {
    let words = normalize(text).split_whitespace().count();
    words < STOPPED_SHORT || phrases(phrase).any(|p| like(text, p)) || could_start(text, phrase) || mentions(text, phrase)
}

fn like(text: &str, phrase: &str) -> bool {
    let target = target_of(phrase);
    let target_words = normalize(phrase).split_whitespace().count();
    let words: Vec<String> = normalize(text).split_whitespace().map(|w| heard(w, &target)).collect();
    (0..words.len()).any(|start| {
        let mut joined = String::new();
        words[start..].iter().take(target_words + 3).any(|w| {
            joined.push_str(w);
            levenshtein(&joined, &target) <= target.chars().count() / 2
        })
    })
}

/// Whether the phrase appears anywhere in `text`. Used to recognise our
/// own voice saying it, picked up by the mic.
pub fn mentions(text: &str, phrase: &str) -> bool {
    match_wake_after(text, phrase, Lead::Any(usize::MAX), "en").is_some()
}

/// Which word of `text` the phrase starts at, and what follows it.
fn match_after(text: &str, phrase: &str, lead: Lead, language: &str) -> Option<(usize, String)> {
    let target = target_of(phrase);
    // Chinese a character at a time, as if spaced.
    let text = &fsc_core::lang::spaced(text);
    if target.is_empty() {
        return None;
    }
    let max_edits = max_edits(&target);
    let target_words = normalize(phrase).split_whitespace().count();
    let by_word = ByWord::of(phrase);

    // Normalized words, each remembering which original word it came from.
    let original: Vec<&str> = text.split_whitespace().collect();
    let mut words: Vec<(String, usize)> = original
        .iter()
        .enumerate()
        .flat_map(|(i, w)| normalize(w).split_whitespace().map(move |n| (n.to_string(), i)).collect::<Vec<_>>())
        .collect();

    let max_leading = match lead {
        Lead::Fillers => MAX_LEADING_WORDS,
        // A Chinese "word" here is one character, so look further back.
        Lead::Any(n) if text.chars().any(fsc_core::lang::is_unspaced) => n.saturating_mul(3),
        Lead::Any(n) => n,
    };
    // Whisper often writes "Um, custard fish" as "I'm Custard Fish" (2026-12-25),
    // which nobody says. Only first of all, and only before FSC's own: "I'm
    // Jarvis" is in films, and "Hi, I'm Fishsticks And Custard" was an echo of
    // whisper's prompt (detector.rs).
    let im = is_ours(phrase) && matches!(&words[..], [(i, _), (m, _), ..] if i == "i" && m == "m");
    for start in 0..=max_leading.min(words.len()) {
        if lead == Lead::Fillers && im && start == 1 {
            continue;
        }
        if lead == Lead::Fillers && start > 0 && !(im && start == 2) && !is_filler(&words[start - 1].0, language) {
            break;
        }
        if let Some(n) = by_word.as_ref().and_then(|b| b.find(&words[start..], language)) {
            return Some((start, after(&words, &original, start + n)));
        }
        // The phrase must start here: without this, a short word before it
        // ("dad", "well") fits in the edit budget and slips through.
        if let Some((first, _)) = words.get(start) {
            let first = heard(first, &target);
            let tchars: Vec<char> = target.chars().collect();
            let n = first.chars().count().min(tchars.len());
            // Against phrase beginnings of about the same length, so a
            // dropped or extra letter ("fistiks") still lines up. Not for
            // short words, which would then pass ("of" against "f").
            let slack = if n >= 5 { 2 } else { 0 };
            let close = (n.saturating_sub(slack)..=(n + slack).min(tchars.len())).any(|m| {
                let head: String = tchars[..m].iter().collect();
                levenshtein(&first, &head) <= (n / 3).max(1)
            });
            if !close && !odd_start(&words[start..], &target, target_words) {
                let Some(word) = without_filler(&words[start..], &target, target_words, language) else { continue };
                words[start].0 = word;
            }
        }
        let mut best: Option<(usize, usize)> = None; // (edits, end)
        let mut joined = String::new();
        for (end, (w, _)) in words.iter().enumerate().skip(start).take(target_words + 2) {
            joined.push_str(&heard(w, &target));
            let d = levenshtein(&joined, &target)
                .min(without_vocative(&joined, &target).map_or(usize::MAX, |j| levenshtein(j, &target)));
            // Such a phrase is only this when run together ("Custarfish"),
            // else it's as `by_word` said.
            let whole = by_word.is_none() || end - start + 1 < target_words;
            if whole && d <= max_edits && best.is_none_or(|(bd, _)| d < bd) {
                best = Some((d, end + 1));
            }
            if joined.chars().count() > target.chars().count() + max_edits {
                break;
            }
        }
        // Whichever is closer: "custardopen" is the phrase and "open", not a
        // long way of spelling "custard".
        if let Some((d, rest)) = run_into_next(&words[start..], &original, &target, target_words)
            && best.is_none_or(|(bd, _)| d < bd)
        {
            return Some((start, rest));
        }
        if let Some((_, end)) = best {
            return Some((start, after(&words, &original, end)));
        }
    }
    None
}

/// What follows the phrase, which ends before `words[end]`. It can end inside
/// an original word ("custard...what" normalizes to two words): only that
/// word's unmatched part, then the original text after it.
fn after(words: &[(String, usize)], original: &[&str], end: usize) -> String {
    let last_orig = words[end - 1].1;
    let tail_of_word: Vec<&str> = words[end..].iter().take_while(|(_, i)| *i == last_orig).map(|(w, _)| w.as_str()).collect();
    let rest_from = words[end..].iter().map(|(_, i)| *i).find(|i| *i != last_orig).unwrap_or(original.len());
    let mut parts: Vec<&str> = tail_of_word;
    parts.extend(&original[rest_from.max(last_orig + 1).min(original.len())..]);
    let rest = fsc_core::lang::unspaced(&parts.join(" "));
    rest.trim_start_matches(|c: char| !fsc_core::lang::is_word_char(c)).trim().to_string()
}

/// FSC's own "custard fish": middling long, ending in a short word. (Not for
/// phrases of the user's own, whose last word may be a name whisper spells
/// its own way.)
/// Whisper gets that one right and guesses at the rest ("Husted Fish",
/// "Casted Fish"), while other talk starts with the rest
/// ("Custard is my favourite", "Custard with pie"). Counted over the whole
/// phrase, those are the same few letters. So the last word must be there,
/// and what's before it may be further off (measured 2026-12-25).
struct ByWord {
    first: String,
    /// The words it's made of.
    words: usize,
    last: String,
}

/// What whisper and Cohere take a Korean "fish" for, besides "피쉬".
const KOREAN_FISH: [&str; 7] = ["pc", "피시", "피시의", "피슈", "핏이", "비씨", "비시"];

/// Words close to "custard" that whisper gets right when they're said:
/// "Mustard fish", "Crusted fish", "Custom fish tanks"; and "a custom PC" in
/// Korean, where that sounds like fish.
const OTHER_WORDS: [&str; 4] = ["mustard", "crusted", "custom", "커스텀"];

impl ByWord {
    fn of(phrase: &str) -> Option<Self> {
        let norm = normalize(phrase);
        if norm.split_whitespace().ne(WAKE_PHRASE.split_whitespace()) {
            return None;
        }
        let (first, last) = norm.trim().rsplit_once(' ')?;
        let words = first.split_whitespace().count();
        let first = sound(&first.split_whitespace().collect::<String>());
        let last = sound(last);
        Some(Self { first, words, last })
    }

    /// How many of `words` are the phrase, if they start with it.
    fn find(&self, words: &[(String, usize)], language: &str) -> Option<usize> {
        let mut joined = String::new();
        if words.first().is_some_and(|(w, _)| OTHER_WORDS.contains(&w.as_str()) && heard(w, &self.first) != self.first) {
            return None;
        }
        for (n, (said, _)) in words.iter().enumerate().take(self.words + 2) {
            let w = heard(said, &self.first);
            // "PC" is Korean's "피시", after more like "커스터드" than "커스텀"
            // (custom).
            let korean = KOREAN_FISH.contains(&said.as_str()) && !words[0].0.is_ascii() && levenshtein(&joined, &self.first) <= self.first.len() * 2 / 7;
            // "Costa Fis" in Vietnamese and "Κάσταρτ Φίξ" in Greek, as Cohere
            // hears it: they've no "sh".
            let without_sh = n > 0 && matches!((language, said.as_str()), ("vi", "fis") | ("el", "φίξ" | "φιξ"));
            let w = if korean || without_sh { self.last.clone() } else { w };
            if let Some(start) = w.strip_suffix(&self.last).filter(|start| n > 0 || !start.is_empty()) {
                joined.push_str(start);
                // Run together ("Costerfish", "Кастер Тфиш") it must start as
                // it should, with no more than a letter of the first word in
                // the last: "Starfish" and "Cat, starfish" are others.
                if !start.is_empty() && (!joined.starts_with(&self.first[..1]) || n > 0 && start.len() > 1) {
                    return None;
                }
                // "Customfish", in one.
                if joined != self.first && OTHER_WORDS.iter().any(|w| sound(w) == joined) {
                    return None;
                }
                let off = levenshtein(&joined, &self.first);
                if n <= self.words {
                    // "Fiche" is a word of its own in French: "Costaud, fiche-moi la paix".
                    let most = if said.ends_with("fiche") { 1 } else { 3 };
                    return (off <= self.first.len() * most / 7).then_some(n + 1);
                }
                // In more words than it has ("cus tard fish", "Къс търт фиш")
                // it must be closer, and need them all: "a custard fish" is one.
                let without = joined.strip_prefix(&heard(&words[0].0, &self.first)).map_or(usize::MAX, |rest| levenshtein(rest, &self.first));
                let most = self.first.len() * if words[0].0.is_ascii() { 1 } else { 2 } / 7;
                return (off <= most && off < without).then_some(n + 1);
            }
            joined.push_str(&w);
        }
        None
    }
}

/// The phrase with its first word misheard: "Face sticks and custard",
/// "Festix and custard", as whisper spells it without the prompt. Only for a
/// long phrase, closer to it than usual ("chopsticks and custard" isn't),
/// and only if it's closer with that word than without, so a word before the
/// phrase ("for", "from") isn't taken for part of it.
fn odd_start(words: &[(String, usize)], target: &str, target_words: usize) -> bool {
    let len = target.chars().count();
    let nearest = |words: &[(String, usize)]| {
        let mut joined = String::new();
        let edits = words.iter().take(target_words + 2).map(|(w, _)| {
            joined.push_str(&heard(w, target));
            levenshtein(&joined, target)
        });
        edits.min().unwrap_or(len)
    };
    let with = nearest(words);
    len >= 16 && with <= len / 6 && with < nearest(&words[1..])
}

/// The first of `words` without the filler run into it, if the phrase starts
/// there then: "Umphistics and custard" for "Um, fishsticks and custard".
/// With "um" before it, that's one time in five (2026-12-19).
fn without_filler(words: &[(String, usize)], target: &str, target_words: usize, language: &str) -> Option<String> {
    let (first, at) = words.first()?;
    first.char_indices().skip(2).find_map(|(i, _)| {
        let (filler, word) = first.split_at(i);
        let mut rest = words.to_vec();
        rest[0] = (word.to_string(), *at);
        (is_filler(filler, language) && odd_start(&rest, target, target_words)).then(|| word.to_string())
    })
}

/// The phrase run into the word after it: "Fishsticks and Custodopin my
/// email" for "..., open my email", as the smallest models hear it. Only for
/// a long phrase, and closer to it than usual. Returns the edits it took,
/// and what follows.
fn run_into_next(words: &[(String, usize)], original: &[&str], target: &str, target_words: usize) -> Option<(usize, String)> {
    let len = target.chars().count();
    if len < 16 {
        return None;
    }
    let mut joined = String::new();
    for (w, orig) in words.iter().take(target_words + 2) {
        let word: Vec<char> = w.chars().collect();
        // Where in this word the phrase ends best, with a word's start left over.
        let cut = (3..word.len().saturating_sub(2))
            .map(|n| {
                let head: String = word[..n].iter().collect();
                (levenshtein(&format!("{joined}{}", heard(&head, target)), target), n)
            })
            .min_by_key(|&(d, n)| (d, std::cmp::Reverse(n)));
        if let Some((d, n)) = cut
            && d <= len / 8
        {
            let mut rest: String = word[n..].iter().collect();
            for w in &original[orig + 1..] {
                rest.push(' ');
                rest.push_str(w);
            }
            return Some((d, rest));
        }
        joined.push_str(&heard(w, target));
        if joined.chars().count() > len {
            break;
        }
    }
    None
}

fn normalize(s: &str) -> String {
    fsc_core::lang::spaced(&fsc_core::lang::simplified(&fsc_core::lang::lower(s)))
        .replace('&', " and ")
        .chars()
        .map(|c| if fsc_core::lang::is_word_char(c) { c } else { ' ' })
        .collect()
}

/// The phrase as it's compared: in one, as it sounds.
fn target_of(phrase: &str) -> String {
    let joined = normalize(phrase).split_whitespace().collect::<String>();
    heard(&joined, &joined)
}

/// `word` as it sounds, to compare with `target`. In Latin letters if that
/// is: whisper writes an English phrase in the alphabet of the language it
/// hears ("Кастерд фиш").
fn heard(word: &str, target: &str) -> String {
    let latin = |c: char| !c.is_alphabetic() || matches!(c as u32, 0..=0x024F | 0x1E00..=0x1EFF);
    if !target.chars().all(latin) {
        return sound(word);
    }
    // "Fish", as French, Spanish and Polish spell the sound of it.
    let word = sound(&crate::alphabets::latin(word));
    let fish = ["fiche", "fich", "fisz"].iter().find_map(|f| word.strip_suffix(f));
    fish.map_or_else(|| word.clone(), |start| format!("{start}fish"))
}

/// Spellings that sound alike made alike, so whisper's guesses at a made-up
/// word ("Fistix", "Fischsticks", "Fistics") are judged by how they sound.
fn sound(s: &str) -> String {
    let s = s.replace("sch", "sh").replace("ck", "k").replace("ph", "f").replace('x', "ks").replace('ß', "ss");
    // A hard c is a k: not in "ch", nor before e, i or y.
    let next = s.chars().skip(1).map(Some).chain([None]);
    s.chars().zip(next).map(|(c, next)| if c == 'c' && !matches!(next, Some('h' | 'e' | 'i' | 'y')) { 'k' } else { c }).collect()
}

fn levenshtein(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0; b.len() + 1];
    for (i, ca) in a.chars().enumerate() {
        cur[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let sub = prev[j] + usize::from(ca != *cb);
            cur[j + 1] = sub.min(prev[j + 1] + 1).min(cur[j] + 1);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

#[cfg(test)]
mod tests {
    use super::{Lead, check_phrase, could_start, match_wake, match_wake_after, mentions, named, nearly, spelling};

    const P: &str = "fishsticks and custard";

    #[test]
    fn nearly_the_phrase() {
        for near in ["Ok, lendostics and custard. Set a time", "so I told him fish sticks and custard", "and then fishsticks and", "Vistix in custard", "", "Ok.", "High Festics"] {
            assert!(nearly(near, P), "{near}");
        }
        for far in ["and we could have a remote control that", "the fish was fine, and the dessert", "so the customers want a fancy design"] {
            assert!(!nearly(far, P), "{far}");
        }
    }

    #[test]
    fn custard_fish_word_by_word() {
        let new = "custard fish";
        // As whisper wrote it when it was said (2026-12-25).
        for said in ["Custard Fish", "Custard fish", "Husted Fish", "Casted Fish", "Custarfish", "Cus tard fish", "Custford Fish", "Hey, custard fish", "Okay, Custard Fish", "Um, custard fish"] {
            assert_eq!(match_wake(&format!("{said}, what time is it?"), new).as_deref(), Some("what time is it?"), "{said}");
        }
        assert_eq!(match_wake("Custard fish.", new).as_deref(), Some(""));
        // Other talk.
        for other in [
            "Custard is my favourite.", "Custard with pie.", "Custard first, then the cake.", "Custard dish, please.", "Custard finish.",
            "Custard.", "Fish.", "Just a fish.", "Must have been fish.", "Cod fish for dinner.", "Catfish for dinner.", "Fish and custard.",
            "Mustard fish tonight?", "Crusted fish for dinner.", "Custom fish tanks are expensive.", "We had custard fish for tea.", "A custard fish is a cake.",
            "Hey, custard is ready.", "Customers first.", "Starfish are pretty.", "A starfish.", "Catfish, please.", "Cuttlefish is nice.",
            "Goldfish need food.", "Codfish.", "Custom PC builds.", "Faster PC, please.", "Just the starfish.", "Cat, starfish.", "Fish custard pie.",
        ] {
            assert_eq!(match_wake(other, new), None, "{other}");
        }
        assert!(could_start("Hey, custard", new));
        // What it makes of "Um, custard fish", but not of its own prompt.
        for (said, p) in [("I'm Custard Fish, play some music.", new), ("I'm Fishsticks And Custard, play some music.", P)] {
            assert_eq!(match_wake(said, p).as_deref(), Some("play some music."), "{said}");
        }
        for (other, p) in [("Hi, I'm Custard Fish.", new), ("I'm Jarvis.", "jarvis"), ("I am custard fish", new), ("I'm fishing.", new)] {
            assert_eq!(match_wake(other, p), None, "{other}");
        }
        assert_eq!(match_wake_after("so that was that custard fish what's next", new, Lead::Any(6), "en").as_deref(), Some("what's next"));
    }

    #[test]
    fn in_other_alphabets() {
        // As whisper wrote it, mostly its small model (2026-12-27).
        for (lang, said, rest) in [
            ("ru", "Кастерд фиш, какая завтра погода?", "какая завтра погода?"),
            ("ru", "Эй, Кастердфиш, какая завтра погода?", "какая завтра погода?"),
            ("uk", "Кастер Фіш, яка завтра погода?", "яка завтра погода?"),
            ("bg", "Къстърт фиш, какво ще е времето?", "какво ще е времето?"),
            ("bg", "Къстортфиш, какво ще е времето?", "какво ще е времето?"),
            ("el", "Κάσταρντ φις, τι καιρό θα κάνει;", "τι καιρό θα κάνει;"),
            ("hi", "कस्टर्ड फिश, कल मौसम कैसा रहेगा?", "कल मौसम कैसा रहेगा?"),
            ("hi", "कुस्तर्ट फिश कल मौसम कैसा रहेगा?", "कल मौसम कैसा रहेगा?"),
            ("ko", "커스터드 피쉬 내일 날씨 어때?", "내일 날씨 어때?"),
            ("ko", "커스텔 피쉬 내일 날씨 어때?", "내일 날씨 어때?"),
            ("ko", "피스틱스&커스터드 내일 날씨 어때?", "내일 날씨 어때?"),
            ("ja", "カスタードフィッシュ、明日の天気は?", "明日の天気は?"),
            ("ja", "カスターフィッシュ 明日の天気は", "明日の天気は"),
            ("ja", "カスタードフィッシュ、ニュースは?", "ニュースは?"),
            ("ja", "フィッシュスティックス&カスタード明日の天気は", "明日の天気は"),
            ("ar", "كاسترد فيش كيف الطقس غدا؟", "كيف الطقس غدا؟"),
            ("ar", "كسترد فيش كيف الطقس غدا؟", "كيف الطقس غدا؟"),
            ("bg", "Къс търт фиш, какво ще е времето?", "какво ще е времето?"),
            ("ru", "Кастер Тфиш, какая завтра погода?", "какая завтра погода?"),
            ("ko", "커스터드 PC 내일 날씨 어때?", "내일 날씨 어때?"),
            ("ko", "커스터드 핏이 내일 날씨 어때?", "내일 날씨 어때?"),
            ("ko", "커스터드 피시의 서울 인구를 알려줘.", "서울 인구를 알려줘."),
            ("vi", "Costa Fis mở nhạc đi", "mở nhạc đi"),
            ("el", "Κάσταρτ Φίξ, τι καιρό θα κάνει;", "τι καιρό θα κάνει;"),
            ("fr", "Custarfiche, quel temps fait-il ?", "quel temps fait-il ?"),
            ("fr", "Custar fiche, quel temps fait-il ?", "quel temps fait-il ?"),
            ("es", "Custar fich, ¿qué tiempo hará?", "qué tiempo hará?"),
            ("pl", "Kustard fisz, jaka będzie pogoda?", "jaka będzie pogoda?"),
            ("vi", "Costerfish, ngày mai thời tiết thế nào?", "ngày mai thời tiết thế nào?"),
            ("tr", "Tostart Fiş, yarın hava nasıl?", "yarın hava nasıl?"),
        ] {
            assert_eq!(match_wake_after(said, "custard fish", Lead::Fillers, lang).as_deref(), Some(rest), "{said}");
        }
        assert_eq!(match_wake_after("Джарвис, включи музыку.", "jarvis", Lead::Fillers, "ru").as_deref(), Some("включи музыку."));
        assert_eq!(match_wake_after("ジャービス、音楽をかけて", "jarvis", Lead::Fillers, "ja").as_deref(), Some("音楽をかけて"));
        // Other talk.
        for (lang, other) in [
            ("ru", "Кастрюля с рыбой на плите."), ("ru", "Костёр у реки, и рыба."), ("ko", "커스터드 크림빵 하나 주세요."),
            ("ja", "カスタードクリームが好きです。"), ("ja", "フィッシュバーガーをください。"), ("hi", "फिश करी बना दो।"), ("ar", "كيف حالك اليوم؟"),
            ("tr", "Fiş nerede?"), ("fr", "Cette fiche est vide."), ("fr", "Custom fiche"), ("fr", "Costaud, fiche-moi la paix."),
            ("fr", "Castor, fiche le camp."), ("en", "Customfish tanks are expensive."), ("en", "Crustedfish is on the menu."), ("ko", "새 PC 하나 추천해 줘."), ("ko", "커스텀 PC 추천해 줘."), ("ko", "커스텀 피시 추천해 줘."),
            ("ko", "새 피시 하나 추천해 줘."), ("fr", "Costaud, fis-le."), ("vi", "Cá fis"), ("el", "Ο σταθμός Φιξ είναι κλειστός."),
            ("el", "Το φις δεν δουλεύει."),
        ] {
            assert_eq!(match_wake_after(other, "custard fish", Lead::Fillers, lang), None, "{other}");
        }
    }

    #[test]
    fn both_of_our_phrases_wake_it() {
        for set in ["custard fish", "fishsticks and custard", "Custard  Fish"] {
            for said in ["Custard fish, hello.", "Fishsticks and custard, hello.", "Fish sticks and custard, hello."] {
                assert_eq!(match_wake(said, set).as_deref(), Some("hello."), "{said} with {set}");
            }
            assert_eq!(named(set), "Custard Fish or Fishsticks And Custard");
        }
        // The one said first is the one it was woken with.
        let asked = "Fishsticks and custard, why are you called Custard Fish now?";
        for lead in [Lead::Fillers, Lead::Any(usize::MAX)] {
            assert_eq!(match_wake_after(asked, "custard fish", lead, "en").as_deref(), Some("why are you called Custard Fish now?"));
        }
        assert_eq!(match_wake_after("Custard fish, what's fishsticks and custard?", P, Lead::Any(usize::MAX), "en").as_deref(), Some("what's fishsticks and custard?"));
        // A phrase of the user's own is the only one, and may be a little off.
        assert_eq!(match_wake("Computer Ana, what time is it?", "computer anna").as_deref(), Some("what time is it?"));
        for said in ["Garçon", "Garcon", "Garson"] {
            assert_eq!(match_wake(&format!("{said}, what time is it?"), "garçon").as_deref(), Some("what time is it?"), "{said}");
        }
        assert_eq!(match_wake("Custom gear max, hello.", "custom gear max").as_deref(), Some("hello."));
        for said in ["Custard fish, hello.", "Fishsticks and custard, hello."] {
            assert_eq!(match_wake(said, "hey computer"), None, "{said}");
        }
        assert_eq!(named("hey computer"), "Hey Computer");
    }

    #[test]
    fn the_first_word_misheard() {
        // As whisper spelled it without the prompt (2026-12-19).
        for said in ["Face sticks and custard", "Hay, face sticks and custard", "Okay, Festix and custard", "Faustix and custard", "Festics and custard", "Vistix and Custard", "Umfistix and custard", "Umphistics And Custard"] {
            assert_eq!(match_wake(&format!("{said}, play some music."), P).as_deref(), Some("play some music."), "{said}");
        }
        // A word before the phrase isn't a misheard start of it.
        for other in [
            "For fishsticks and custard you need fish.", "From fish sticks and custard to pie.", "If fistix and custard is on.",
            "Fish fingers and custard.", "Face masks and custard.", "Biscuits and custard.", "Five sticks of mustard.", "Breadsticks and mustard.",
            "Chopsticks and custard.", "Drumsticks and custard.", "Sticks and custard.", "Fishing and custard.", "Logistics and customs.",
            "Umbrella sticks and custard.", "Umpteen sticks and custard.", "Heyday and custard.", "Sophistics and customs.",
        ] {
            assert_eq!(match_wake(other, P), None, "{other}");
        }
    }

    #[test]
    fn chinese_phrase_and_command() {
        let p = check_phrase("小助手").unwrap();
        assert_eq!(match_wake_after("小助手，今天天气怎么样？", &p, Lead::Fillers, "zh").as_deref(), Some("今天天气怎么样？"));
        // Traditional characters, and a filler first.
        assert_eq!(match_wake_after("嘿 小助手 打開音樂", &p, Lead::Fillers, "zh").as_deref(), Some("打開音樂"));
        // Mentioned mid-sentence: no.
        assert_eq!(match_wake_after("我昨天跟小助手说过了", &p, Lead::Fillers, "zh"), None);
        assert!(check_phrase("小助").is_err());
        // Two of the three characters isn't the name.
        for other in ["小手很冷。", "好小手", "助手今天说了什么", "小助理在哪里？"] {
            assert_eq!(match_wake_after(other, &p, Lead::Fillers, "zh"), None, "{other}");
        }
        assert!(check_phrase("你好小助手呀").is_ok());
        assert!(check_phrase("一二三四五六七八九").is_err());
        // Mid-speech, the phrase may come several words in.
        assert!(match_wake_after("我们刚才在说的那件事情其实小助手你记一下", &p, Lead::Any(6), "zh").is_some());
        assert!(check_phrase("助").is_err());
        // The usual phrase, then Chinese.
        assert_eq!(match_wake_after("Fishsticks and custard, 现在几点？", P, Lead::Fillers, "zh").as_deref(), Some("现在几点？"));
    }

    #[test]
    fn korean_names() {
        let p = check_phrase("자비스").unwrap();
        assert_eq!(match_wake_after("자비스야, 날씨 어때?", &p, Lead::Fillers, "ko").as_deref(), Some("날씨 어때?"));
        assert_eq!(match_wake_after("자비스 불 꺼 줘", &p, Lead::Fillers, "ko").as_deref(), Some("불 꺼 줘"));
        assert_eq!(match_wake_after("자비로 불 꺼 줘", &p, Lead::Fillers, "ko"), None);
        assert!(check_phrase("빅스비야").is_ok());
    }

    #[test]
    fn hindi_words_stay_whole() {
        assert_eq!(match_wake_after("अरे Fishsticks and custard, क्या समय हुआ है?", P, Lead::Fillers, "hi").as_deref(), Some("क्या समय हुआ है?"));
    }

    #[test]
    fn plain_and_variants() {
        assert_eq!(match_wake("Fishsticks and custard.", P).as_deref(), Some(""));
        assert_eq!(match_wake("Fish sticks & Custard!", P).as_deref(), Some(""));
        assert_eq!(match_wake("Fishtix and custard", P).as_deref(), Some(""));
        assert_eq!(match_wake("fish-sticks and custard", P).as_deref(), Some(""));
    }

    #[test]
    fn command_follows() {
        assert_eq!(
            match_wake("Fishsticks and Custard, what is the weather like today?", P).as_deref(),
            Some("what is the weather like today?")
        );
        assert_eq!(match_wake("Hey fish sticks and custard. Open Firefox.", P).as_deref(), Some("Open Firefox."));
    }

    #[test]
    fn phrase_glued_to_command() {
        assert_eq!(match_wake("Fishsticks and custard...what time is it", P).as_deref(), Some("what time is it"));
        assert_eq!(match_wake("Fishsticks and custard,what's up?", P).as_deref(), Some("what s up?"));
    }

    #[test]
    fn rejects_other_speech() {
        assert_eq!(match_wake("I had fish and chips for dinner.", P), None);
        assert_eq!(match_wake("What time is it?", P), None);
        assert_eq!(match_wake("", P), None);
        // Mentioned mid-sentence: not a wake-up.
        assert_eq!(match_wake("My kids were laughing about the Doctor eating fish sticks and custard.", P), None);
    }

    #[test]
    fn fillers_may_come_first() {
        assert_eq!(match_wake("Okay, um, hey fishsticks and custard, what's on?", P).as_deref(), Some("what's on?"));
        assert_eq!(match_wake("Hmm. Fishsticks and custard?", P).as_deref(), Some(""));
        assert_eq!(match_wake("Hello there, fishsticks and custard.", P).as_deref(), Some(""));
        // Too many, even of fillers.
        assert_eq!(match_wake("Um, uh, so, well, okay, fishsticks and custard", P), None);
        // One real word among them is enough to rule it out.
        assert_eq!(match_wake("Hey Dad fishsticks and custard", P), None);
    }

    #[test]
    fn partway_into_the_phrase() {
        assert!(could_start("Hey, uh, fishsticks and", P));
        assert!(could_start("Fish sticks", P));
        assert!(could_start("Okay, fish sticks an", P));
        assert!(could_start("hey fishstiks", P));
        assert!(!could_start("What's the weather like", P));
        assert!(!could_start("I went to the shops", P));
        assert!(!could_start("", P));
    }

    #[test]
    fn more_leading_words_when_allowed() {
        let s = "and then they went home. Fishsticks and custard, play some music";
        assert_eq!(match_wake(s, P), None);
        assert_eq!(match_wake_after(s, P, Lead::Any(6), "en").as_deref(), Some("play some music"));
    }

    #[test]
    fn mentioned_anywhere() {
        assert!(mentions("Sure. As Fishsticks and Custard, I can help with that.", P));
        assert!(mentions("Fish sticks & custard here.", P));
        assert!(!mentions("It's sunny and twelve degrees.", P));
    }
    const F: &str = "fishsticks";

    #[test]
    fn one_word_phrase() {
        assert_eq!(match_wake("Fishsticks, what time is it?", F).as_deref(), Some("what time is it?"));
        assert_eq!(match_wake("Fish sticks. Open Firefox.", F).as_deref(), Some("Open Firefox."));
        assert_eq!(match_wake("Hey Fishstick", F).as_deref(), Some(""));
        assert_eq!(match_wake("I had fish and chips for dinner.", F), None);
        assert_eq!(match_wake("This sticks to the pan.", F), None);
        // Only fillers may come first, so talk about fish sticks doesn't wake it.
        assert_eq!(match_wake("We had fish sticks for tea.", F), None);
        assert_eq!(match_wake("We had fish sticks and custard for tea.", P), None);
        assert_eq!(match_wake("I want fishsticks", F), None);
        assert!(could_start("Hey, um, fish", F));
        assert!(!could_start("What's the weather like", F));
    }

    #[test]
    fn short_names_allow_one_edit() {
        let p = "jarvis";
        assert_eq!(match_wake("Jarvisopen the door", p), None);
        assert_eq!(match_wake("Jarvis, lights on", p).as_deref(), Some("lights on"));
        assert_eq!(match_wake("Jarvus, lights on", p).as_deref(), Some("lights on"));
        assert_eq!(match_wake("Travis is here", p), None);
    }

    #[test]
    fn phrases_are_checked() {
        assert_eq!(check_phrase("  hey   computer ").as_deref(), Ok("hey computer"));
        assert_eq!(check_phrase("Fishsticks").as_deref(), Ok("Fishsticks"));
        assert!(check_phrase("").is_err());
        assert!(check_phrase("bob").is_err());
        assert!(check_phrase("!!! ...").is_err());
        assert!(check_phrase("one two three four five six").is_err());
        assert_eq!(spelling("fishsticks and custard"), "Fishsticks And Custard");
        assert_eq!(spelling("fishsticks"), "Fishsticks");
    }

    #[test]
    fn spellings_that_sound_alike() {
        let p = "fishsticks and custard";
        for heard in ["Fistix and Custard. Wie spät ist es?", "Fischstix and Custard.", "Fishtix and Custard, hi"] {
            assert!(match_wake(heard, p).is_some(), "{heard:?}");
        }
        assert_eq!(match_wake("Fistix and Custard. Wie spät ist es?", p).as_deref(), Some("Wie spät ist es?"));
        assert!(match_wake("we had fish sticks and custard for tea", p).is_none());
        assert!(could_start("Hey, Fistix and", p));
        // What the small models make of it on a PC without a fast GPU.
        for heard in ["Fistics And Custard, what time is it?", "Fistics and Custod what time is it?"] {
            assert_eq!(match_wake(heard, p).as_deref(), Some("what time is it?"), "{heard:?}");
        }
        // Run into the next word.
        assert_eq!(match_wake("Hey Fishsticks and Custodopin my email.", p).as_deref(), Some("opin my email."));
        assert_eq!(match_wake("Fishsticks and custardopen my email.", p).as_deref(), Some("open my email."));
        assert!(match_wake("We like fishsticks and custardopen my email.", p).is_none());
        for other in ["Fish sticks with mustard", "Fish and chips and custard", "Physics and customers", "This stinks and it's hard"] {
            assert!(match_wake(other, p).is_none(), "{other:?}");
        }
        assert!(match_wake("Of fishsticks and custard, what's on?", p).is_none());
    }

    #[test]
    fn fillers_follow_the_language() {
        let p = "fishsticks and custard";
        // Polish "no" isn't an English filler...
        assert!(match_wake("No fishsticks and custard tonight", p).is_none());
        assert!(match_wake_after("No, fishsticks and custard, która godzina?", p, Lead::Fillers, "pl").is_some());
    }
}
