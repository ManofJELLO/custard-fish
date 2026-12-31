//! "Read" in the present tense, for Supertonic. It says every "read" as in "I
//! read it yesterday", in all its voices and ours, so "May I read a file?"
//! came out as "May I red a file?", which whisper took for "write" in up to 16
//! of 40 takes (2026-12-30). Spelled "reed", it's said right.

/// What comes before a verb in the present, or in a question's or an order's form.
const BEFORE: [&str; 38] = [
    "to", "may", "can", "could", "will", "would", "shall", "should", "must", "might", "do", "does", "did", "cannot", "can't", "couldn't",
    "won't", "wouldn't", "shouldn't", "mustn't", "don't", "doesn't", "didn't", "i'll", "you'll", "he'll", "she'll", "it'll", "we'll", "they'll",
    "let's", "please", "gonna", "wanna", "gotta", "let", "shan't", "mightn't",
];
/// Who does it: these come between in "may I read" and "let me read".
const WHO: [&str; 10] = ["i", "you", "he", "she", "it", "we", "they", "me", "us", "not"];
/// These may come right before it: "will also read".
const HOW: [&str; 12] = ["also", "always", "even", "ever", "first", "just", "never", "now", "only", "quickly", "still", "then"];

/// English `text` with "reed" for each "read" that's clearly in the present
/// tense. Its spaces become single ones.
pub fn spelled(text: &str) -> String {
    let words: Vec<&str> = text.split_whitespace().collect();
    let said = words.iter().enumerate().map(|(i, w)| match verb(w) {
        Some(at) if w[at + 4..].starts_with('-') || is_present(&words[..i]) && !is_state(&words[..i], w, i + 1 == words.len()) => {
            let a = if w.as_bytes()[at + 2] == b'A' { "E" } else { "e" };
            format!("{}{a}{}", &w[..at + 2], &w[at + 3..])
        }
        _ => w.to_string(),
    });
    said.collect::<Vec<_>>().join(" ")
}

/// Where "read" is in `word`, if that's all it is but for the marks around it
/// and what's joined to it ("read-only").
fn verb(word: &str) -> Option<usize> {
    let at = word.find(|c: char| c.is_alphanumeric())?;
    let is = word.get(at..at + 4)?.eq_ignore_ascii_case("read");
    let after = word[at..].get(4..).unwrap_or("");
    // Not "readme" or "read.txt", but "read." and "read-only".
    let mut rest = after.chars();
    let alone = match rest.next() {
        None => true,
        Some('-') => rest.next().is_some_and(char::is_alphabetic),
        Some(c) => !c.is_alphanumeric() && !rest.any(char::is_alphanumeric),
    };
    (is && alone).then_some(at)
}

/// Whether a "read" after these words is in the present tense.
fn is_present(before: &[&str]) -> bool {
    // A mark after a word ends what it has to do with the verb.
    let plain = |w: &&str| w.trim_start_matches(['"', '“', '(', '\'', '‘', '*']).replace('’', "'").to_lowercase();
    let mut words = before.iter().rev().map(plain).peekable();
    words.next_if(|w| HOW.contains(&w.as_str()));
    let who = words.next_if(|w| WHO.contains(&w.as_str()));
    // "To read" and "to not read", but "what they sent to me read well".
    words.next().is_some_and(|w| BEFORE.contains(&w.as_str()) && (w != "to" || who.is_none_or(|who| who == "not")))
}

/// Whether "to read" after these words is what messages are marked as: "from
/// unread to read", "I've set them all to read."
fn is_state(before: &[&str], read: &str, last: bool) -> bool {
    let near = |n: usize, any: &[&str]| {
        before.iter().rev().take(n).any(|w| any.contains(&w.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase().as_str()))
    };
    let to = before.last().is_some_and(|w| w.eq_ignore_ascii_case("to"));
    let ends = last || read.ends_with(['.', ',', '!', '?', ';', ':', ')', '"', '”']);
    to && (near(4, &["unread"]) || ends && near(7, &["set", "mark", "marked", "marking", "change", "changed", "changing", "switched"]))
}

#[cfg(test)]
mod tests {
    use super::spelled;

    #[test]
    fn read_in_the_present() {
        for (text, said) in [
            ("May I read a file?", "May I reed a file?"),
            ("I want to read it.", "I want to reed it."),
            ("Do you want me to read \"notes.txt\"?", "Do you want me to reed \"notes.txt\"?"),
            ("I can also read, if you like.", "I can also reed, if you like."),
            ("Can I just read?", "Can I just reed?"),
            ("Let me read that. I’ll read it aloud.", "Let me reed that. I’ll reed it aloud."),
            ("Please do not read it.", "Please do not reed it."),
            ("I'd like to not read it.", "I'd like to not reed it."),
            ("The disk is read-only (Read-Write before).", "The disk is reed-only (Reed-Write before)."),
            ("TO READ", "TO REED"),
            ("I set a reminder to read it.", "I set a reminder to reed it."),
            ("You have 12 unread messages. Do you want me to read them?", "You have 12 unread messages. Do you want me to reed them?"),
        ] {
            assert_eq!(spelled(text), said);
        }
    }

    #[test]
    fn read_in_the_past_and_other_words() {
        for text in [
            "I read it yesterday.",
            "I've read the file, and you have read it too.",
            "Have you read it? It was read.",
            "It can be read. It is not read.",
            "What I just read was short.",
            "The letter sent to me read well.",
            "If you can, read it.",
            "I changed the 12 messages from unread to read.",
            "I've set them all to read. They went from “unread” to read just now.",
            "to readme.txt, to read.txt, to ready, to reading, already",
            "to read2 it, to “ready”, to é, to",
            "read",
            "",
        ] {
            assert_eq!(spelled(text), text);
        }
    }
}
