//! Words that end in a full stop which doesn't end the sentence: "Dr. Smith",
//! "J. Smith", "the U.S. economy", "e.g. this". Taken for an end, the voice
//! says "the U.S." as if that were all, and stops before the rest. Some do
//! end one all the same ("It's made in the U.S. The rest isn't."), which only
//! the next word tells.

/// Titles and the like, in the languages FSC speaks. Not "etc." or "Inc.",
/// which often do end one.
const SHORT: [&str; 21] = [
    "Mr", "Mrs", "Ms", "Dr", "Prof", "St", "Mt", "Sr", "Sra", "Jr", "Hr", "Fr", "Gen", "Gov", "Sen", "Lt", "Capt", "vs", "approx", "Mme", "Dra",
];

/// Those that never end a sentence, "for example" and "that is".
const LEAD_ON: [&str; 6] = ["e.g", "i.e", "z.B", "d.h", "p.ej", "p.ex"];

/// Words that begin a sentence, and hardly ever a name: after "vitamin C." or
/// "the U.S.", one of these is a new one.
const BEGIN: &[&str] = &[
    "The", "This", "That", "These", "Those", "It", "It's", "Its", "He", "She", "They", "They're", "We", "We're", "We'll", "You", "You're", "You'll",
    "I", "I'm", "I'll", "I've", "There", "Here", "If", "In", "On", "At", "For", "From", "And", "But", "So", "Or", "Then", "When", "While", "What",
    "Which", "Who", "Why", "How", "Do", "Does", "Did", "Is", "Are", "Was", "Were", "Can", "Could", "Would", "Should", "Shall", "Let", "Let's",
    "Please", "Yes", "Not", "Also", "After", "Before", "As", "By", "Now", "Once", "Since", "To", "With", "Each", "Every", "Some", "Most", "Both",
    "All", "Another", "However", "Your", "My", "Our", "Their", "His", "Her", // and other languages' "it", "he", "I" and the like
    "Es", "Er", "Ich", "Wir", "Il", "Elle", "Je", "Nous", "Vous", "Ella", "Ele", "Ela", "Het", "Jag", "Это", "Он", "Она", "Я", "Це", "Він", "Вона",
];

/// What a time of day goes on with: "9 a.m. Monday".
const DAYS: &[&str] = &[
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday", "January", "February", "March", "April", "May", "June", "July",
    "August", "September", "October", "November", "December", "Eastern", "Central", "Mountain", "Pacific",
];

/// The full stop after `text` is part of its last word. It may end the
/// sentence as well: see `goes_on`.
pub fn is_short_for(text: &str) -> bool {
    let word = last_word(text);
    let mut letters = word.split('.');
    // "J", and "U.S", "e.g", "p.m" and "Ph.D".
    let initial = word.chars().count() == 1 && word.chars().all(char::is_uppercase);
    let initials = word.contains('.') && letters.all(|l| matches!(l.chars().count(), 1 | 2) && l.chars().all(char::is_alphabetic));
    initial || initials || SHORT.contains(&word)
}

/// The sentence goes on after `text` and a full stop, with `next`, of which
/// the first word is enough.
pub fn goes_on(text: &str, next: &str) -> bool {
    if !is_short_for(text) {
        return false;
    }
    let word = last_word(text);
    let next = next.split_whitespace().next().unwrap_or("").replace('’', "'");
    let next = next.trim_matches(|c: char| !c.is_alphanumeric());
    if SHORT.contains(&word) || LEAD_ON.contains(&word) || !next.starts_with(char::is_uppercase) {
        return true;
    }
    // Only for a word said by itself is "I" an initial: "I. Newton".
    if word == "I" {
        return last_word(text[..text.len() - word.len()].trim_end()).is_empty();
    }
    if word.eq_ignore_ascii_case("a.m") || word.eq_ignore_ascii_case("p.m") {
        // "9 a.m. EST" too.
        return DAYS.contains(&next) || next.chars().count() > 1 && next.chars().all(char::is_uppercase);
    }
    !BEGIN.contains(&next)
}

fn last_word(text: &str) -> &str {
    text.rsplit(|c: char| !c.is_alphanumeric() && c != '.').next().unwrap_or("")
}

#[cfg(test)]
mod tests {
    use super::{goes_on, is_short_for};

    #[test]
    fn full_stops_that_end_nothing() {
        for t in ["Dr", "I asked Mrs", "J", "Does the U.S", "(the U.K", "at 9 a.m", "colours, e.g", "a Ph.D", "Real vs", "z.B"] {
            assert!(is_short_for(t), "{t}");
        }
        for t in ["", "It works", "version 6.12.3", "at half past nine", "main.rs", "in 2024", "so am i", "wiki.archlinux.org", "and so on.."] {
            assert!(!is_short_for(t), "{t}");
        }
    }

    #[test]
    fn the_next_word_tells() {
        for (text, next) in [
            ("I asked Dr", "Smith about it"), ("ask Dr", "Will"), ("by J", "Smith"), ("by J", "K. Rowling"), ("the U.S", "economy"), ("the U.S", "Army"),
            ("at 9 a.m", "on Friday"), ("at 9 a.m", "Monday."), ("at 9 a.m", "EST"), ("colours, e.g", "red"), ("z.B", "Er"), ("I", "Newton"), ("a Ph.D", "student"),
        ] {
            assert!(goes_on(text, next), "{text}. {next}");
        }
        for (text, next) in [
            ("you are short of is C", "It is found"), ("starts at 9 a.m", "Bring your laptop."), ("so am I", "Shall we"), ("made in the U.S", "The rest"),
            ("take vitamin D", "“If you"), ("it's by x.ai", "It’s new"), ("it works", "and"),
        ] {
            assert!(!goes_on(text, next), "{text}. {next}");
        }
    }
}
