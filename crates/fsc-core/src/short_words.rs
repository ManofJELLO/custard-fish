//! Words that end in a full stop which doesn't end the sentence: "Dr. Smith",
//! "J. Smith", "the U.S. economy", "e.g. this". Taken for an end, the voice
//! says "the U.S." as if that were all, and stops before the rest.

/// Titles and the like, in the languages FSC speaks. Not "etc." or "Inc.",
/// which often do end one.
const SHORT: [&str; 21] = [
    "Mr", "Mrs", "Ms", "Dr", "Prof", "St", "Mt", "Sr", "Sra", "Jr", "Hr", "Fr", "Gen", "Gov", "Sen", "Lt", "Capt", "vs", "approx", "Mme", "Dra",
];

/// The full stop after `text` is part of its last word.
pub fn is_short_for(text: &str) -> bool {
    let word = text.rsplit(|c: char| !c.is_alphanumeric() && c != '.').next().unwrap_or("");
    let mut letters = word.split('.');
    // "J", and "U.S", "e.g", "p.m" and "Ph.D".
    let initial = word.chars().count() == 1 && word.chars().all(char::is_uppercase);
    let initials = word.contains('.') && letters.all(|l| matches!(l.chars().count(), 1 | 2) && l.chars().all(char::is_alphabetic));
    initial || initials || SHORT.contains(&word)
}

#[cfg(test)]
mod tests {
    use super::is_short_for;

    #[test]
    fn full_stops_that_end_nothing() {
        for t in ["Dr", "I asked Mrs", "J", "Does the U.S", "(the U.K", "at 9 a.m", "colours, e.g", "a Ph.D", "Real vs", "z.B"] {
            assert!(is_short_for(t), "{t}");
        }
        for t in ["", "It works", "version 6.12.3", "at half past nine", "main.rs", "in 2024", "so am i", "wiki.archlinux.org", "and so on.."] {
            assert!(!is_short_for(t), "{t}");
        }
    }
}
