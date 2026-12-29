//! What the app says, in its language: as in the computer's app
//! (`fsc_core::ui_text`), the English text is the key, and each other language
//! has a file, `ui/<code>.toml`. One without a file shows English.

use std::collections::HashMap;
use std::sync::Mutex;

use fsc_core::lang::{self, Language};
use fsc_core::speech_text::SentenceBuffer;

/// The files, by the codes of `lang::LANGUAGES`.
const FILES: &[(&str, &str)] = &[
    ("de", include_str!("../ui/de.toml")),
    ("fr", include_str!("../ui/fr.toml")),
    ("es", include_str!("../ui/es.toml")),
    ("it", include_str!("../ui/it.toml")),
    ("pt", include_str!("../ui/pt.toml")),
    ("nl", include_str!("../ui/nl.toml")),
    ("pl", include_str!("../ui/pl.toml")),
    ("sv", include_str!("../ui/sv.toml")),
    ("da", include_str!("../ui/da.toml")),
    ("fi", include_str!("../ui/fi.toml")),
    ("cs", include_str!("../ui/cs.toml")),
    ("ru", include_str!("../ui/ru.toml")),
    ("uk", include_str!("../ui/uk.toml")),
    ("tr", include_str!("../ui/tr.toml")),
    ("hu", include_str!("../ui/hu.toml")),
    ("ro", include_str!("../ui/ro.toml")),
    ("el", include_str!("../ui/el.toml")),
    ("bg", include_str!("../ui/bg.toml")),
    ("hr", include_str!("../ui/hr.toml")),
    ("sk", include_str!("../ui/sk.toml")),
    ("sl", include_str!("../ui/sl.toml")),
    ("et", include_str!("../ui/et.toml")),
    ("lv", include_str!("../ui/lv.toml")),
    ("lt", include_str!("../ui/lt.toml")),
    ("zh", include_str!("../ui/zh.toml")),
    ("ja", include_str!("../ui/ja.toml")),
    ("ko", include_str!("../ui/ko.toml")),
    ("ar", include_str!("../ui/ar.toml")),
    ("hi", include_str!("../ui/hi.toml")),
    ("vi", include_str!("../ui/vi.toml")),
    ("id", include_str!("../ui/id.toml")),
];

/// The language of a tag ("de-AT"), if it's one of ours.
pub fn of(tag: &str) -> Option<&'static Language> {
    lang::find(&tag.split(['-', '_']).next()?.to_lowercase())
}

/// Every text of the app by its English one, in the language of this tag.
/// Empty for English, and for one there's no file for.
#[uniffi::export]
pub fn words(tag: &str) -> HashMap<String, String> {
    let file = of(tag).and_then(|l| FILES.iter().find(|(code, _)| *code == l.code));
    file.and_then(|(_, text)| fsc_core::ui_text::parse(text).ok()).unwrap_or_default()
}

/// For hearing what a voice is like in the language of this tag. (Nothing about
/// politics, war or religion.)
#[uniffi::export]
pub fn sample(tag: &str) -> String {
    match of(tag) {
        Some(l) if !l.is_english() => l.phrases.sample.into(),
        _ => "An octopus has three hearts, and one of them stops while it swims. Perhaps that's why it would rather crawl along the sea floor.".into(),
    }
}

/// An answer as it's to be spoken, sentence by sentence as it arrives.
#[derive(uniffi::Object)]
pub struct Sentences(Mutex<SentenceBuffer>);

#[uniffi::export]
impl Sentences {
    /// `tag`: the language it's in.
    #[uniffi::constructor]
    pub fn new(tag: &str) -> Self {
        let mut buffer = SentenceBuffer::default();
        buffer.set_language(of(tag).unwrap_or_else(lang::english));
        Self(Mutex::new(buffer))
    }

    /// More of it: the sentences that are complete now.
    pub fn push(&self, text: &str) -> Vec<String> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).push(text)
    }

    /// That was all: what's left of it.
    pub fn flush(&self) -> Option<String> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fsc_core::ui_text;
    use std::collections::BTreeSet;

    /// The texts in `tr("…")` in the app's own code, and those the computer
    /// sends, which the app says in its language.
    fn shown() -> BTreeSet<String> {
        let mut keys: BTreeSet<String> = crate::message::ERRORS.iter().map(|e| e.to_string()).collect();
        let app = concat!(env!("CARGO_MANIFEST_DIR"), "/../../android/app/src/main/java/io/github/manofjello/custardfish");
        for file in std::fs::read_dir(app).unwrap() {
            let code = std::fs::read_to_string(file.unwrap().path()).unwrap();
            for (at, _) in code.match_indices("tr(") {
                if code[..at].ends_with(|c: char| c.is_alphanumeric() || c == '_') {
                    continue;
                }
                let Some(rest) = code[at + 3..].trim_start().strip_prefix('"') else { continue };
                let key = &rest[..rest.find('"').unwrap()];
                assert!(!key.contains(['$', '\\']), "{key:?}: values go in with {{name}}");
                keys.insert(key.into());
            }
        }
        keys
    }

    #[test]
    fn every_language_has_every_text_and_no_more() {
        let keys = shown();
        assert!(keys.len() > 80, "{}", keys.len());
        let mut wrong = Vec::new();
        for l in lang::LANGUAGES.iter().filter(|l| !l.is_english()) {
            let (code, text) = FILES.iter().find(|(c, _)| *c == l.code).unwrap_or_else(|| panic!("no ui/{}.toml", l.code));
            let have = ui_text::parse(text).unwrap();
            wrong.extend(keys.iter().filter(|k| !have.contains_key(*k)).map(|k| format!("ui/{code}.toml lacks {k:?}")));
            wrong.extend(have.keys().filter(|k| !keys.contains(*k)).map(|k| format!("ui/{code}.toml has {k:?}, which isn't shown")));
            for (k, v) in &have {
                if v.trim().is_empty() || ui_text::placeholders(k) != ui_text::placeholders(v) {
                    wrong.push(format!("ui/{code}.toml: {k:?} -> {v:?}"));
                }
            }
            // The item they're to choose there is called this.
            assert_eq!(have["Connect a phone…"], ui_text::tr_in(code, "Connect a phone…"), "{code}");
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// The word at the top is drawn in dots, which have room for so many, or
    /// written where they have no such letters.
    #[test]
    fn the_word_at_the_top_has_room() {
        let words = ["HELLO", "ALLOW?", "PAUSED", "LOCKED", "OPENING", "LISTENING", "THINKING", "REACHING", "SPEAKING", "READY", "SETTINGS", "SCAN"];
        let mut wrong = Vec::new();
        for (code, text) in FILES {
            let table = ui_text::parse(text).unwrap();
            let written = matches!(*code, "zh" | "ja" | "ko" | "ar" | "hi" | "vi");
            for w in words {
                let word = &table[w];
                if word.chars().count() > 13 || !(written || crate::look::draws(word)) {
                    wrong.push(format!("{code}: {word}"));
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:?}");
    }

    #[test]
    fn a_tag_has_its_language() {
        assert_eq!(words("de-AT")["Stop"], "Stopp");
        assert_eq!(words("ja-JP")["Send"], "送信");
        assert!(words("en-GB").is_empty() && words("nb-NO").is_empty() && words("").is_empty());
        assert_eq!(sample("de-DE"), "Hallo. So klinge ich.");
    }
}
