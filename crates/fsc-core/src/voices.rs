//! The voices offered for each language: Supertonic 3's ten, which each speak
//! 31 of FSC's languages (`SUPERTONIC`), and FSC's own for it (`OWN`), which
//! are built in. They're named "en-F1-supertonic", so a voice's name always
//! starts with its language.

pub struct VoiceInfo {
    /// Language code, as in `lang::Language::code`.
    pub lang: &'static str,
    /// As in `voice.piper_voice`: "en-F1-supertonic".
    pub key: &'static str,
    /// For the menu: "Supertonic F1".
    pub label: &'static str,
}

/// All voices come in one download, of this many MB.
pub const DOWNLOAD_MB: u32 = 401;

pub fn for_language(code: &str) -> impl Iterator<Item = &'static VoiceInfo> + '_ {
    OWN.iter().chain(SUPERTONIC).filter(move |v| v.lang == code)
}

pub fn find(key: &str) -> Option<&'static VoiceInfo> {
    OWN.iter().chain(SUPERTONIC).find(|v| v.key == key)
}

/// A voice's language and its style, which names its file: "en-F1-supertonic"
/// is ("en", "F1"). `None` if there's no such voice.
pub fn parts(key: &str) -> Option<(&'static str, &'static str)> {
    let v = find(key)?;
    Some((v.lang, v.key.split('-').nth(1)?))
}

/// The voice with that style in language `code`, if there is one.
fn styled(code: &str, style: &str) -> Option<&'static str> {
    for_language(code).find(|v| v.key.split('-').nth(1) == Some(style)).map(|v| v.key)
}

/// `voice` in another language, if it's one that speaks it.
pub fn in_language(voice: &str, code: &str) -> Option<&'static str> {
    styled(code, parts(voice)?.1)
}

/// The voice for `code` until another is picked; `None` for a language
/// Supertonic doesn't speak.
pub fn usual(code: &str) -> Option<&'static str> {
    styled(code, "M5")
}

/// What speaks in place of a voice from before 0.38, when they were Piper's
/// ("en_GB-alan-medium"), or of one of our own in a language it doesn't
/// speak: a woman's for a woman's.
pub fn in_place_of(old: &str, code: &str) -> Option<&'static str> {
    const WOMEN: [&str; 30] = [
        "alba", "alma", "amy", "anna", "berta", "cori", "daniela", "gosia", "hfc_female", "hifi_tts_92", "huayan", "irina", "jenny_dioco",
        "kasandra", "kathleen", "kerstin", "kristin", "kss", "lessac", "lisa", "ljspeech", "nathalie", "paola", "priyamvada", "serena",
        "siwis", "tetiana", "vais1000", "BritishWoman", "NewYorkWoman",
    ];
    let woman = WOMEN.contains(&old.split('-').nth(1)?);
    styled(code, if woman { "F5" } else { "M5" })
}

/// Supertonic's voices: five women's and five men's.
pub const SUPERTONIC_STYLES: [&str; 10] = ["F1", "F2", "F3", "F4", "F5", "M1", "M2", "M3", "M4", "M5"];

/// Each language with each voice.
macro_rules! supertonic {
    ($($lang:literal)*) => { &[$(
        supertonic!($lang, "F1"), supertonic!($lang, "F2"), supertonic!($lang, "F3"), supertonic!($lang, "F4"), supertonic!($lang, "F5"),
        supertonic!($lang, "M1"), supertonic!($lang, "M2"), supertonic!($lang, "M3"), supertonic!($lang, "M4"), supertonic!($lang, "M5"),
    )*] };
    ($lang:literal, $style:literal) => {
        VoiceInfo { lang: $lang, key: concat!($lang, "-", $style, "-supertonic"), label: concat!("Supertonic ", $style) }
    };
}

/// Of the languages FSC speaks, all but Chinese.
pub static SUPERTONIC: &[VoiceInfo] =
    supertonic!(
    "ar" "bg" "cs" "da" "de" "el" "en" "es" "et" "fi" "fr" "hi" "hr" "hu" "id" "it" "ja" "ko" "lt" "lv" "nl" "pl" "pt" "ro" "ru" "sk" "sl" "sv" "tr" "uk" "vi"
);

/// FSC's own voices, each made from the averages of many people's (see
/// docs/DEVELOPING.md). English only: that's where their accents were tried.
/// Called by language, not by region: a voice keeps only part of an accent. The
/// keys of the US ones still say where their speakers came from, as people's
/// settings have them.
pub static OWN: &[VoiceInfo] = &[
    VoiceInfo { lang: "en", key: "en-BritishWoman-supertonic", label: "British English woman" },
    VoiceInfo { lang: "en", key: "en-BritishMan-supertonic", label: "British English man" },
    VoiceInfo { lang: "en", key: "en-NewYorkWoman-supertonic", label: "US English woman" },
    VoiceInfo { lang: "en", key: "en-NewYorkMan-supertonic", label: "US English man" },
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names() {
        assert_eq!(SUPERTONIC.len(), 310);
        assert!(OWN.iter().chain(SUPERTONIC).all(|v| crate::lang::find(v.lang).is_some() && parts(v.key).is_some_and(|(l, _)| l == v.lang)));
        assert_eq!(parts("de-M3-supertonic"), Some(("de", "M3")));
        assert_eq!(parts("en-NewYorkMan-supertonic"), Some(("en", "NewYorkMan")));
        for other in ["en_GB-alan-medium", "en-M6-supertonic", "zh-M1-supertonic", "fr-NewYorkMan-supertonic", "supertonic", "-supertonic", ""] {
            assert_eq!(parts(other), None, "{other}");
        }
    }

    #[test]
    fn voices_in_other_languages() {
        assert_eq!(in_language("en-F2-supertonic", "fr"), Some("fr-F2-supertonic"));
        assert_eq!(in_language("en-F2-supertonic", "zh"), None);
        assert_eq!(in_language("en-BritishWoman-supertonic", "fr"), None);
        assert_eq!(in_language("en-BritishWoman-supertonic", "en"), Some("en-BritishWoman-supertonic"));
        assert_eq!(usual("de"), Some("de-M5-supertonic"));
        assert_eq!(usual("zh"), None);
    }

    #[test]
    fn voices_from_before() {
        assert_eq!(in_place_of("en_GB-alan-medium", "en"), Some("en-M5-supertonic"));
        assert_eq!(in_place_of("en_US-lessac-high", "en"), Some("en-F5-supertonic"));
        assert_eq!(in_place_of("uk_UA-tetiana-high", "uk"), Some("uk-F5-supertonic"));
        assert_eq!(in_place_of("zh_CN-huayan-medium", "zh"), None);
        assert_eq!(in_place_of("alan", "en"), None);
        assert_eq!(in_place_of("en-BritishWoman-supertonic", "fr"), Some("fr-F5-supertonic"));
        assert_eq!(in_place_of("en-NewYorkMan-supertonic", "fr"), Some("fr-M5-supertonic"));
    }

    #[test]
    fn a_voice_for_what_is_spoken() {
        let voice = |language: &str, voice: &str| crate::config::voice_for(&crate::lang::resolve(language), voice);
        assert_eq!(voice("fr", "en-F2-supertonic"), "fr-F2-supertonic");
        assert_eq!(voice("zh", "en-F2-supertonic"), "");
        // Not listed: any voice will do, and an old one's language is kept.
        assert_eq!(voice("auto", "de-F2-supertonic"), "de-F2-supertonic");
        assert_eq!(voice("auto", "de_DE-thorsten-medium"), "de-M5-supertonic");
        assert_eq!(voice("auto", ""), "en-M5-supertonic");
        assert_eq!(voice("th", ""), "en-M5-supertonic");
        // Norwegian was listed until 0.38.
        assert_eq!(crate::lang::resolve("nb").whisper, "no");
        for l in ["no", "nb"] {
            assert_eq!(voice(l, "no_NO-talesyntese-medium"), "");
            assert_eq!(voice(l, ""), "");
            assert_eq!(voice(l, "da-F1-supertonic"), "da-F1-supertonic", "picked for it since");
        }
        assert_eq!(voice("en", "no_NO-talesyntese-medium"), "en-M5-supertonic");
    }
}
