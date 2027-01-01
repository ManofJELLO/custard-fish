//! The voices offered for each language: Supertonic 3's ten (`SUPERTONIC`), and
//! FSC's own for it (`OWN`), which are built in. Each speaks 31 of FSC's
//! languages. They're named "en-F1-supertonic", so a voice's name always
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
/// ("en_GB-alan-medium"): a woman's for a woman's.
pub fn in_place_of(old: &str, code: &str) -> Option<&'static str> {
    const WOMEN: [&str; 28] = [
        "alba", "alma", "amy", "anna", "berta", "cori", "daniela", "gosia", "hfc_female", "hifi_tts_92", "huayan", "irina", "jenny_dioco",
        "kasandra", "kathleen", "kerstin", "kristin", "kss", "lessac", "lisa", "ljspeech", "nathalie", "paola", "priyamvada", "serena",
        "siwis", "tetiana", "vais1000",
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
    ($lang:literal, $style:literal) => { voice!($lang, $style, concat!("Supertonic ", $style)) };
}

macro_rules! own {
    ($($lang:literal)*) => { &[$(
        voice!($lang, "BritishWoman", "British English woman"), voice!($lang, "BritishMan", "British English man"),
        voice!($lang, "NewYorkWoman", "US English woman"), voice!($lang, "NewYorkMan", "US English man"),
        voice!($lang, "NigerianWoman", "Nigerian English woman"), voice!($lang, "NigerianMan", "Nigerian English man"),
        voice!($lang, "AustralianWoman", "Australian English woman"), voice!($lang, "AustralianMan", "Australian English man"),
        voice!($lang, "FrenchWoman", "French woman"), voice!($lang, "CanadianFrenchMan", "Canadian French man"),
        voice!($lang, "GermanWoman", "German woman"), voice!($lang, "GermanMan", "German man"),
        voice!($lang, "PolishWoman", "Polish woman"), voice!($lang, "PolishMan", "Polish man"),
        voice!($lang, "RussianWoman", "Russian woman"), voice!($lang, "RussianMan", "Russian man"),
        voice!($lang, "ArabicWoman", "Arabic woman"), voice!($lang, "ArabicMan", "Arabic man"),
        voice!($lang, "LatinAmericanWoman", "Latin American Spanish woman"), voice!($lang, "LatinAmericanMan", "Latin American Spanish man"),
    )*] };
}

macro_rules! voice {
    ($lang:literal, $style:literal, $label:expr) => { VoiceInfo { lang: $lang, key: concat!($lang, "-", $style, "-supertonic"), label: $label } };
}

/// `$voices!` for the languages Supertonic speaks: of FSC's, all but Chinese.
macro_rules! each_language {
    ($voices:ident) => {
        $voices!(
            "ar" "bg" "cs" "da" "de" "el" "en" "es" "et" "fi" "fr" "hi" "hr" "hu" "id" "it" "ja" "ko" "lt" "lv" "nl" "pl" "pt" "ro" "ru" "sk" "sl" "sv" "tr" "uk" "vi"
        )
    };
}

pub static SUPERTONIC: &[VoiceInfo] = each_language!(supertonic);

/// FSC's own voices, each made from the averages of many people's (see
/// docs/DEVELOPING.md). Called by the region and language those people's speech
/// was from, whatever the voice speaks now. The keys of the US ones say New
/// York, as people's settings have them.
pub static OWN: &[VoiceInfo] = each_language!(own);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names() {
        assert_eq!((SUPERTONIC.len(), OWN.len()), (310, 620));
        assert!(OWN.iter().chain(SUPERTONIC).all(|v| crate::lang::find(v.lang).is_some() && parts(v.key).is_some_and(|(l, _)| l == v.lang)));
        assert_eq!(parts("de-M3-supertonic"), Some(("de", "M3")));
        assert_eq!(parts("en-NewYorkMan-supertonic"), Some(("en", "NewYorkMan")));
        for other in ["en_GB-alan-medium", "en-M6-supertonic", "zh-M1-supertonic", "zh-NewYorkMan-supertonic", "supertonic", "-supertonic", ""] {
            assert_eq!(parts(other), None, "{other}");
        }
    }

    #[test]
    fn voices_in_other_languages() {
        assert_eq!(in_language("en-F2-supertonic", "fr"), Some("fr-F2-supertonic"));
        assert_eq!(in_language("en-F2-supertonic", "zh"), None);
        assert_eq!(in_language("en-BritishWoman-supertonic", "fr"), Some("fr-BritishWoman-supertonic"));
        assert_eq!(in_language("es-LatinAmericanMan-supertonic", "ja"), Some("ja-LatinAmericanMan-supertonic"));
        assert_eq!(in_language("fr-CanadianFrenchMan-supertonic", "ar"), Some("ar-CanadianFrenchMan-supertonic"));
        assert_eq!(in_language("de-GermanWoman-supertonic", "fr"), Some("fr-GermanWoman-supertonic"));
        assert_eq!(in_language("pl-PolishWoman-supertonic", "cs"), Some("cs-PolishWoman-supertonic"));
        assert_eq!(in_language("en-NigerianMan-supertonic", "zh"), None);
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
    }

    #[test]
    fn a_voice_for_what_is_spoken() {
        let voice = |language: &str, voice: &str| crate::config::voice_for(&crate::lang::resolve(language), voice);
        assert_eq!(voice("fr", "en-F2-supertonic"), "fr-F2-supertonic");
        assert_eq!(voice("fr", "en-BritishWoman-supertonic"), "fr-BritishWoman-supertonic");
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
