//! Words in other alphabets written as they sound in English's, roughly, to
//! find an English wake phrase in them: whisper, hearing Russian, writes
//! "custard fish" as "Кастерд фиш", Korean as "커스터드 피쉬", Japanese as
//! "カスタードフィッシュ". Only for comparing.

/// `word` (lower case) in plain Latin letters, as near as they come. Chinese
/// characters stay as they are.
pub(crate) fn latin(word: &str) -> String {
    if word.is_ascii() {
        return word.to_string();
    }
    let mut out = String::with_capacity(word.len());
    let letters: Vec<char> = word.chars().collect();
    let mut i = 0;
    while i < letters.len() {
        let c = letters[i];
        let next = letters.get(i + 1).copied();
        // Two letters for one sound.
        let pair = match (c, next) {
            ('д', Some('ж')) | ('τ', Some('ζ')) => "j",
            ('ν', Some('τ')) => "d",
            ('μ', Some('π')) => "b",
            ('γ', Some('κ' | 'γ')) => "g",
            ('ο', Some('υ' | 'ύ')) => "u",
            _ => "",
        };
        if !pair.is_empty() {
            out.push_str(pair);
            i += 2;
            continue;
        }
        match c as u32 {
            0x3041..=0x30FF => i += kana(&letters[i..], &mut out),
            0xAC00..=0xD7A3 => {
                hangul(c, &mut out);
                i += 1;
            }
            0x0900..=0x097F => {
                devanagari(c, next, &mut out);
                i += 1;
            }
            _ => {
                match letter(c) {
                    Some(s) => out.push_str(s),
                    None => out.push(c),
                }
                i += 1;
            }
        }
    }
    // Korean "피시", and Greek, which has no "sh".
    if letters.iter().any(|c| matches!(*c as u32, 0xAC00..=0xD7A3)) && out.ends_with("shi") {
        out.pop();
    }
    if letters.iter().any(|c| matches!(*c as u32, 0x0370..=0x03FF)) {
        out = out.replace("fis", "fish");
    }
    out
}

/// One letter that needs no other to tell its sound.
fn letter(c: char) -> Option<&'static str> {
    Some(match c {
        // Latin with marks.
        'à'..='å' | 'ā' | 'ă' | 'ą' | 'ạ' | 'ả' => "a",
        'è'..='ë' | 'ē' | 'ė' | 'ę' | 'ě' | 'ə' => "e",
        'ì'..='ï' | 'ī' | 'į' | 'ı' => "i",
        'ò'..='ö' | 'ø' | 'ō' | 'ő' | 'ơ' => "o",
        'ù'..='ü' | 'ū' | 'ů' | 'ű' | 'ų' | 'ư' => "u",
        'ý' | 'ÿ' => "y",
        'ş' | 'š' | 'ș' | 'ś' => "sh",
        'č' | 'ć' => "ch",
        // As in "garçon", often written without: "garcon".
        'ç' => "s",
        'ž' | 'ź' | 'ż' => "z",
        'ñ' | 'ń' | 'ň' | 'ņ' => "n",
        'ł' | 'ľ' | 'ļ' => "l",
        'ř' => "r",
        'ť' | 'ț' | 'ţ' => "t",
        'ď' | 'đ' => "d",
        'ğ' | 'ģ' => "g",
        'ķ' => "k",
        // Cyrillic.
        'а' | 'ъ' => "a",
        'б' => "b",
        'в' => "v",
        'г' | 'ґ' => "g",
        'д' => "d",
        'е' | 'ё' | 'є' | 'э' => "e",
        'ж' => "j",
        'з' => "z",
        'и' | 'і' | 'ї' | 'й' | 'ы' => "i",
        'к' => "k",
        'л' => "l",
        'м' => "m",
        'н' => "n",
        'о' => "o",
        'п' => "p",
        'р' => "r",
        'с' => "s",
        'т' => "t",
        'у' => "u",
        'ф' => "f",
        'х' => "h",
        'ц' => "ts",
        'ч' => "ch",
        'ш' | 'щ' => "sh",
        'ь' => "",
        'ю' => "yu",
        'я' => "ya",
        // Greek.
        'α' | 'ά' => "a",
        'β' => "v",
        'γ' => "g",
        'δ' => "d",
        'ε' | 'έ' => "e",
        'ζ' => "z",
        'η' | 'ή' | 'ι' | 'ί' | 'ϊ' | 'ΐ' | 'υ' | 'ύ' | 'ϋ' | 'ΰ' => "i",
        'θ' => "th",
        'κ' => "k",
        'λ' => "l",
        'μ' => "m",
        'ν' => "n",
        'ξ' => "ks",
        'ο' | 'ό' | 'ω' | 'ώ' => "o",
        'π' => "p",
        'ρ' => "r",
        'σ' | 'ς' => "s",
        'τ' => "t",
        'φ' => "f",
        'χ' => "h",
        'ψ' => "ps",
        // Arabic, which leaves short vowels out.
        'ا' | 'أ' | 'إ' | 'آ' | 'ى' => "a",
        'ب' => "b",
        'پ' => "p",
        'ت' | 'ط' => "t",
        'ث' | 'س' | 'ص' => "s",
        'ج' => "j",
        'چ' => "ch",
        'ح' | 'خ' | 'ه' | 'ة' => "h",
        'د' | 'ض' => "d",
        'ذ' | 'ز' | 'ظ' => "z",
        'ر' => "r",
        'ش' => "sh",
        'غ' | 'گ' => "g",
        'ف' => "f",
        'ڤ' => "v",
        'ق' | 'ك' | 'ک' => "k",
        'ل' => "l",
        'م' => "m",
        'ن' => "n",
        'و' | 'ؤ' => "u",
        'ي' | 'ی' | 'ئ' => "i",
        'ع' | 'ء' | '\u{064B}'..='\u{0652}' => "",
        _ => return None,
    })
}

/// A Korean syllable. English's bare consonants come with an "eu" there
/// ("스" for "s"), and its "f" as a "p".
fn hangul(c: char, out: &mut String) {
    const FIRST: [&str; 19] = ["g", "g", "n", "d", "d", "r", "m", "b", "b", "s", "s", "", "j", "j", "ch", "k", "t", "f", "h"];
    const VOWEL: [&str; 21] =
        ["a", "e", "ya", "e", "u", "e", "yu", "e", "o", "ua", "ue", "ue", "yo", "u", "uo", "ue", "ui", "yu", "", "i", "i"];
    const LAST: [&str; 28] = [
        "", "k", "k", "k", "n", "n", "n", "d", "l", "l", "l", "l", "l", "l", "l", "l", "m", "b", "b", "s", "s", "ng", "j", "ch", "k", "t", "p", "h",
    ];
    let n = c as usize - 0xAC00;
    let (first, vowel, last) = (n / 588, n % 588 / 28, n % 28);
    // "시" and "쉬" are "shi".
    if first == 9 && matches!(vowel, 16 | 20) {
        out.push_str("shi");
    } else {
        out.push_str(FIRST[first]);
        out.push_str(VOWEL[vowel]);
    }
    out.push_str(LAST[last]);
}

/// A Devanagari letter: a consonant says an "a" after it, unless a vowel's
/// sign or a virama follows, or the word ends.
fn devanagari(c: char, next: Option<char>, out: &mut String) {
    let consonant = match c {
        'क' | 'ख' | '\u{0958}' | '\u{0959}' => "k",
        'ग' | 'घ' | '\u{095A}' => "g",
        'ङ' | 'ञ' | 'ण' | 'न' => "n",
        'च' | 'छ' => "ch",
        'ज' | 'झ' => "j",
        '\u{095B}' => "z",
        'ट' | 'ठ' | 'त' | 'थ' => "t",
        'ड' | 'ढ' | 'द' | 'ध' | '\u{095C}' | '\u{095D}' => "d",
        'प' => "p",
        'फ' | '\u{095E}' => "f",
        'ब' | 'भ' => "b",
        'म' => "m",
        'य' => "y",
        'र' => "r",
        'ल' => "l",
        'व' => "v",
        'श' | 'ष' => "sh",
        'स' => "s",
        'ह' => "h",
        _ => "",
    };
    if !consonant.is_empty() {
        out.push_str(consonant);
        let signs = |n: char| matches!(n as u32, 0x093C | 0x093E..=0x094D);
        if next.is_some_and(|n| !signs(n)) {
            out.push('a');
        }
        return;
    }
    out.push_str(match c {
        'अ' | 'आ' | 'ा' => "a",
        'इ' | 'ई' | 'ि' | 'ी' => "i",
        'उ' | 'ऊ' | 'ु' | 'ू' => "u",
        'ए' | 'े' | 'ऍ' | 'ॅ' => "e",
        'ऐ' | 'ै' => "ai",
        'ओ' | 'ो' | 'ऑ' | 'ॉ' => "o",
        'औ' | 'ौ' => "au",
        'ऋ' | 'ृ' => "ri",
        'ं' | 'ँ' => "n",
        _ => "",
    });
}

/// The Japanese syllable `letters` starts with, and how many of them it is.
/// English's bare consonants come with a "u" or "o" there ("ス", "ド"), and
/// its "ar" as a long "a" ("ター").
fn kana(letters: &[char], out: &mut String) -> usize {
    // Hiragana as katakana.
    let at = |i: usize| letters.get(i).map(|&c| if matches!(c as u32, 0x3041..=0x3096) { char::from_u32(c as u32 + 0x60).unwrap_or(c) } else { c });
    let Some(c) = at(0) else { return 1 };
    let two = match (c, at(1)) {
        ('フ', Some('ァ')) => "fa",
        ('フ', Some('ィ')) => "fi",
        ('フ', Some('ェ')) => "fe",
        ('フ', Some('ォ')) => "fo",
        ('テ', Some('ィ')) => "ti",
        ('デ', Some('ィ')) => "di",
        ('ウ', Some('ィ')) => "ui",
        ('ウ', Some('ェ')) => "ue",
        ('シ', Some('ャ')) => "sha",
        ('シ', Some('ュ')) => "sh",
        ('シ', Some('ョ')) => "sho",
        ('シ', Some('ェ')) => "she",
        ('チ', Some('ャ')) => "cha",
        ('チ', Some('ュ')) => "chu",
        ('チ', Some('ョ')) => "cho",
        ('チ', Some('ェ')) => "che",
        ('ジ', Some('ャ')) => "ja",
        ('ジ', Some('ュ')) => "ju",
        ('ジ', Some('ョ')) => "jo",
        ('ジ', Some('ェ')) => "je",
        _ => "",
    };
    if !two.is_empty() {
        out.push_str(two);
        if two.ends_with('a') && at(2) == Some('ー') {
            out.push('r');
        }
        return 2;
    }
    let one = match c {
        'ア' | 'ァ' => "a",
        'イ' | 'ィ' => "i",
        'ウ' | 'ゥ' => "u",
        'エ' | 'ェ' => "e",
        'オ' | 'ォ' | 'ヲ' => "o",
        'カ' => "ka",
        'キ' => "ki",
        'ク' => "k",
        'ケ' => "ke",
        'コ' => "ko",
        'ガ' => "ga",
        'ギ' => "gi",
        'グ' => "g",
        'ゲ' => "ge",
        'ゴ' => "go",
        'サ' => "sa",
        'シ' => "shi",
        'ス' => "s",
        'セ' => "se",
        'ソ' => "so",
        'ザ' => "za",
        'ジ' | 'ヂ' => "ji",
        'ズ' | 'ヅ' => "z",
        'ゼ' => "ze",
        'ゾ' => "zo",
        'タ' => "ta",
        'チ' => "chi",
        'ツ' => "ts",
        'テ' => "te",
        'ト' => "t",
        'ダ' => "da",
        'デ' => "de",
        'ド' => "d",
        'ナ' => "na",
        'ニ' => "ni",
        'ヌ' => "nu",
        'ネ' => "ne",
        'ノ' => "no",
        'ハ' => "ha",
        'ヒ' => "hi",
        'フ' => "f",
        'ヘ' => "he",
        'ホ' => "ho",
        'バ' => "ba",
        'ビ' => "bi",
        'ブ' => "b",
        'ベ' => "be",
        'ボ' => "bo",
        'パ' => "pa",
        'ピ' => "pi",
        'プ' => "p",
        'ペ' => "pe",
        'ポ' => "po",
        'マ' => "ma",
        'ミ' => "mi",
        'ム' => "m",
        'メ' => "me",
        'モ' => "mo",
        'ヤ' | 'ャ' => "ya",
        'ユ' | 'ュ' => "yu",
        'ヨ' | 'ョ' => "yo",
        'ラ' => "ra",
        'リ' => "ri",
        'ル' => "l",
        'レ' => "re",
        'ロ' => "ro",
        'ワ' => "ua",
        'ヴ' => "v",
        'ン' => "n",
        // "ッ" and "ー" only lengthen.
        _ => "",
    };
    out.push_str(one);
    if one.ends_with('a') && at(1) == Some('ー') {
        out.push('r');
    }
    1
}

#[cfg(test)]
mod tests {
    use super::latin;

    #[test]
    fn as_they_sound() {
        for (word, sounds) in [
            ("custard", "custard"),
            ("кастерд", "kasterd"),
            ("фиш", "fish"),
            ("джарвис", "jarvis"),
            ("къстърд", "kastard"),
            ("κάσταρντ", "kastard"),
            ("φις", "fish"),
            ("कस्टर्ड", "kastard"),
            ("फिश", "fish"),
            ("커스터드", "kustud"),
            ("피시", "fish"),
            ("피쉬", "fish"),
            ("カスタードフィッシュ", "kastardfish"),
            ("フィッシュスティックス", "fishstiks"),
            ("كاسترد", "kastrd"),
            ("فيش", "fish"),
            ("fiş", "fish"),
            ("小助手", "小助手"),
        ] {
            assert_eq!(latin(word), sounds, "{word}");
        }
    }
}
