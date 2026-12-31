//! File names as they're said, for Supertonic. It ran "notes.txt" together
//! into "notes duxed" or left the end out: of sixteen names in six voices,
//! whisper got 46 of 192 right, and 155 with "dot" and the letters written out
//! as they sound (2026-12-31): "notes dot tee ex tee". The other languages were
//! as bad, with 60 of 360, and are helped the same way.

/// Endings that aren't said as they're written: how English says them, and
/// the others where that isn't letter by letter.
const SAID: [(&str, &str, Option<&str>); 29] = [
    ("json", "jason", Some("jason")),
    ("jsonl", "jason ell", Some("jason L")),
    ("toml", "tommel", Some("toml")),
    ("yaml", "yammel", Some("yaml")),
    ("yml", "yammel", Some("yaml")),
    ("py", "pie", None),
    // "Conf" was heard as "com".
    ("conf", "con eff", Some("conf")),
    ("env", "ee en vee", None),
    ("docx", "dock ex", None),
    ("doc", "dock", Some("doc")),
    ("jpg", "jay peg", None),
    ("jpeg", "jay peg", None),
    ("webp", "web pee", Some("webp")),
    ("mp3", "em pee three", None),
    ("mp4", "em pee four", None),
    ("m4a", "em four ay", None),
    ("7z", "seven zee", None),
    ("ps1", "pee ess one", None),
    ("sql", "sequel", None),
    ("sqlite", "sequel light", Some("sqlite")),
    ("tmp", "temp", Some("temp")),
    ("bak", "back", Some("bak")),
    ("ogg", "og", None),
    ("flac", "flack", Some("flac")),
    ("ini", "inny", Some("ini")),
    ("wav", "wave", Some("wav")),
    ("bashrc", "bash are see", Some("bash R C")),
    ("zshrc", "zee ess aitch are see", Some("Z S H R C")),
    ("gitignore", "git ignore", Some("git ignore")),
];
/// Endings that are words.
const WORDS: [&str; 26] = [
    "config", "log", "lock", "zip", "tar", "gif", "bash", "fish", "java", "swift", "patch", "diff", "service", "desktop", "socket", "timer",
    "local", "example", "bat", "bin", "iso", "text", "key", "theme", "gitconfig", "profile",
];
/// Endings said letter by letter.
const SPELLED: [&str; 49] = [
    "txt", "md", "pdf", "png", "svg", "csv", "tsv", "xml", "html", "htm", "css", "scss", "js", "jsx", "mjs", "ts", "tsx", "rs", "c", "h", "cpp",
    "hpp", "cc", "cs", "rb", "php", "kt", "sh", "zsh", "exe", "dll", "msi", "deb", "rpm", "apk", "dmg", "gz", "xz", "bz", "xls", "xlsx", "ppt",
    "pptx", "odt", "rtf", "cfg", "qml", "db", "mov",
];

/// The letters from a to z where writing out how they sound was understood
/// better than "T X T".
fn letters(lang: &str) -> Option<&'static str> {
    Some(match lang {
        "en" => "ay,bee,see,dee,ee,eff,gee,aitch,eye,jay,kay,ell,em,en,oh,pee,cue,are,ess,tee,you,vee,double you,ex,why,zee",
        "bg" => "ей,би,си,ди,и,еф,джи,ейч,ай,джей,кей,ел,ем,ен,оу,пи,кю,ар,ес,ти,ю,ви,дабъл ю,екс,уай,зед",
        "uk" => "ей,бі,сі,ді,і,еф,джі,ейч,ай,джей,кей,ел,ем,ен,оу,пі,к'ю,ар,ес,ті,ю,ві,дабл ю,екс,вай,зед",
        "el" => "έι,μπι,σι,ντι,ι,εφ,τζι,έιτς,άι,τζέι,κέι,ελ,εμ,εν,όου,πι,κιου,αρ,ες,τι,γιου,βι,ντάμπλγιου,εξ,γουάι,ζεντ",
        "fr" => "a,bé,cé,dé,e,effe,gé,ache,i,ji,ka,elle,emme,enne,o,pé,cu,erre,esse,té,u,vé,double vé,ixe,i grec,zède",
        "hu" => "á,bé,cé,dé,é,eff,gé,há,í,jé,ká,el,em,enn,ó,pé,kú,er,es,té,ú,vé,dupla vé,iksz,ipszilon,zé",
        "vi" => "a,bê,xê,đê,e,ép,giê,hát,i,gi,ca,lờ,em,en,o,pê,quy,e-rờ,ét,tê,u,vê,vê kép,ích,y dét,dét",
        _ => return None,
    })
}

/// The dot of a file's name.
fn dot(lang: &str) -> &'static str {
    match lang {
        "ar" => "نقطة",
        "bg" | "ru" => "точка",
        "cs" => "tečka",
        "da" => "punktum",
        "de" => "Punkt",
        "el" => "τελεία",
        "es" | "it" => "punto",
        "et" | "sv" => "punkt",
        "fi" => "piste",
        "fr" => "point",
        "hi" => "डॉट",
        "hr" => "točka",
        "hu" => "pont",
        "id" => "titik",
        "ja" => "ドット",
        "ko" => "점",
        "lt" => "taškas",
        "lv" => "punkts",
        "nl" => "punt",
        "pl" => "kropka",
        "pt" => "ponto",
        "ro" => "punct",
        "sk" => "bodka",
        "sl" => "pika",
        "tr" => "nokta",
        "uk" => "крапка",
        "vi" => "chấm",
        _ => "dot",
    }
}

/// `end` letter by letter.
fn spelled(end: &str, lang: &str) -> String {
    if let Some(names) = letters(lang) {
        let names: Vec<&str> = names.split(',').collect();
        let said = end.chars().map(|c| match c {
            'a'..='z' => names[(c as u8 - b'a') as usize].to_string(),
            c => c.to_string(),
        });
        return said.collect::<Vec<_>>().join(" ");
    }
    // Whichever was understood better.
    let between = if matches!(lang, "ar" | "cs" | "da" | "de" | "et" | "fi" | "hi" | "id" | "lt" | "lv" | "nl" | "pt") { "-" } else { " " };
    end.to_uppercase().chars().map(String::from).collect::<Vec<_>>().join(between)
}

/// How the ending `end` is said, if it's one of a file's.
fn ending(end: &str, lang: &str) -> Option<String> {
    // "PDF" and "pdf", but not the "Log" of "It's done.Log in again".
    if end.chars().any(|c| c.is_ascii_uppercase()) && end.chars().any(|c| c.is_ascii_lowercase()) {
        return None;
    }
    let end = end.to_ascii_lowercase();
    if let Some((_, english, other)) = SAID.iter().find(|(e, ..)| *e == end) {
        let said = if lang == "en" { Some(*english) } else { *other };
        return Some(said.map_or_else(|| spelled(&end, lang), str::to_string));
    }
    if WORDS.contains(&end.as_str()) {
        return Some(end);
    }
    SPELLED.contains(&end.as_str()).then(|| spelled(&end, lang))
}

/// `text` with its file names as they're said, and its spaces single.
pub fn said(text: &str, lang: &str) -> String {
    text.split_whitespace().map(|w| word(w, lang).unwrap_or_else(|| w.to_string())).collect::<Vec<_>>().join(" ")
}

/// One word of the text, if there's a file's name in it: "(src/main.rs:42)."
fn word(word: &str, lang: &str) -> Option<String> {
    if word.contains('@') || word.contains("://") {
        return None;
    }
    let mut found = false;
    let mut out = String::with_capacity(word.len() + 16);
    for part in word.split(['/', '\\']) {
        // The dots of "./build.sh" would end the sentence.
        if !part.contains(char::is_alphanumeric) {
            out.extend(part.chars().filter(|c| *c != '.'));
            continue;
        }
        if !out.is_empty() && !out.ends_with(['"', '“', '„', '«', '(', '\'', '‘']) {
            out.push(' ');
        }
        let said = name(part, lang);
        found |= said.is_some();
        out.push_str(said.as_deref().unwrap_or(part));
    }
    found.then_some(out)
}

/// A file's name with whatever is joined to it, or `None` if it's nothing
/// that needs help.
fn name(text: &str, lang: &str) -> Option<String> {
    if lang == "en" {
        let alone = text.trim_matches(|c: char| !c.is_alphanumeric());
        let known = [("readme", "reed me"), ("todo", "to do"), ("src", "source")];
        if let Some((_, said)) = known.iter().find(|(n, _)| alone.eq_ignore_ascii_case(n)) {
            return Some(text.replacen(alone, said, 1));
        }
    }
    // The last dot with an ending after it. More may follow that without a
    // space: "notes.txt's", "notes.txt를", "main.rs:42".
    let mut dots = text.rmatch_indices('.').map(|(at, _)| at);
    let (at, end, said) = dots.find_map(|at| {
        let after = &text[at + 1..];
        let end = &after[..after.find(|c: char| !c.is_ascii_alphanumeric()).unwrap_or(after.len())];
        Some((at, end, ending(end, lang)?))
    })?;
    let (stem, after) = (&text[..at], &text[at + 1 + end.len()..]);
    // It goes on: "main.rs.example.com", "read.me_first".
    if after.starts_with('_') || after.trim_end_matches('.').strip_prefix('.').is_some_and(|a| a.starts_with(char::is_alphanumeric)) {
        return None;
    }
    let bare = stem.trim_start_matches(|c: char| !c.is_alphanumeric());
    // Not the "a.c." and "N.Y.C." of abbreviations, nor "...text".
    if end.len() == 1 && bare.split('.').all(|part| part.chars().count() < 2) || bare.is_empty() && stem.ends_with('.') {
        return None;
    }
    let line = after.strip_prefix(':').filter(|a| a.starts_with(|c: char| c.is_ascii_digit()));
    let after = match line {
        // Not the column.
        Some(line) => {
            let digits = line.find(|c: char| !c.is_ascii_digit()).unwrap_or(line.len());
            let rest = line[digits..].trim_start_matches(|c: char| c == ':' || c.is_ascii_digit());
            format!("{}{}{rest}", if lang == "en" { ", line " } else { ", " }, &line[..digits])
        }
        None => after.to_string(),
    };
    // "backup.tar.gz" has two.
    let stem = name(stem, lang).unwrap_or_else(|| stem.to_string());
    let space = if stem.ends_with(char::is_alphanumeric) { " " } else { "" };
    Some(format!("{stem}{space}{} {said}{after}", dot(lang)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_said_as_people_do() {
        for (text, want) in [
            ("May I edit notes.txt?", "May I edit notes dot tee ex tee?"),
            ("I saved it in \"report.docx\", and (photo.PNG).", "I saved it in \"report dot dock ex\", and (photo dot pee en gee)."),
            ("See src/main.rs:42 or lib.rs:7:3.", "See source main dot are ess, line 42 or lib dot are ess, line 7."),
            ("The README, and README.md", "The reed me, and reed me dot em dee"),
            ("Add it to ~/.bashrc, .gitignore and .env.", "Add it to ~ dot bash are see, dot git ignore and dot ee en vee."),
            ("backup.tar.gz, vite.config.js, all .txt files", "backup dot tar dot gee zee, vite dot config dot jay ess, all dot tee ex tee files"),
            ("Node.js reads package.json: song.mp3's too", "Node dot jay ess reads package dot jason: song dot em pee three's too"),
            ("Run ./build.sh, (../src/lib.rs) and \"./a.py\"", "Run build dot ess aitch, (source lib dot are ess) and \"a dot pie\""),
            ("a.txt,b.txt", "a dot tee ex tee,b dot tee ex tee"),
        ] {
            assert_eq!(said(text, "en"), want);
        }
    }

    #[test]
    fn in_other_languages() {
        for (lang, text, want) in [
            ("de", "Darf ich übersicht.txt und song.mp3 ändern?", "Darf ich übersicht Punkt T-X-T und song Punkt M-P-3 ändern?"),
            ("fr", "Je lis src/notes.txt.", "Je lis src notes point té ixe té."),
            ("ja", "notes.txtを読みました。", "notes ドット T X Tを読みました。"),
            ("ko", "package.json을 열까요?", "package 점 jason을 열까요?"),
            ("es", "Lee main.rs:42, por favor", "Lee main punto R S, 42, por favor"),
        ] {
            assert_eq!(said(text, lang), want);
        }
    }

    #[test]
    fn the_rest_stays() {
        for text in [
            "The U.S. economy, e.g. at 9 a.m. or v1.2, 3.5 and 0.41.0",
            "wiki.archlinux.org, example.com and me@example.sh",
            "It's done.Log in again... and so on.",
            "and/or, ./configure, .NET, a.c. and ...text",
            "He moved to N.Y.C. from a G.m.b.H. in D.C.",
            "main.rs.example.com, 15:30, 16:9 and z.B. d.h.",
            "",
        ] {
            assert_eq!(said(text, "en"), text);
            assert_eq!(said(text, "de"), text);
        }
    }

    #[test]
    fn every_language_has_its_words() {
        for l in fsc_core::lang::LANGUAGES.iter().filter(|l| l.code != "en" && l.code != "zh") {
            assert_ne!(dot(l.code), "dot", "{}", l.code);
        }
        for l in ["en", "bg", "uk", "el", "fr", "hu", "vi"] {
            assert_eq!(letters(l).unwrap().split(',').count(), 26, "{l}");
        }
    }
}
