//! The languages the assistant can talk in: for each, what it says
//! itself (permission questions, prompts), and the words that answer a
//! permission question or come before the wake phrase. Their voices are in
//! `voices`.
//!
//! `voice.language` picks one by code ("de"); empty follows the desktop's
//! locale. Speech recognition (whisper) uses the same code.

/// What a permission question is about, so it can be asked in any language.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AskKind {
    Command,
    Edit,
    Write,
    Delete,
    Move,
    Read,
    WebSearch,
    OpenPage,
    SearchFiles,
    Think,
    /// Some other tool, named on the card.
    #[default]
    Tool,
}

/// Words that answer a permission question. Read together with English's,
/// since many people say "okay" or "no" whatever they speak.
pub struct AnswerWords {
    /// Mean "allow and don't ask again" (removed before the rest is read).
    pub always: &'static [&'static str],
    /// Any of these anywhere means no.
    pub deny: &'static [&'static str],
    /// Unsure: ask again rather than guess.
    pub hedges: &'static [&'static str],
    /// A reply starting with one of these is a question.
    pub question_starts: &'static [&'static str],
    /// Words that say yes.
    pub consent: &'static [&'static str],
    /// Words that may go with a yes without changing it.
    pub filler: &'static [&'static str],
    /// Agreeing phrases that contain a negative word ("no problem").
    pub agree: &'static [&'static str],
}

/// What the assistant says itself.
pub struct Phrases {
    /// The question for each `AskKind`, in its order; `{}` is the tool.
    pub questions: [&'static str; 11],
    /// For a tool it can't name.
    pub use_a_tool: &'static str,
    pub yes_no: &'static str,
    /// Before asking again after an answer it couldn't read.
    pub sorry: &'static str,
    /// Said when a spoken question's answer takes looking up.
    pub checking: &'static str,
    /// Said by a newly chosen voice.
    pub sample: &'static str,
    /// Said instead of a code block.
    pub code_on_screen: &'static str,
    /// Said in place of long inline code, mid-sentence.
    pub command_on_screen: &'static str,
}

pub struct Language {
    /// ISO 639-1, as whisper and `voice.language` take it.
    pub code: &'static str,
    /// In English, for the agent's instructions.
    pub name: &'static str,
    /// In itself, for the menu.
    pub native: &'static str,
    pub answers: AnswerWords,
    /// Words people put before a name when they call it.
    pub wake_fillers: &'static [&'static str],
    pub phrases: Phrases,
}

impl Language {
    /// The permission question for `kind`, about `tool` where it names one
    /// (an ACP agent's unnamed tool comes as "Tool").
    pub fn question(&self, kind: AskKind, tool: &str) -> String {
        let tool = tool.trim();
        if kind == AskKind::Tool && (tool.is_empty() || tool == "Tool") {
            return self.phrases.use_a_tool.to_string();
        }
        self.phrases.questions[kind as usize].replace("{}", tool)
    }

    pub fn is_english(&self) -> bool {
        self.code == "en"
    }

    /// For the agent's instructions; `None` for English, which needs none.
    pub fn instruction(&self) -> Option<String> {
        (!self.is_english()).then(|| {
            format!(
                "The user speaks {} ({}). Reply in {} unless they ask for another language.",
                self.name, self.native, self.name
            )
        })
    }
}

/// A Chinese character (CJK ideograph). Chinese is written without spaces,
/// so each counts as a word of its own when matching words.
pub fn is_han(c: char) -> bool {
    matches!(c as u32, 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x20000..=0x2A6DF)
}

/// A Korean syllable block, which carries about as much as a Chinese
/// character.
pub fn is_hangul(c: char) -> bool {
    matches!(c as u32, 0xAC00..=0xD7A3)
}

/// Japanese's own letters, a syllable each.
pub fn is_kana(c: char) -> bool {
    matches!(c as u32, 0x3040..=0x30FF)
}

/// Written without spaces, so counted and matched a character at a time:
/// Chinese characters and hiragana. Not katakana: a run of it is a word
/// ("キャンセル").
pub fn is_unspaced(c: char) -> bool {
    is_han(c) || matches!(c as u32, 0x3040..=0x309F)
}

/// A letter that says a syllable or more: a Chinese character, a Korean
/// syllable, a Japanese one.
pub fn is_dense(c: char) -> bool {
    is_han(c) || is_hangul(c) || is_kana(c)
}

/// How much text this is, in letters: a Chinese character, or a Korean or
/// Japanese syllable, counts as two.
pub fn weight(s: &str) -> usize {
    s.chars().filter(|c| is_word_char(*c)).map(|c| if is_dense(c) { 2 } else { 1 }).sum()
}

/// A language written without spaces between words.
pub fn spaceless(language: &str) -> bool {
    matches!(language, "zh" | "ja" | "th")
}

/// Marks that end a question: "?", as Chinese and Japanese write it, and
/// Arabic's; in Greek, ";".
pub fn asks(mark: char, language: &str) -> bool {
    matches!(mark, '?' | '？' | '؟') || language == "el" && matches!(mark, ';' | '\u{37E}')
}

/// Part of a word: a letter or digit, or a Devanagari mark. Unicode doesn't
/// count every vowel sign and the virama as letters, which would cut Hindi
/// words apart ("क्या" into "क" and "या"). The danda (।) ends a sentence.
pub fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || matches!(c as u32, 0x0900..=0x0963 | 0x0966..=0x097F)
}

/// Traditional characters that common answer and filler words use, read as
/// their simplified forms: whisper writes Chinese either way.
const TRADITIONAL: &[(char, char)] = &[
    ('沒', '没'), ('問', '问'), ('題', '题'), ('別', '别'), ('絕', '绝'), ('繼', '继'), ('續', '续'),
    ('確', '确'), ('許', '许'), ('當', '当'), ('執', '执'), ('麼', '么'), ('為', '为'), ('會', '会'),
    ('讓', '让'), ('嗎', '吗'), ('總', '总'), ('後', '后'), ('遠', '远'), ('從', '从'), ('現', '现'),
    ('開', '开'), ('關', '关'), ('係', '系'), ('錯', '错'), ('擔', '担'), ('裡', '里'), ('對', '对'),
    ('謝', '谢'), ('這', '这'), ('個', '个'), ('們', '们'), ('說', '说'), ('請', '请'), ('準', '准'),
    ('啟', '启'), ('動', '动'), ('來', '来'), ('時', '时'), ('樣', '样'),
    ('應', '应'), ('該', '该'), ('與', '与'), ('還', '还'), ('裏', '里'), ('邊', '边'), ('並', '并'),
];

/// `s` with the traditional characters in `TRADITIONAL` made simplified, and
/// Arabic without what's often left out, for comparing words. Not for text
/// that's passed on.
pub fn simplified(s: &str) -> String {
    s.chars().filter_map(plain_arabic).map(|c| TRADITIONAL.iter().find(|(t, _)| *t == c).map_or(c, |(_, simple)| *simple)).collect()
}

/// Arabic letters that are written with or without their hamza or dots, as
/// one; none for vowel marks and the line that only stretches a word.
pub fn plain_arabic(c: char) -> Option<char> {
    match c {
        'أ' | 'إ' | 'آ' | 'ٱ' => Some('ا'),
        'ة' => Some('ه'),
        'ى' => Some('ي'),
        '\u{064B}'..='\u{0652}' | '\u{0670}' | 'ـ' => None,
        c => Some(c),
    }
}

/// `s` in lower case, for comparing words. Turkish writes a capital "i" as
/// "İ", which on its own lowers to an "i" and a separate dot: "İptal" has to
/// match "iptal".
pub fn lower(s: &str) -> String {
    s.replace('İ', "i").to_lowercase()
}

/// `s` with a space either side of each Chinese character and hiragana, so
/// Chinese and Japanese split into words as spaced languages do. Other text
/// is unchanged.
pub fn spaced(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for c in s.chars() {
        if is_unspaced(c) {
            out.push(' ');
            out.push(c);
            out.push(' ');
        } else {
            out.push(c);
        }
    }
    out
}

/// Undo `spaced` for text passed on: no space between two Chinese or
/// Japanese characters, or before punctuation.
pub fn unspaced(s: &str) -> String {
    let cjk = |c: char| is_han(c) || is_kana(c) || matches!(c as u32, 0x3000..=0x303F | 0xFF00..=0xFFEF);
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    for (i, &c) in chars.iter().enumerate() {
        if c == ' ' {
            let before = out.chars().last();
            let after = chars[i + 1..].iter().find(|c| **c != ' ');
            if before.is_some_and(cjk) && after.is_some_and(|c| cjk(*c) || matches!(c, '?' | '!' | '.' | ',')) {
                continue;
            }
            if before == Some(' ') {
                continue;
            }
        }
        out.push(c);
    }
    out.trim().to_string()
}

pub fn english() -> &'static Language {
    &LANGUAGES[0]
}

pub fn find(code: &str) -> Option<&'static Language> {
    let code = code.trim();
    LANGUAGES.iter().find(|l| l.code.eq_ignore_ascii_case(code))
}

/// What `voice.language` comes to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Spoken {
    /// For whisper: a language code, or "auto".
    pub whisper: String,
    /// The table used for what's said and heard (English for a language
    /// that isn't in the list).
    pub code: &'static str,
}

impl Spoken {
    pub fn language(&self) -> &'static Language {
        find(self.code).unwrap_or_else(english)
    }

    /// What the agent is told about the user's language: nothing for
    /// English; for "auto" or a language that isn't listed, to answer in
    /// whatever the user speaks.
    pub fn instruction(&self) -> Option<String> {
        if self.whisper != self.code {
            return Some("Reply in the language the user speaks to you in.".into());
        }
        self.language().instruction()
    }
}

/// `voice.language`: empty follows the desktop's locale; a code from the
/// list uses that; anything else ("th", "auto") goes to whisper as it is,
/// with English for the rest.
pub fn resolve(setting: &str) -> Spoken {
    resolve_with(setting, &locale())
}

fn resolve_with(setting: &str, locale: &str) -> Spoken {
    let setting = setting.trim();
    if setting.is_empty() {
        let lang = find(&locale_language(locale)).unwrap_or_else(english);
        return Spoken { whisper: lang.code.into(), code: lang.code };
    }
    let setting = setting.to_lowercase();
    match find(&setting) {
        Some(lang) => Spoken { whisper: lang.code.into(), code: lang.code },
        // Norwegian, listed until 0.38: whisper has only "no" for Bokmål.
        None if setting == "nb" => Spoken { whisper: "no".into(), code: "en" },
        None => Spoken { whisper: setting, code: "en" },
    }
}

/// The desktop's language: LC_ALL, else LC_MESSAGES, else LANG, else (macOS
/// and Windows set none of them for an app) what the system says.
pub fn locale() -> String {
    ["LC_ALL", "LC_MESSAGES", "LANG"]
        .iter()
        .filter_map(|k| std::env::var(k).ok())
        .find(|v| !v.trim().is_empty())
        .unwrap_or_else(|| crate::system::language().to_string())
}

/// "de_DE.UTF-8@euro" -> "de", and "zh-Hant-TW" (as macOS and Windows have it)
/// -> "zh". "C" and "POSIX" are no language.
fn locale_language(locale: &str) -> String {
    let base = locale.split(['.', '@']).next().unwrap_or("").trim();
    if matches!(base, "C" | "POSIX") { String::new() } else { base.split(['_', '-']).next().unwrap_or("").to_lowercase() }
}

pub static LANGUAGES: [Language; 32] = [
    Language {
        code: "en",
        name: "English",
        native: "English",
        answers: AnswerWords {
            always: &["don't ask again", "don't ask me again", "every time", "from now on", "always"],
            deny: &["no", "n", "nope", "nah", "not", "don't", "do not", "deny", "denied", "stop", "cancel", "never", "negative"],
            hedges: &[
                "not sure", "unsure", "maybe", "perhaps", "i think", "i guess", "dunno", "don't know", "idk", "hmm", "hm",
                "possibly", "probably", "depends", "wait", "hold on",
            ],
            question_starts: &[
                "what", "what's", "why", "how", "who", "where", "when", "which", "is", "isn't", "are", "can", "could",
                "would", "should", "does", "will", "shall",
            ],
            consent: &[
                "yes", "y", "yeah", "yea", "yep", "yup", "yah", "ya", "sure", "ok", "okay", "k", "allow", "allowed", "fine",
                "alright", "absolutely", "course", "proceed", "affirmative", "approve", "approved", "go", "ahead",
                "certainly", "definitely", "please", "granted", "permission",
            ],
            filler: &[
                "and", "then", "just", "it", "that", "that's", "this", "is", "you", "can", "may", "for", "of", "all", "right",
                "do", "oh", "um", "uh", "er", "well", "thanks", "thank", "once", "time", "now", "good", "great", "sounds",
                "totally", "i", "i'm", "a", "the", "one", "have",
            ],
            agree: &["no problem", "no worries", "why not"],
        },
        wake_fillers: &[
            "hey", "hay", "hi", "hello", "hiya", "oi", "yo", "ok", "okay", "oh", "um", "umm", "uh", "uhh", "er", "erm", "ah",
            "eh", "hm", "hmm", "mm", "so", "right", "alright", "well", "now", "there", "please",
        ],
        phrases: Phrases {
            questions: [
                "May I run a command?",
                "May I edit a file?",
                "May I write a file?",
                "May I delete a file?",
                "May I move a file?",
                "May I read a file?",
                "May I search the web?",
                "May I open a web page?",
                "May I search your files?",
                "May I think it through?",
                "May I use {}?",
            ],
            yes_no: "Yes or no?",
            use_a_tool: "May I use a tool?",
            sorry: "Sorry.",
            checking: "Let me check.",
            sample: "Hello. This is how I sound.",
            code_on_screen: "The code is on screen.",
            command_on_screen: "the command on screen",
        },
    },
    Language {
        code: "de",
        name: "German",
        native: "Deutsch",
        answers: AnswerWords {
            always: &[
                "nicht mehr fragen", "nicht wieder fragen", "frag nicht mehr", "frag nicht wieder", "frag mich nicht mehr",
                "ab jetzt", "von jetzt an", "jedes mal", "immer",
            ],
            deny: &["nein", "nee", "ne", "nö", "nicht", "kein", "keine", "nie", "niemals", "stopp", "abbrechen", "ablehnen", "verweigern", "verboten"],
            hedges: &[
                "weiß nicht", "weiss nicht", "keine ahnung", "vielleicht", "eventuell", "unsicher", "nicht sicher",
                "ich glaube", "glaube ich", "mal sehen", "moment", "warte", "augenblick", "kommt darauf an", "hmm",
            ],
            question_starts: &[
                "was", "warum", "wieso", "weshalb", "wie", "wer", "wo", "wann", "welche", "welcher", "welches", "ist",
                "sind", "kannst", "könntest", "würdest", "sollte", "wird", "hast",
            ],
            consent: &[
                "ja", "jo", "jawohl", "jep", "klar", "sicher", "gut", "einverstanden", "erlaubt", "erlauben", "genehmigt",
                "gerne", "gern", "natürlich", "selbstverständlich", "mach", "los", "ordnung", "passt", "absolut", "freilich",
                "logo", "weiter", "okay", "ok",
            ],
            filler: &[
                "und", "dann", "einfach", "nur", "es", "das", "dies", "du", "ich", "mal", "danke", "schön", "sehr", "bitte",
                "ruhig", "doch", "also", "äh", "ähm", "na", "diesmal", "jetzt", "in", "die", "der", "den", "ein", "eine",
                "einmal", "darfst", "machen", "ist",
            ],
            agree: &["kein problem", "keine sorge", "kein ding", "warum nicht", "nichts dagegen"],
        },
        wake_fillers: &["hey", "hallo", "he", "ok", "okay", "also", "äh", "ähm", "öhm", "hm", "na", "so", "ja", "gut", "bitte"],
        phrases: Phrases {
            questions: [
                "Darf ich einen Befehl ausführen?",
                "Darf ich eine Datei ändern?",
                "Darf ich eine Datei schreiben?",
                "Darf ich eine Datei löschen?",
                "Darf ich eine Datei verschieben?",
                "Darf ich eine Datei lesen?",
                "Darf ich im Internet suchen?",
                "Darf ich eine Webseite öffnen?",
                "Darf ich deine Dateien durchsuchen?",
                "Darf ich darüber nachdenken?",
                "Darf ich {} benutzen?",
            ],
            yes_no: "Ja oder nein?",
            use_a_tool: "Darf ich ein Werkzeug benutzen?",
            sorry: "Entschuldigung.",
            checking: "Ich schaue mal nach.",
            sample: "Hallo. So klinge ich.",
            code_on_screen: "Der Code steht auf dem Bildschirm.",
            command_on_screen: "(siehe Bildschirm)",
        },
    },
    Language {
        code: "fr",
        name: "French",
        native: "Français",
        answers: AnswerWords {
            always: &[
                "ne demande plus", "ne me demande plus", "ne redemande pas", "à chaque fois", "chaque fois", "désormais",
                "dorénavant", "à partir de maintenant", "toujours",
            ],
            deny: &["non", "nan", "pas", "ne", "jamais", "arrête", "arrêter", "stop", "annule", "annuler", "refuse", "refusé", "interdit"],
            hedges: &[
                "je sais pas", "je ne sais pas", "sais pas", "peut être", "pas sûr", "pas sûre", "je pense", "je crois",
                "attends", "attendez", "on verra", "ça dépend", "bof", "hmm",
            ],
            question_starts: &[
                "quoi", "que", "qu'est", "pourquoi", "comment", "qui", "où", "quand", "quel", "quelle", "quels", "quelles",
                "est", "pourrais", "pourrait", "devrais",
            ],
            consent: &[
                "oui", "ouais", "ouaip", "d'accord", "daccord", "accord", "ok", "okay", "oké", "bien", "sûr", "certainement",
                "absolument", "vas", "allez", "autorisé", "autorise", "permis", "volontiers", "parfait", "entendu", "carrément",
                "évidemment",
            ],
            filler: &[
                "et", "alors", "juste", "le", "la", "les", "ça", "ca", "cela", "c'est", "tu", "je", "peux", "merci", "bon",
                "euh", "ben", "bah", "oh", "ah", "y", "cette", "fois", "maintenant", "un", "une", "très", "fais", "faire",
                "l'", "s'il", "te", "plaît", "vous", "plait",
            ],
            agree: &["pas de problème", "pas de souci", "pas de soucis", "pourquoi pas", "sans problème", "aucun problème"],
        },
        wake_fillers: &["hé", "hey", "salut", "bonjour", "ok", "okay", "euh", "ben", "bon", "alors", "oh", "ah", "dis", "allô", "eh"],
        phrases: Phrases {
            questions: [
                "Puis-je exécuter une commande ?",
                "Puis-je modifier un fichier ?",
                "Puis-je écrire un fichier ?",
                "Puis-je supprimer un fichier ?",
                "Puis-je déplacer un fichier ?",
                "Puis-je lire un fichier ?",
                "Puis-je chercher sur le web ?",
                "Puis-je ouvrir une page web ?",
                "Puis-je chercher dans tes fichiers ?",
                "Puis-je y réfléchir ?",
                "Puis-je utiliser {} ?",
            ],
            yes_no: "Oui ou non ?",
            use_a_tool: "Puis-je utiliser un outil ?",
            sorry: "Pardon.",
            checking: "Je vérifie.",
            sample: "Bonjour. Voici ma voix.",
            code_on_screen: "Le code est à l'écran.",
            command_on_screen: "(voir l'écran)",
        },
    },
    Language {
        code: "es",
        name: "Spanish",
        native: "Español",
        answers: AnswerWords {
            always: &[
                "no preguntes más", "no me preguntes más", "no vuelvas a preguntar", "cada vez", "de ahora en adelante",
                "a partir de ahora", "siempre",
            ],
            deny: &["no", "nunca", "jamás", "detente", "alto", "basta", "cancela", "cancelar", "deniega", "rechaza", "ni"],
            hedges: &[
                "no sé", "no se", "quizás", "quizá", "tal vez", "a lo mejor", "no estoy seguro", "no estoy segura", "creo",
                "supongo", "espera", "un momento", "depende", "mmm", "hmm",
            ],
            question_starts: &["qué", "cómo", "quién", "dónde", "cuándo", "cuál", "puedes", "podrías", "deberías"],
            consent: &[
                "sí", "si", "vale", "claro", "ok", "okay", "dale", "adelante", "venga", "bueno", "bien", "perfecto", "correcto",
                "seguro", "luego", "autorizo", "autorizado", "permitido", "permito", "hazlo", "procede", "órale", "sale",
                "exacto", "afirmativo", "genial", "acuerdo",
            ],
            filler: &[
                "y", "entonces", "solo", "sólo", "lo", "la", "el", "eso", "esto", "es", "por", "favor", "gracias", "muchas",
                "pues", "eh", "este", "esta", "vez", "ahora", "una", "un", "todo", "muy", "de", "desde", "ya", "va",
            ],
            agree: &["no hay problema", "sin problema", "no pasa nada", "por qué no", "cómo no", "no te preocupes"],
        },
        wake_fillers: &["oye", "hola", "ey", "eh", "ok", "vale", "bueno", "este", "pues", "mira", "em", "ehm"],
        phrases: Phrases {
            questions: [
                "¿Puedo ejecutar un comando?",
                "¿Puedo modificar un archivo?",
                "¿Puedo escribir un archivo?",
                "¿Puedo borrar un archivo?",
                "¿Puedo mover un archivo?",
                "¿Puedo leer un archivo?",
                "¿Puedo buscar en internet?",
                "¿Puedo abrir una página web?",
                "¿Puedo buscar en tus archivos?",
                "¿Puedo pensarlo?",
                "¿Puedo usar {}?",
            ],
            yes_no: "¿Sí o no?",
            use_a_tool: "¿Puedo usar una herramienta?",
            sorry: "Perdón.",
            checking: "Déjame mirar.",
            sample: "Hola. Así suena mi voz.",
            code_on_screen: "El código está en la pantalla.",
            command_on_screen: "(ver la pantalla)",
        },
    },
    Language {
        code: "it",
        name: "Italian",
        native: "Italiano",
        answers: AnswerWords {
            always: &[
                "non chiedere più", "non chiedermelo più", "non chiedermi più", "ogni volta", "d'ora in poi", "da ora in poi",
                "sempre",
            ],
            deny: &["no", "non", "mai", "ferma", "fermati", "stop", "basta", "annulla", "nega", "rifiuta", "negato"],
            hedges: &[
                "non so", "boh", "forse", "magari", "non sono sicuro", "non sono sicura", "penso", "credo", "aspetta",
                "un attimo", "un momento", "dipende", "mah", "hmm",
            ],
            question_starts: &["cosa", "che", "perché", "come", "chi", "dove", "quando", "quale", "quali", "potresti", "dovresti"],
            consent: &[
                "sì", "si", "certo", "ok", "okay", "bene", "d'accordo", "daccordo", "accordo", "vai", "procedi", "fallo",
                "sicuro", "sicuramente", "assolutamente", "perfetto", "autorizzato", "permesso", "consentito", "ovvio",
                "ovviamente", "prego", "volentieri", "esatto", "giusto",
            ],
            filler: &[
                "e", "allora", "poi", "solo", "lo", "la", "il", "questo", "questa", "quello", "per", "favore", "grazie",
                "mille", "beh", "eh", "ehm", "ah", "oh", "pure", "anche", "volta", "adesso", "ora", "una", "un", "tutto",
                "molto", "fai", "puoi", "va",
            ],
            agree: &["nessun problema", "non c'è problema", "perché no", "figurati", "non preoccuparti"],
        },
        wake_fillers: &["ehi", "ciao", "ok", "okay", "allora", "ehm", "eh", "beh", "senti", "dai", "oh", "ah"],
        phrases: Phrases {
            questions: [
                "Posso eseguire un comando?",
                "Posso modificare un file?",
                "Posso scrivere un file?",
                "Posso eliminare un file?",
                "Posso spostare un file?",
                "Posso leggere un file?",
                "Posso cercare sul web?",
                "Posso aprire una pagina web?",
                "Posso cercare nei tuoi file?",
                "Posso pensarci?",
                "Posso usare {}?",
            ],
            yes_no: "Sì o no?",
            use_a_tool: "Posso usare uno strumento?",
            sorry: "Scusa.",
            checking: "Fammi controllare.",
            sample: "Ciao. Ecco come suono.",
            code_on_screen: "Il codice è sullo schermo.",
            command_on_screen: "(vedi lo schermo)",
        },
    },
    Language {
        code: "pt",
        name: "Portuguese",
        native: "Português",
        answers: AnswerWords {
            always: &[
                "não pergunte mais", "não me pergunte mais", "não precisa perguntar", "não perguntes mais", "toda vez",
                "todas as vezes", "de agora em diante", "a partir de agora", "sempre",
            ],
            deny: &["não", "nao", "nunca", "jamais", "pare", "cancela", "cancelar", "nega", "negado", "recusa", "nem"],
            hedges: &[
                "não sei", "nao sei", "talvez", "pode ser", "não tenho certeza", "acho", "espera", "espere", "um momento",
                "depende", "hmm",
            ],
            question_starts: &["que", "quê", "porque", "como", "quem", "onde", "quando", "qual", "quais"],
            consent: &[
                "sim", "claro", "ok", "okay", "pode", "podes", "beleza", "certo", "tá", "ta", "bem", "bom", "combinado",
                "vai", "manda", "autorizo", "autorizado", "permitido", "certeza", "perfeito", "isso", "exato", "fechou",
            ],
            filler: &[
                "e", "então", "entao", "só", "o", "a", "isto", "por", "favor", "obrigado", "obrigada", "eh", "ah", "oh",
                "né", "essa", "esta", "vez", "agora", "um", "uma", "tudo", "muito", "faz", "fazer", "com", "pois",
            ],
            agree: &["sem problema", "sem problemas", "não tem problema", "não há problema", "por que não", "não se preocupe"],
        },
        wake_fillers: &["ei", "oi", "olá", "ok", "okay", "então", "é", "bem", "olha", "ah", "eh", "hum"],
        phrases: Phrases {
            questions: [
                "Posso executar um comando?",
                "Posso alterar um arquivo?",
                "Posso escrever um arquivo?",
                "Posso apagar um arquivo?",
                "Posso mover um arquivo?",
                "Posso ler um arquivo?",
                "Posso pesquisar na internet?",
                "Posso abrir uma página da web?",
                "Posso procurar nos seus arquivos?",
                "Posso pensar sobre isso?",
                "Posso usar {}?",
            ],
            yes_no: "Sim ou não?",
            use_a_tool: "Posso usar uma ferramenta?",
            sorry: "Desculpe.",
            checking: "Deixe-me ver.",
            sample: "Olá. Esta é a minha voz.",
            code_on_screen: "O código está na tela.",
            command_on_screen: "(veja a tela)",
        },
    },
    Language {
        code: "nl",
        name: "Dutch",
        native: "Nederlands",
        answers: AnswerWords {
            always: &[
                "niet meer vragen", "vraag niet meer", "vraag het niet meer", "niet opnieuw vragen", "elke keer", "voortaan",
                "vanaf nu", "altijd",
            ],
            deny: &["nee", "neen", "niet", "nooit", "stop", "stoppen", "annuleer", "annuleren", "weiger", "geen"],
            hedges: &[
                "weet niet", "weet het niet", "geen idee", "misschien", "wellicht", "niet zeker", "ik denk", "denk ik",
                "wacht", "momentje", "hangt ervan af", "hmm",
            ],
            question_starts: &["wat", "waarom", "hoe", "wie", "waar", "wanneer", "welke", "welk", "kun", "zou", "moet"],
            consent: &[
                "ja", "jawel", "jep", "oké", "ok", "okay", "prima", "goed", "akkoord", "zeker", "natuurlijk", "tuurlijk",
                "graag", "ga", "gang", "doe", "doen", "toegestaan", "best", "absoluut", "uiteraard", "top", "klopt",
            ],
            filler: &[
                "en", "dan", "gewoon", "maar", "het", "dat", "dit", "je", "jij", "ik", "u", "dank", "bedankt", "wel", "hoor",
                "hè", "eh", "uh", "nou", "oh", "deze", "keer", "nu", "een", "de", "even", "alsjeblieft", "alstublieft", "mag",
                "is",
            ],
            agree: &["geen probleem", "geen zorgen", "waarom niet", "geen bezwaar"],
        },
        wake_fillers: &["hé", "hey", "hoi", "hallo", "oké", "ok", "nou", "eh", "uh", "zeg", "oh", "ja"],
        phrases: Phrases {
            questions: [
                "Mag ik een opdracht uitvoeren?",
                "Mag ik een bestand wijzigen?",
                "Mag ik een bestand schrijven?",
                "Mag ik een bestand verwijderen?",
                "Mag ik een bestand verplaatsen?",
                "Mag ik een bestand lezen?",
                "Mag ik op internet zoeken?",
                "Mag ik een webpagina openen?",
                "Mag ik in je bestanden zoeken?",
                "Mag ik erover nadenken?",
                "Mag ik {} gebruiken?",
            ],
            yes_no: "Ja of nee?",
            use_a_tool: "Mag ik een hulpmiddel gebruiken?",
            sorry: "Sorry.",
            checking: "Even kijken.",
            sample: "Hallo. Zo klink ik.",
            code_on_screen: "De code staat op het scherm.",
            command_on_screen: "(zie het scherm)",
        },
    },
    Language {
        code: "pl",
        name: "Polish",
        native: "Polski",
        answers: AnswerWords {
            always: &[
                "nie pytaj więcej", "nie pytaj mnie więcej", "nie pytaj ponownie", "nie pytaj już", "za każdym razem",
                "od teraz", "zawsze",
            ],
            deny: &["nie", "nigdy", "stop", "przestań", "anuluj", "odmawiam", "zabraniam"],
            hedges: &[
                "nie wiem", "może", "chyba", "nie jestem pewien", "nie jestem pewna", "myślę", "zaraz", "czekaj", "poczekaj",
                "moment", "zależy", "hmm",
            ],
            question_starts: &["co", "dlaczego", "czemu", "jak", "kto", "gdzie", "kiedy", "który", "która", "które", "czy"],
            consent: &[
                "tak", "jasne", "okej", "ok", "okay", "dobrze", "dobra", "zgoda", "pewnie", "oczywiście", "możesz", "śmiało",
                "dawaj", "działaj", "zezwalam", "zgadzam", "pozwalam", "zatwierdzam",
            ],
            filler: &[
                "no",
                "i", "to", "tylko", "po", "prostu", "ten", "ta", "tym", "razem", "teraz", "się", "dzięki", "dziękuję", "a",
                "eee", "yyy", "mi", "mnie", "sobie", "raz", "proszę",
            ],
            agree: &["nie ma problemu", "bez problemu", "czemu nie", "nie ma sprawy", "nie szkodzi"],
        },
        wake_fillers: &["hej", "cześć", "halo", "ok", "okej", "no", "eee", "yyy", "słuchaj", "dobra", "to"],
        phrases: Phrases {
            questions: [
                "Czy mogę uruchomić polecenie?",
                "Czy mogę zmienić plik?",
                "Czy mogę zapisać plik?",
                "Czy mogę usunąć plik?",
                "Czy mogę przenieść plik?",
                "Czy mogę przeczytać plik?",
                "Czy mogę poszukać w internecie?",
                "Czy mogę otworzyć stronę internetową?",
                "Czy mogę przeszukać twoje pliki?",
                "Czy mogę to przemyśleć?",
                "Czy mogę użyć {}?",
            ],
            yes_no: "Tak czy nie?",
            use_a_tool: "Czy mogę użyć narzędzia?",
            sorry: "Przepraszam.",
            checking: "Już sprawdzam.",
            sample: "Cześć. Tak brzmi mój głos.",
            code_on_screen: "Kod jest na ekranie.",
            command_on_screen: "(zobacz ekran)",
        },
    },
    Language {
        code: "sv",
        name: "Swedish",
        native: "Svenska",
        answers: AnswerWords {
            always: &["fråga inte igen", "fråga inte mer", "varje gång", "från och med nu", "hädanefter", "alltid"],
            deny: &["nej", "nä", "inte", "aldrig", "stopp", "sluta", "avbryt", "neka"],
            hedges: &[
                "vet inte", "kanske", "inte säker", "jag tror", "tror jag", "vänta", "ett ögonblick", "beror på", "hmm",
            ],
            question_starts: &["vad", "varför", "hur", "vem", "var", "när", "vilken", "vilket", "vilka", "skulle", "borde"],
            consent: &[
                "ja", "japp", "jo", "okej", "ok", "okay", "visst", "absolut", "självklart", "gärna", "kör", "varsågod", "bra",
                "fint", "godkänt", "tillåt", "tillåtet", "säkert", "javisst", "perfekt",
            ],
            filler: &[
                "och", "sen", "bara", "det", "den", "detta", "du", "jag", "tack", "så", "mycket", "eh", "öh", "åh", "oh",
                "nu", "en", "ett", "gång", "gör", "får",
            ],
            agree: &["inga problem", "inget problem", "varför inte", "ingen fara"],
        },
        wake_fillers: &["hej", "hallå", "okej", "ok", "eh", "öh", "så", "du", "ja"],
        phrases: Phrases {
            questions: [
                "Får jag köra ett kommando?",
                "Får jag ändra en fil?",
                "Får jag skriva en fil?",
                "Får jag ta bort en fil?",
                "Får jag flytta en fil?",
                "Får jag läsa en fil?",
                "Får jag söka på webben?",
                "Får jag öppna en webbsida?",
                "Får jag söka i dina filer?",
                "Får jag tänka på det?",
                "Får jag använda {}?",
            ],
            yes_no: "Ja eller nej?",
            use_a_tool: "Får jag använda ett verktyg?",
            sorry: "Förlåt.",
            checking: "Jag kollar.",
            sample: "Hej. Så här låter jag.",
            code_on_screen: "Koden visas på skärmen.",
            command_on_screen: "(se skärmen)",
        },
    },
    Language {
        code: "da",
        name: "Danish",
        native: "Dansk",
        answers: AnswerWords {
            always: &["spørg ikke igen", "spørg ikke mere", "hver gang", "fra nu af", "fremover", "altid"],
            deny: &["nej", "ikke", "aldrig", "stop", "stands", "annuller", "afvis"],
            hedges: &["ved ikke", "måske", "ikke sikker", "jeg tror", "tror jeg", "vent", "øjeblik", "kommer an på", "hmm"],
            question_starts: &["hvad", "hvorfor", "hvordan", "hvem", "hvor", "hvornår", "hvilken", "hvilket", "hvilke", "kunne", "burde"],
            consent: &[
                "ja", "jo", "jep", "okay", "ok", "fint", "godt", "selvfølgelig", "sikkert", "klart", "gerne", "kør", "værsgo",
                "tilladt", "tillad", "absolut", "perfekt", "javel",
            ],
            filler: &[
                "og", "så", "bare", "det", "den", "dette", "du", "jeg", "tak", "mange", "øh", "øhm", "åh", "oh", "nu", "en",
                "et", "gang", "gør", "må",
            ],
            agree: &["intet problem", "ingen problemer", "hvorfor ikke", "ingen fare"],
        },
        wake_fillers: &["hej", "hallo", "okay", "ok", "øh", "øhm", "så", "du", "ja"],
        phrases: Phrases {
            questions: [
                "Må jeg køre en kommando?",
                "Må jeg ændre en fil?",
                "Må jeg skrive en fil?",
                "Må jeg slette en fil?",
                "Må jeg flytte en fil?",
                "Må jeg læse en fil?",
                "Må jeg søge på nettet?",
                "Må jeg åbne en webside?",
                "Må jeg søge i dine filer?",
                "Må jeg tænke over det?",
                "Må jeg bruge {}?",
            ],
            yes_no: "Ja eller nej?",
            use_a_tool: "Må jeg bruge et værktøj?",
            sorry: "Undskyld.",
            checking: "Lad mig se efter.",
            sample: "Hej. Sådan lyder jeg.",
            code_on_screen: "Koden står på skærmen.",
            command_on_screen: "(se skærmen)",
        },
    },
    Language {
        code: "fi",
        name: "Finnish",
        native: "Suomi",
        answers: AnswerWords {
            always: &["älä kysy enää", "älä kysy uudestaan", "joka kerta", "tästä lähtien", "jatkossa", "aina"],
            deny: &["ei", "älä", "en", "koskaan", "stop", "seis", "lopeta", "peruuta", "kiellä"],
            hedges: &[
                "en tiedä", "ehkä", "kenties", "en ole varma", "luulen", "luulisin", "odota", "hetki", "riippuu", "hmm",
            ],
            question_starts: &["mitä", "mikä", "miksi", "miten", "kuka", "missä", "milloin", "kumpi", "voitko", "voisitko", "onko"],
            consent: &[
                "kyllä", "joo", "juu", "jep", "okei", "ok", "okay", "selvä", "hyvä", "toki", "tietysti", "saa", "saat", "anna",
                "mene", "mennään", "sopii", "sallittu", "salli", "ehdottomasti", "varmasti", "käy",
            ],
            filler: &[
                "no",
                "ja", "sitten", "vain", "vaan", "se", "sen", "tämä", "sinä", "minä", "kiitos", "öö", "äh", "oh", "nyt",
                "kerran", "tee", "tehdä", "vaan",
            ],
            agree: &["ei hätää", "ei ongelmaa", "ei se mitään", "mikä ettei", "miksi ei"],
        },
        wake_fillers: &["hei", "moi", "terve", "okei", "ok", "öö", "no", "kuule"],
        phrases: Phrases {
            questions: [
                "Saanko suorittaa komennon?",
                "Saanko muokata tiedostoa?",
                "Saanko kirjoittaa tiedoston?",
                "Saanko poistaa tiedoston?",
                "Saanko siirtää tiedoston?",
                "Saanko lukea tiedoston?",
                "Saanko hakea verkosta?",
                "Saanko avata verkkosivun?",
                "Saanko hakea tiedostoistasi?",
                "Saanko miettiä sitä?",
                "Saanko käyttää työkalua {}?",
            ],
            yes_no: "Kyllä vai ei?",
            use_a_tool: "Saanko käyttää työkalua?",
            sorry: "Anteeksi.",
            checking: "Katsotaanpa.",
            sample: "Hei. Tältä minä kuulostan.",
            code_on_screen: "Koodi näkyy näytöllä.",
            command_on_screen: "(katso näyttöä)",
        },
    },
    Language {
        code: "cs",
        name: "Czech",
        native: "Čeština",
        answers: AnswerWords {
            always: &["už se neptej", "neptej se znovu", "neptej se už", "pokaždé", "od teď", "odteď", "vždy", "vždycky"],
            deny: &["ne", "nikdy", "nedělej", "stop", "zastav", "zruš", "zrušit", "odmítám", "zakazuji", "nesmíš"],
            hedges: &[
                "nevím", "možná", "asi", "nejsem si jistý", "nejsem si jistá", "myslím", "počkej", "moment", "záleží", "hmm",
            ],
            question_starts: &["co", "proč", "jak", "kdo", "kde", "kdy", "který", "která", "které", "mohl", "mohla"],
            consent: &[
                "ano", "jo", "jasně", "jasne", "ok", "okej", "okay", "dobře", "dobre", "souhlas", "souhlasím", "klidně",
                "můžeš", "určitě", "samozřejmě", "povoluji", "povoleno", "pokračuj", "pořádku",
            ],
            filler: &[
                "no",
                "a", "tak", "jen", "jenom", "to", "tohle", "ten", "ty", "já", "díky", "děkuju", "děkuji", "ehm", "eh", "teď",
                "jednou", "si", "mi", "toho", "do", "v", "prosím",
            ],
            agree: &["žádný problém", "bez problému", "proč ne", "nevadí", "v pohodě"],
        },
        wake_fillers: &["hej", "ahoj", "ok", "okej", "no", "ehm", "tak", "hele", "poslyš"],
        phrases: Phrases {
            questions: [
                "Můžu spustit příkaz?",
                "Můžu upravit soubor?",
                "Můžu zapsat soubor?",
                "Můžu smazat soubor?",
                "Můžu přesunout soubor?",
                "Můžu přečíst soubor?",
                "Můžu hledat na internetu?",
                "Můžu otevřít webovou stránku?",
                "Můžu prohledat tvoje soubory?",
                "Můžu si to promyslet?",
                "Můžu použít {}?",
            ],
            yes_no: "Ano, nebo ne?",
            use_a_tool: "Můžu použít nástroj?",
            sorry: "Promiň.",
            checking: "Podívám se.",
            sample: "Ahoj. Takhle zním.",
            code_on_screen: "Kód je na obrazovce.",
            command_on_screen: "(viz obrazovka)",
        },
    },
    Language {
        code: "ru",
        name: "Russian",
        native: "Русский",
        answers: AnswerWords {
            always: &[
                "больше не спрашивай", "не спрашивай больше", "не спрашивай снова", "каждый раз", "с этого момента",
                "отныне", "впредь", "всегда",
            ],
            deny: &["нет", "не", "никогда", "стоп", "хватит", "отмена", "отмени", "запрещаю", "нельзя", "отказ"],
            hedges: &[
                "не знаю", "может быть", "возможно", "наверное", "не уверен", "не уверена", "думаю", "кажется", "подожди",
                "секунду", "минутку", "зависит", "хм",
            ],
            question_starts: &["что", "почему", "зачем", "как", "кто", "где", "когда", "какой", "какая", "какое", "какие", "можешь"],
            consent: &[
                "да", "ага", "угу", "конечно", "ладно", "хорошо", "окей", "ок", "ok", "давай", "давайте", "можно", "разрешаю",
                "разрешено", "валяй", "согласен", "согласна", "верно", "точно", "естественно", "безусловно", "вперёд",
                "вперед", "норм",
            ],
            filler: &[
                "и", "тогда", "просто", "только", "это", "этот", "эту", "ты", "я", "спасибо", "ну", "э", "эм", "ой", "ах",
                "сейчас", "теперь", "раз", "один", "делай", "сделай", "вот", "пожалуйста",
            ],
            agree: &["без проблем", "не проблема", "почему бы и нет", "почему нет", "не вопрос"],
        },
        wake_fillers: &["эй", "привет", "слушай", "ну", "ок", "окей", "э", "эм", "так", "алло"],
        phrases: Phrases {
            questions: [
                "Можно выполнить команду?",
                "Можно изменить файл?",
                "Можно записать файл?",
                "Можно удалить файл?",
                "Можно переместить файл?",
                "Можно прочитать файл?",
                "Можно поискать в интернете?",
                "Можно открыть веб-страницу?",
                "Можно поискать в твоих файлах?",
                "Можно подумать над этим?",
                "Можно использовать {}?",
            ],
            yes_no: "Да или нет?",
            use_a_tool: "Можно использовать инструмент?",
            sorry: "Извини.",
            checking: "Сейчас посмотрю.",
            sample: "Привет. Вот так звучит мой голос.",
            code_on_screen: "Код на экране.",
            command_on_screen: "(смотри экран)",
        },
    },
    Language {
        code: "uk",
        name: "Ukrainian",
        native: "Українська",
        answers: AnswerWords {
            always: &[
                "більше не питай", "не питай більше", "не питай знову", "кожного разу", "щоразу", "відтепер", "надалі",
                "завжди",
            ],
            deny: &["ні", "не", "ніколи", "стоп", "досить", "скасуй", "скасувати", "забороняю", "відмова"],
            hedges: &[
                "не знаю", "може", "можливо", "мабуть", "напевно", "не впевнений", "не впевнена", "думаю", "здається",
                "зачекай", "секунду", "хвилинку", "залежить", "хм",
            ],
            question_starts: &["що", "чому", "навіщо", "як", "хто", "де", "коли", "який", "яка", "яке", "які", "можеш", "чи"],
            consent: &[
                "так", "ага", "угу", "звісно", "звичайно", "гаразд", "добре", "окей", "ок", "давай", "можна", "дозволяю",
                "дозволено", "згоден", "згодна", "правильно", "точно", "вперед", "авжеж",
            ],
            filler: &[
                "і", "й", "тоді", "просто", "тільки", "це", "цей", "цю", "ти", "я", "дякую", "ну", "е", "ем", "ой", "ах",
                "зараз", "тепер", "раз", "один", "роби", "зроби", "от", "ось", "будь", "ласка",
            ],
            agree: &["без проблем", "не проблема", "чому б ні", "чому ні", "не питання"],
        },
        wake_fillers: &["гей", "привіт", "слухай", "ну", "ок", "окей", "е", "ем", "так", "алло"],
        phrases: Phrases {
            questions: [
                "Можна виконати команду?",
                "Можна змінити файл?",
                "Можна записати файл?",
                "Можна видалити файл?",
                "Можна перемістити файл?",
                "Можна прочитати файл?",
                "Можна пошукати в інтернеті?",
                "Можна відкрити вебсторінку?",
                "Можна пошукати у твоїх файлах?",
                "Можна подумати над цим?",
                "Можна використати {}?",
            ],
            yes_no: "Так чи ні?",
            use_a_tool: "Можна використати інструмент?",
            sorry: "Вибач.",
            checking: "Зараз подивлюся.",
            sample: "Привіт. Ось так звучить мій голос.",
            code_on_screen: "Код на екрані.",
            command_on_screen: "(дивись екран)",
        },
    },
    Language {
        code: "tr",
        name: "Turkish",
        native: "Türkçe",
        answers: AnswerWords {
            always: &["bir daha sorma", "artık sorma", "tekrar sorma", "her seferinde", "bundan sonra", "her zaman", "hep"],
            deny: &["hayır", "yok", "olmaz", "asla", "dur", "durdur", "iptal", "istemiyorum", "yapma", "reddet"],
            hedges: &[
                "bilmiyorum", "belki", "emin değilim", "sanırım", "galiba", "bekle", "bir saniye", "bir dakika",
                "duruma bağlı", "hmm",
            ],
            question_starts: &["ne", "neden", "niye", "nasıl", "kim", "nerede", "hangi"],
            consent: &[
                "evet", "tamam", "olur", "tabii", "tabi", "elbette", "peki", "ok", "okey", "okay", "kesinlikle", "yap", "devam",
                "izin", "veriyorum", "onaylıyorum", "onay", "aynen", "oldu",
            ],
            filler: &[
                "ve", "sonra", "sadece", "bu", "şu", "o", "sen", "ben", "teşekkürler", "teşekkür", "ederim", "sağ", "ol",
                "eee", "ıı", "şey", "hı", "şimdi", "bir", "kere", "kez", "lütfen", "bunu",
            ],
            agree: &["sorun değil", "sorun yok", "problem yok", "neden olmasın", "dert değil"],
        },
        wake_fillers: &["hey", "merhaba", "selam", "tamam", "eee", "ıı", "şey", "bak", "baksana", "hı"],
        phrases: Phrases {
            questions: [
                "Bir komut çalıştırabilir miyim?",
                "Bir dosyayı değiştirebilir miyim?",
                "Bir dosya yazabilir miyim?",
                "Bir dosyayı silebilir miyim?",
                "Bir dosyayı taşıyabilir miyim?",
                "Bir dosyayı okuyabilir miyim?",
                "İnternette arama yapabilir miyim?",
                "Bir web sayfası açabilir miyim?",
                "Dosyalarında arama yapabilir miyim?",
                "Bunu düşünebilir miyim?",
                "{} kullanabilir miyim?",
            ],
            yes_no: "Evet mi, hayır mı?",
            use_a_tool: "Bir araç kullanabilir miyim?",
            sorry: "Özür dilerim.",
            checking: "Bir bakayım.",
            sample: "Merhaba. Sesim böyle.",
            code_on_screen: "Kod ekranda.",
            command_on_screen: "(ekrana bak)",
        },
    },
    Language {
        code: "hu",
        name: "Hungarian",
        native: "Magyar",
        answers: AnswerWords {
            always: &["ne kérdezd többet", "ne kérdezz többet", "ne kérdezd újra", "minden alkalommal", "mostantól", "ezentúl", "mindig"],
            deny: &["nem", "ne", "soha", "sose", "állj", "stop", "mégse", "tilos"],
            hedges: &[
                "nem tudom", "talán", "lehet", "nem vagyok biztos", "szerintem", "azt hiszem", "várj", "egy pillanat",
                "attól függ", "hmm",
            ],
            question_starts: &["mi", "mit", "miért", "hogyan", "ki", "hol", "mikor", "melyik", "tudnád"],
            consent: &[
                "igen", "jó", "oké", "ok", "okay", "persze", "rendben", "mehet", "nyugodtan", "csináld", "engedélyezem",
                "szabad", "természetesen", "hogyne", "abszolút", "biztos", "biztosan", "naná", "aha",
            ],
            filler: &[
                "és", "aztán", "csak", "ez", "azt", "ezt", "te", "én", "köszönöm", "köszi", "hát", "öö", "ö", "ó", "most",
                "egyszer", "kérlek", "légyszi", "meg",
            ],
            agree: &["semmi gond", "nem probléma", "nincs probléma", "miért ne", "semmi baj"],
        },
        wake_fillers: &["hé", "szia", "helló", "halló", "oké", "ok", "öö", "hát", "figyelj", "na"],
        phrases: Phrases {
            questions: [
                "Futtathatok egy parancsot?",
                "Módosíthatok egy fájlt?",
                "Írhatok egy fájlt?",
                "Törölhetek egy fájlt?",
                "Áthelyezhetek egy fájlt?",
                "Elolvashatok egy fájlt?",
                "Kereshetek az interneten?",
                "Megnyithatok egy weboldalt?",
                "Kereshetek a fájljaid között?",
                "Átgondolhatom?",
                "Használhatom ezt: {}?",
            ],
            yes_no: "Igen vagy nem?",
            use_a_tool: "Használhatok egy eszközt?",
            sorry: "Bocsánat.",
            checking: "Megnézem.",
            sample: "Szia. Így szól a hangom.",
            code_on_screen: "A kód a képernyőn van.",
            command_on_screen: "(lásd a képernyőt)",
        },
    },
    Language {
        code: "ro",
        name: "Romanian",
        native: "Română",
        answers: AnswerWords {
            always: &[
                "nu mai întreba", "nu mă mai întreba", "de fiecare dată", "de acum înainte", "de acum", "întotdeauna", "mereu",
            ],
            deny: &["nu", "niciodată", "stop", "oprește", "anulează", "refuz", "interzis", "deloc"],
            hedges: &[
                "nu știu", "poate", "probabil", "nu sunt sigur", "nu sunt sigură", "cred", "așteaptă", "stai", "un moment",
                "depinde", "hmm",
            ],
            question_starts: &["ce", "cum", "cine", "unde", "când", "care", "ești"],
            consent: &[
                "da", "ok", "okay", "bine", "sigur", "desigur", "firește", "normal", "poți", "continuă", "fă", "aprob",
                "permis", "permit", "perfect", "exact", "hai", "absolut", "bineînțeles", "corect",
            ],
            filler: &[
                "și", "atunci", "doar", "asta", "acesta", "aceasta", "tu", "eu", "mersi", "mulțumesc", "păi", "ă", "ăă", "eh",
                "acum", "o", "dată", "te", "rog", "să", "faci",
            ],
            agree: &["nicio problemă", "nici o problemă", "fără probleme", "de ce nu", "nu i problemă"],
        },
        wake_fillers: &["hei", "salut", "bună", "ok", "păi", "ăă", "ă", "uite", "ascultă", "alo"],
        phrases: Phrases {
            questions: [
                "Pot să rulez o comandă?",
                "Pot să modific un fișier?",
                "Pot să scriu un fișier?",
                "Pot să șterg un fișier?",
                "Pot să mut un fișier?",
                "Pot să citesc un fișier?",
                "Pot să caut pe internet?",
                "Pot să deschid o pagină web?",
                "Pot să caut în fișierele tale?",
                "Pot să mă gândesc la asta?",
                "Pot să folosesc {}?",
            ],
            yes_no: "Da sau nu?",
            use_a_tool: "Pot să folosesc un instrument?",
            sorry: "Scuze.",
            checking: "Verific acum.",
            sample: "Bună. Așa sună vocea mea.",
            code_on_screen: "Codul este pe ecran.",
            command_on_screen: "(vezi ecranul)",
        },
    },
    Language {
        code: "el",
        name: "Greek",
        native: "Ελληνικά",
        answers: AnswerWords {
            always: &[
                "μην ξαναρωτήσεις", "μη με ξαναρωτήσεις", "μην ξαναρωτάς", "κάθε φορά", "από εδώ και πέρα", "από δω και πέρα",
                "από τώρα και στο εξής", "πάντα",
            ],
            deny: &[
                "όχι", "μη", "μην", "δεν", "ποτέ", "σταμάτα", "στοπ", "άκυρο", "ακύρωσε", "ακύρωση", "απαγορεύεται", "αρνούμαι",
            ],
            hedges: &[
                "δεν ξέρω", "δεν είμαι σίγουρος", "δεν είμαι σίγουρη", "ίσως", "μπορεί", "νομίζω", "περίμενε", "μισό λεπτό",
                "μια στιγμή", "εξαρτάται", "χμ",
            ],
            question_starts: &["τι", "γιατί", "πώς", "ποιος", "ποια", "ποιο", "πού", "πότε", "πόσο", "πόσα", "μπορούσες"],
            consent: &[
                "ναι", "ναί", "αμέ", "εντάξει", "οκέι", "οκ", "ok", "okay", "βέβαια", "βεβαίως", "φυσικά", "σίγουρα", "καλά",
                "ωραία", "προχώρα", "κάντο", "κάνε", "επιτρέπεται", "επιτρέπω", "συμφωνώ", "τέλεια", "ελεύθερα",
            ],
            filler: &[
                "και", "λοιπόν", "απλά", "μόνο", "το", "τη", "την", "αυτό", "εσύ", "εγώ", "ευχαριστώ", "παρακαλώ", "ε", "α",
                "τώρα", "μία", "μια", "φορά", "πολύ",
            ],
            agree: &["κανένα πρόβλημα", "δεν υπάρχει πρόβλημα", "γιατί όχι", "δεν πειράζει"],
        },
        wake_fillers: &["γεια", "γειά", "έι", "ε", "εντάξει", "ok", "λοιπόν", "άκου", "ναι"],
        phrases: Phrases {
            questions: [
                "Να εκτελέσω μια εντολή;",
                "Να αλλάξω ένα αρχείο;",
                "Να γράψω ένα αρχείο;",
                "Να διαγράψω ένα αρχείο;",
                "Να μετακινήσω ένα αρχείο;",
                "Να διαβάσω ένα αρχείο;",
                "Να ψάξω στο διαδίκτυο;",
                "Να ανοίξω μια ιστοσελίδα;",
                "Να ψάξω στα αρχεία σου;",
                "Να το σκεφτώ λίγο;",
                "Να χρησιμοποιήσω το {};",
            ],
            yes_no: "Ναι ή όχι;",
            use_a_tool: "Να χρησιμοποιήσω ένα εργαλείο;",
            sorry: "Συγγνώμη.",
            checking: "Για να δω.",
            sample: "Γεια. Έτσι ακούγομαι.",
            code_on_screen: "Ο κώδικας είναι στην οθόνη.",
            command_on_screen: "(δες την οθόνη)",
        },
    },
    Language {
        code: "bg",
        name: "Bulgarian",
        native: "Български",
        answers: AnswerWords {
            always: &[
                "не питай повече", "не ме питай повече", "не питай пак", "не питай отново", "всеки път", "отсега нататък",
                "от сега нататък", "занапред", "винаги",
            ],
            deny: &["не", "недей", "никога", "стоп", "спри", "отказ", "откажи", "отмени", "отказвам", "забранявам"],
            hedges: &[
                "не знам", "не съм сигурен", "не съм сигурна", "може би", "сигурно", "мисля", "чакай", "изчакай", "момент",
                "зависи", "хм",
            ],
            question_starts: &["какво", "защо", "как", "кой", "коя", "кое", "кои", "къде", "кога", "колко", "би"],
            consent: &[
                "да", "добре", "окей", "ок", "ok", "okay", "ясно", "разбира", "разрешавам", "разрешено", "позволявам", "може",
                "можеш", "давай", "действай", "става", "съгласен", "съгласна", "хайде", "чудесно", "естествено",
            ],
            filler: &[
                "и", "така", "само", "просто", "го", "това", "този", "ти", "аз", "си", "се", "мерси", "благодаря", "моля", "е",
                "ъ", "сега", "веднъж", "един", "път", "ами",
            ],
            agree: &["няма проблем", "без проблем", "защо не", "нищо против", "няма проблеми"],
        },
        wake_fillers: &["хей", "ей", "здравей", "здрасти", "окей", "ок", "ами", "ъ", "слушай", "добре", "да"],
        phrases: Phrases {
            questions: [
                "Може ли да изпълня команда?",
                "Може ли да променя файл?",
                "Може ли да запиша файл?",
                "Може ли да изтрия файл?",
                "Може ли да преместя файл?",
                "Може ли да прочета файл?",
                "Може ли да потърся в интернет?",
                "Може ли да отворя уеб страница?",
                "Може ли да търся във файловете ти?",
                "Може ли да го обмисля?",
                "Може ли да използвам {}?",
            ],
            yes_no: "Да или не?",
            use_a_tool: "Може ли да използвам инструмент?",
            sorry: "Извинявай.",
            checking: "Сега ще проверя.",
            sample: "Здравей. Така звуча.",
            code_on_screen: "Кодът е на екрана.",
            command_on_screen: "(виж екрана)",
        },
    },
    Language {
        code: "hr",
        name: "Croatian",
        native: "Hrvatski",
        answers: AnswerWords {
            always: &[
                "ne pitaj više", "nemoj više pitati", "ne pitaj ponovno", "ne pitaj me više", "svaki put", "od sada", "odsad",
                "ubuduće", "uvijek",
            ],
            deny: &[
                "ne", "nemoj", "nikad", "nikada", "stop", "stani", "prekini", "otkaži", "odustani", "odbijam", "zabranjujem",
            ],
            hedges: &[
                "ne znam", "nisam siguran", "nisam sigurna", "možda", "valjda", "mislim", "čekaj", "pričekaj", "trenutak",
                "ovisi", "hm",
            ],
            question_starts: &[
                "što", "šta", "zašto", "kako", "tko", "gdje", "kada", "kad", "koji", "koja", "koje", "koliko", "bi",
            ],
            consent: &[
                "da", "može", "u redu", "redu", "dobro", "ok", "okej", "okay", "naravno", "svakako", "sigurno", "slobodno",
                "možeš", "dopuštam", "dozvoljavam", "dopušteno", "slažem", "važi", "jasno", "odlično", "izvoli", "hajde",
                "napravi",
            ],
            filler: &[
                "pa", "i", "a", "samo", "to", "ovo", "taj", "ti", "ja", "se", "hvala", "molim", "ma", "eh", "sad", "sada",
                "jednom", "u", "ga",
            ],
            agree: &["nema problema", "bez problema", "zašto ne", "nije problem", "nemam ništa protiv"],
        },
        wake_fillers: &["hej", "bok", "halo", "ok", "okej", "pa", "ovaj", "slušaj", "dobro", "da"],
        phrases: Phrases {
            questions: [
                "Smijem li pokrenuti naredbu?",
                "Smijem li izmijeniti datoteku?",
                "Smijem li zapisati datoteku?",
                "Smijem li izbrisati datoteku?",
                "Smijem li premjestiti datoteku?",
                "Smijem li pročitati datoteku?",
                "Smijem li pretražiti internet?",
                "Smijem li otvoriti web-stranicu?",
                "Smijem li pretražiti tvoje datoteke?",
                "Smijem li razmisliti o tome?",
                "Smijem li koristiti {}?",
            ],
            yes_no: "Da ili ne?",
            use_a_tool: "Smijem li koristiti alat?",
            sorry: "Oprosti.",
            checking: "Idem provjeriti.",
            sample: "Bok. Ovako zvučim.",
            code_on_screen: "Kod je na zaslonu.",
            command_on_screen: "(vidi zaslon)",
        },
    },
    Language {
        code: "sk",
        name: "Slovak",
        native: "Slovenčina",
        answers: AnswerWords {
            always: &[
                "už sa nepýtaj", "nepýtaj sa znova", "viac sa nepýtaj", "zakaždým", "vždy keď", "odteraz", "od teraz", "vždy",
                "navždy",
            ],
            deny: &["nie", "nikdy", "nerob", "stop", "zastav", "zruš", "zrušiť", "odmietam", "zakazujem", "nesmieš"],
            hedges: &[
                "neviem", "možno", "asi", "nie som si istý", "nie som si istá", "myslím", "počkaj", "moment", "záleží", "hm",
            ],
            question_starts: &["čo", "prečo", "ako", "kto", "kde", "kedy", "ktorý", "ktorá", "ktoré", "koľko", "mohol", "mohla"],
            consent: &[
                "áno", "ano", "hej", "jasné", "ok", "okej", "okay", "dobre", "súhlasím", "súhlas", "môžeš", "určite",
                "samozrejme", "pokojne", "povoľujem", "povolené", "pokračuj", "poriadku", "iste", "fajn",
            ],
            filler: &[
                "no", "a", "tak", "len", "iba", "to", "toto", "ten", "ty", "ja", "vďaka", "ďakujem", "prosím", "ehm", "eh",
                "teraz", "raz", "si", "mi", "v", "do",
            ],
            agree: &["žiadny problém", "bez problému", "prečo nie", "nevadí", "v pohode"],
        },
        wake_fillers: &["hej", "ahoj", "čau", "ok", "okej", "no", "ehm", "tak", "počuj"],
        phrases: Phrases {
            questions: [
                "Môžem spustiť príkaz?",
                "Môžem upraviť súbor?",
                "Môžem zapísať súbor?",
                "Môžem vymazať súbor?",
                "Môžem presunúť súbor?",
                "Môžem prečítať súbor?",
                "Môžem hľadať na internete?",
                "Môžem otvoriť webovú stránku?",
                "Môžem prehľadať tvoje súbory?",
                "Môžem si to premyslieť?",
                "Môžem použiť {}?",
            ],
            yes_no: "Áno, alebo nie?",
            use_a_tool: "Môžem použiť nástroj?",
            sorry: "Prepáč.",
            checking: "Pozriem sa.",
            sample: "Ahoj. Takto zniem.",
            code_on_screen: "Kód je na obrazovke.",
            command_on_screen: "(pozri obrazovku)",
        },
    },
    Language {
        code: "sl",
        name: "Slovenian",
        native: "Slovenščina",
        answers: AnswerWords {
            always: &[
                "ne sprašuj več", "ne vprašaj več", "ne vprašaj me več", "ne sprašuj me več", "vsakič", "vsakokrat",
                "od zdaj naprej", "odslej", "vedno", "zmeraj",
            ],
            deny: &[
                "ne", "nikar", "nikoli", "stop", "ustavi", "nehaj", "prekliči", "zavrni", "zavračam", "prepovedujem",
            ],
            hedges: &[
                "ne vem", "nisem prepričan", "nisem prepričana", "mogoče", "morda", "mislim", "čakaj", "počakaj", "trenutek",
                "odvisno", "hm",
            ],
            question_starts: &["kaj", "zakaj", "kako", "kdo", "kje", "kdaj", "kateri", "katera", "katero", "koliko", "bi"],
            consent: &[
                "ja", "seveda", "v redu", "redu", "dobro", "prav", "ok", "okej", "okay", "lahko", "kar", "izvoli", "dovolim",
                "dovoljeno", "strinjam", "zagotovo", "gotovo", "jasno", "odlično", "naredi", "velja",
            ],
            filler: &[
                "pa", "in", "a", "samo", "to", "ta", "ti", "jaz", "se", "hvala", "prosim", "no", "eh", "zdaj", "enkrat", "v",
                "da", "ga",
            ],
            agree: &["ni problema", "brez problema", "brez težav", "zakaj pa ne", "zakaj ne", "nič hudega"],
        },
        wake_fillers: &["hej", "živjo", "zdravo", "ok", "okej", "no", "torej", "poslušaj", "ja"],
        phrases: Phrases {
            questions: [
                "Ali lahko zaženem ukaz?",
                "Ali lahko spremenim datoteko?",
                "Ali lahko zapišem datoteko?",
                "Ali lahko izbrišem datoteko?",
                "Ali lahko premaknem datoteko?",
                "Ali lahko preberem datoteko?",
                "Ali lahko iščem po spletu?",
                "Ali lahko odprem spletno stran?",
                "Ali lahko iščem po tvojih datotekah?",
                "Ali lahko o tem razmislim?",
                "Ali lahko uporabim {}?",
            ],
            yes_no: "Ja ali ne?",
            use_a_tool: "Ali lahko uporabim orodje?",
            sorry: "Oprosti.",
            checking: "Naj preverim.",
            sample: "Živjo. Tako zvenim.",
            code_on_screen: "Koda je na zaslonu.",
            command_on_screen: "(glej zaslon)",
        },
    },
    Language {
        code: "et",
        name: "Estonian",
        native: "Eesti",
        answers: AnswerWords {
            always: &[
                "ära enam küsi", "ära rohkem küsi", "ära uuesti küsi", "iga kord", "edaspidi", "nüüdsest", "alati",
            ],
            deny: &[
                "ei", "ära", "mitte", "iial", "stopp", "stop", "peatu", "lõpeta", "katkesta", "tühista", "keela", "keeldun",
            ],
            hedges: &[
                "ma ei tea", "ei tea", "võib-olla", "võib olla", "vist", "pole kindel", "ei ole kindel", "ma arvan", "oota",
                "üks hetk", "hetk", "oleneb", "hmm",
            ],
            question_starts: &["mis", "miks", "kuidas", "kes", "kus", "millal", "milline", "millised", "kui", "kas", "mida"],
            consent: &[
                "jah", "jaa", "ja", "jep", "okei", "ok", "okay", "hästi", "hea", "olgu", "muidugi", "kindlasti", "loomulikult",
                "selge", "luban", "lubatud", "võid", "tee", "lase", "nõus", "sobib", "palun",
            ],
            filler: &[
                "no", "siis", "ainult", "lihtsalt", "see", "seda", "sa", "ma", "aitäh", "tänan", "ee", "nüüd", "üks", "ära",
                "küll", "väga",
            ],
            agree: &["pole probleemi", "ei ole probleemi", "miks mitte", "pole hullu"],
        },
        wake_fillers: &["hei", "tere", "kuule", "okei", "ok", "no", "ee", "nii", "jah"],
        phrases: Phrases {
            questions: [
                "Kas ma tohin käivitada käsu?",
                "Kas ma tohin faili muuta?",
                "Kas ma tohin faili kirjutada?",
                "Kas ma tohin faili kustutada?",
                "Kas ma tohin faili teisaldada?",
                "Kas ma tohin faili lugeda?",
                "Kas ma tohin veebist otsida?",
                "Kas ma tohin veebilehe avada?",
                "Kas ma tohin sinu failidest otsida?",
                "Kas ma tohin selle üle mõelda?",
                "Kas ma tohin kasutada tööriista {}?",
            ],
            yes_no: "Jah või ei?",
            use_a_tool: "Kas ma tohin kasutada tööriista?",
            sorry: "Vabandust.",
            checking: "Ma vaatan järele.",
            sample: "Tere. Selline on minu hääl.",
            code_on_screen: "Kood on ekraanil.",
            command_on_screen: "(vaata ekraani)",
        },
    },
    Language {
        code: "lv",
        name: "Latvian",
        native: "Latviešu",
        answers: AnswerWords {
            always: &[
                "vairs nejautā", "nejautā vairs", "nejautā atkal", "vairāk nejautā", "katru reizi", "ikreiz", "no šī brīža",
                "turpmāk", "vienmēr",
            ],
            deny: &[
                "nē", "ne", "nekad", "nedari", "stop", "apstājies", "beidz", "atcel", "atcelt", "aizliedzu", "nedrīksti",
                "noraidu",
            ],
            hedges: &[
                "nezinu", "neesmu drošs", "neesmu droša", "varbūt", "laikam", "man šķiet", "es domāju", "pagaidi",
                "vienu mirkli", "mirkli", "atkarīgs", "hmm",
            ],
            question_starts: &["kas", "kāpēc", "kā", "kurš", "kura", "kur", "kad", "cik", "ko", "vai"],
            consent: &[
                "jā", "labi", "okei", "ok", "okay", "protams", "noteikti", "skaidrs", "drīksti", "vari", "atļauju", "atļauts",
                "dari", "aiziet", "piekrītu", "lieliski", "droši", "lūdzu", "der",
            ],
            filler: &[
                "nu", "un", "tad", "tikai", "to", "tas", "šo", "tu", "es", "paldies", "ē", "ā", "tagad", "vienu", "reizi",
                "vienreiz", "ļoti",
            ],
            agree: &["nav problēmu", "bez problēmām", "kāpēc ne", "nekas"],
        },
        wake_fillers: &["hei", "čau", "sveiks", "sveiki", "labdien", "okei", "ok", "nu", "klau", "klausies", "jā"],
        phrases: Phrases {
            questions: [
                "Vai drīkstu izpildīt komandu?",
                "Vai drīkstu mainīt failu?",
                "Vai drīkstu rakstīt failā?",
                "Vai drīkstu dzēst failu?",
                "Vai drīkstu pārvietot failu?",
                "Vai drīkstu nolasīt failu?",
                "Vai drīkstu meklēt internetā?",
                "Vai drīkstu atvērt tīmekļa lapu?",
                "Vai drīkstu meklēt tavos failos?",
                "Vai drīkstu to apdomāt?",
                "Vai drīkstu izmantot {}?",
            ],
            yes_no: "Jā vai nē?",
            use_a_tool: "Vai drīkstu izmantot rīku?",
            sorry: "Piedod.",
            checking: "Tūlīt paskatīšos.",
            sample: "Sveiki. Tā es izklausos.",
            code_on_screen: "Kods ir uz ekrāna.",
            command_on_screen: "(skaties ekrānā)",
        },
    },
    Language {
        code: "lt",
        name: "Lithuanian",
        native: "Lietuvių",
        answers: AnswerWords {
            always: &[
                "daugiau neklausk", "nebeklausk", "neklausk daugiau", "neklausk vėl", "kiekvieną kartą", "kaskart", "nuo šiol",
                "nuo dabar", "visada",
            ],
            deny: &[
                "ne", "niekada", "nedaryk", "stop", "sustok", "baik", "nutrauk", "atšauk", "atšaukti", "draudžiu", "atsisakau",
                "negalima",
            ],
            hedges: &[
                "nežinau", "nesu tikras", "nesu tikra", "galbūt", "gal", "turbūt", "manau", "palauk", "luktelk", "minutėlę",
                "priklauso", "hmm",
            ],
            question_starts: &["kas", "kodėl", "kaip", "kur", "kada", "kuris", "kuri", "kiek", "ką", "ar"],
            consent: &[
                "taip", "gerai", "okei", "ok", "okay", "žinoma", "aišku", "tikrai", "būtinai", "gali", "leidžiu", "leidžiama",
                "daryk", "pirmyn", "sutinku", "puiku", "tinka", "prašom", "jo", "aha",
            ],
            filler: &[
                "na", "ir", "tai", "tik", "tiesiog", "tą", "šitą", "tu", "aš", "ačiū", "dėkui", "prašau", "e", "a", "dabar",
                "vieną", "kartą", "labai",
            ],
            agree: &["jokių problemų", "nėra problemų", "kodėl ne", "nieko tokio"],
        },
        wake_fillers: &["ei", "labas", "sveikas", "sveiki", "okei", "ok", "na", "klausyk", "taip"],
        phrases: Phrases {
            questions: [
                "Ar galiu vykdyti komandą?",
                "Ar galiu pakeisti failą?",
                "Ar galiu įrašyti failą?",
                "Ar galiu ištrinti failą?",
                "Ar galiu perkelti failą?",
                "Ar galiu perskaityti failą?",
                "Ar galiu ieškoti internete?",
                "Ar galiu atidaryti tinklalapį?",
                "Ar galiu ieškoti tavo failuose?",
                "Ar galiu tai apgalvoti?",
                "Ar galiu naudoti {}?",
            ],
            yes_no: "Taip ar ne?",
            use_a_tool: "Ar galiu naudoti įrankį?",
            sorry: "Atsiprašau.",
            checking: "Tuoj pažiūrėsiu.",
            sample: "Labas. Štai kaip aš skambu.",
            code_on_screen: "Kodas yra ekrane.",
            command_on_screen: "(žiūrėk ekrane)",
        },
    },
    Language {
        code: "zh",
        name: "Chinese (Mandarin)",
        native: "中文",
        // Matched a character at a time (see `spaced`), so a phrase here
        // matches wherever its characters appear together.
        answers: AnswerWords {
            always: &[
                "以后不用再问", "以后都不用问", "不用再问", "别再问", "不要再问", "每次都可以", "从现在开始", "一直", "总是",
                "永远", "以后不用问",
            ],
            deny: &["不要", "不", "别", "否", "拒绝", "取消", "停", "算了", "禁止", "没门"],
            hedges: &[
                "不知道", "不确定", "不太确定", "也许", "可能", "大概", "等一下", "等等", "让我想想", "我觉得", "吗",
                "好不好", "行不行", "可不可以", "要不要", "嗯哼",
            ],
            question_starts: &["什么", "为什么", "怎么", "谁", "哪", "哪里", "是不是", "能不能", "会不会", "有没有"],
            consent: &[
                "好", "好的", "可以", "行", "是", "是的", "对", "嗯", "同意", "允许", "当然", "继续", "确定", "执行", "批准",
                "没错", "去吧", "来吧", "好啊", "好吧", "ok",
            ],
            filler: &[
                "吧", "啊", "呀", "的", "了", "就", "那", "那么", "这", "这个", "这次", "一下", "一次", "你", "我", "请",
                "谢谢", "嗯嗯", "哦", "噢", "呃", "然后", "现在", "做", "吧吧",
            ],
            agree: &["没问题", "没关系", "不错", "不客气", "不用担心", "无所谓"],
        },
        wake_fillers: &["嘿", "喂", "哎", "嗨", "你", "好", "那", "个", "嗯", "呃", "啊", "哦", "请", "ok"],
        phrases: Phrases {
            questions: [
                "我可以运行一条命令吗？",
                "我可以修改一个文件吗？",
                "我可以写入一个文件吗？",
                "我可以删除一个文件吗？",
                "我可以移动一个文件吗？",
                "我可以读取一个文件吗？",
                "我可以上网搜索吗？",
                "我可以打开一个网页吗？",
                "我可以搜索你的文件吗？",
                "我可以思考一下吗？",
                "我可以使用{}吗？",
            ],
            yes_no: "可以，还是不可以？",
            use_a_tool: "我可以使用一个工具吗？",
            sorry: "抱歉。",
            checking: "我查一下。",
            sample: "你好。这是我的声音。",
            code_on_screen: "代码在屏幕上。",
            command_on_screen: "屏幕上的命令",
        },
    },
    Language {
        code: "ja",
        name: "Japanese",
        native: "日本語",
        // Hiragana and kanji are matched a character at a time, as Chinese is.
        answers: AnswerWords {
            always: &[
                "もう聞かないで", "もう聞かなくていい", "聞かなくていい", "聞かないで", "毎回", "いつも", "常に", "これからは", "これからも",
                "今後は", "今後も", "ずっと",
            ],
            deny: &[
                "いいえ", "いえ", "いや", "いやだ", "だめ", "駄目", "ダメ", "やめて", "やめろ", "やめとく", "やめて", "しないで", "拒否", "却下",
                "キャンセル", "中止", "ストップ", "ノー", "許可しない", "許可しません", "なし", "ううん", "無理",
            ],
            hedges: &[
                "わからない", "分からない", "わかりません", "分かりません", "たぶん", "多分", "かもしれない", "かも", "ちょっと待って", "待って",
                "考えさせて", "どうしよう", "どうかな", "もういい", "結構です",
                // "Fine" or "no thanks, I'm fine": ask again.
                "大丈夫",
            ],
            question_starts: &["何", "なに", "なん", "なぜ", "どうして", "どう", "どこ", "誰", "だれ", "いつ", "どの", "どれ"],
            consent: &[
                "うん", "ええ", "いい", "いいよ", "いいですよ", "いいね", "オーケー", "オッケー", "オーケーです", "了解", "了解です", "許可", "許可する", "許可して",
                "許可します", "お願い", "お願いします", "どうぞ", "もちろん", "もちろんです", "やって", "やってください", "実行", "実行して", "続けて",
                "進めて", "構いません", "かまいません", "そうして", "そうです", "そう", "イエス", "承認", "ok",
            ],
            filler: &[
                "じゃあ", "では", "それで", "それ", "今回は", "今回だけ", "今回", "一度だけ", "一回だけ", "ください", "ありがとう", "ありがとうございます",
                "えっと", "あの", "まあ", "今", "すぐ", "ね", "よ", "です", "ぜひ",
            ],
            // Said first so that "はい、やって" has no "いや" in it.
            agree: &["はい", "いい、やって", "問題ない", "問題ないです", "問題ありません", "問題なし"],
        },
        // A letter at a time, as they're matched: "ねえ", "あの", "えっと".
        wake_fillers: &["ね", "え", "ぇ", "あ", "の", "っ", "と", "う", "ん", "は", "い", "お", "さ", "じ", "ゃ", "ー", "ヘイ", "ヘーイ", "オーケー", "オッケー", "ハイ", "ok"],
        phrases: Phrases {
            questions: [
                "コマンドを実行してもいいですか？",
                "ファイルを変更してもいいですか？",
                "ファイルに書き込んでもいいですか？",
                "ファイルを削除してもいいですか？",
                "ファイルを移動してもいいですか？",
                "ファイルを読んでもいいですか？",
                "ウェブを検索してもいいですか？",
                "ウェブページを開いてもいいですか？",
                "ファイルを検索してもいいですか？",
                "少し考えてもいいですか？",
                "{}を使ってもいいですか？",
            ],
            yes_no: "はい、いいえ、でお答えください。",
            use_a_tool: "ツールを使ってもいいですか？",
            sorry: "すみません。",
            checking: "確認しますね。",
            sample: "こんにちは。これが私の声です。",
            code_on_screen: "コードは画面にあります。",
            command_on_screen: "画面にあるコマンド",
        },
    },
    Language {
        code: "ko",
        name: "Korean",
        native: "한국어",
        answers: AnswerWords {
            always: &[
                "다시 묻지 마세요", "다시 묻지 마", "다시 안 물어봐도 돼", "묻지 마세요", "묻지 마", "앞으로도", "앞으로",
                "매번", "언제나", "항상",
            ],
            deny: &[
                "아니요", "아니오", "아니", "아뇨", "안", "안돼", "안돼요", "싫어", "싫어요", "하지 마", "하지마", "거절",
                "취소", "중지", "멈춰", "그만",
            ],
            hedges: &[
                "잘 모르겠어요", "잘 모르겠어", "모르겠어요", "모르겠어", "글쎄요", "글쎄", "아마도", "아마", "잠깐만",
                "잠깐", "잠시만", "생각해 볼게", "생각해 볼게요",
                // "Fine" or "no thanks, I'm fine": ask again.
                "괜찮아", "괜찮아요", "괜찮습니다",
            ],
            question_starts: &["뭐", "무엇", "무슨", "왜", "어떻게", "누가", "누구", "어디", "언제", "어느"],
            consent: &[
                "네", "예", "응", "그래", "그래요", "좋아", "좋아요", "좋습니다", "허락",
                "허락해", "허락할게", "허락합니다", "해", "해요", "하세요", "해도", "돼", "돼요", "됩니다", "물론", "물론이죠",
                "당연하지", "알았어", "알겠어요", "알겠습니다", "진행", "진행해", "진행하세요", "계속", "오케이", "확인",
                "승인", "ok",
            ],
            filler: &[
                "그럼", "그냥", "이번", "이번만", "한번", "한", "번", "좀", "제발", "부탁해", "부탁해요", "고마워", "고마워요",
                "감사합니다", "음", "어", "아", "자", "지금", "바로", "그거", "이거", "요",
            ],
            agree: &["문제 없어요", "문제없어요", "문제 없어", "문제없어", "문제 없습니다", "상관없어요", "상관없어"],
        },
        wake_fillers: &["야", "저기", "저기요", "어", "음", "아", "자", "헤이", "오케이", "좋아", "네", "그", "ok"],
        phrases: Phrases {
            questions: [
                "명령을 실행해도 될까요?",
                "파일을 수정해도 될까요?",
                "파일을 써도 될까요?",
                "파일을 삭제해도 될까요?",
                "파일을 옮겨도 될까요?",
                "파일을 읽어도 될까요?",
                "웹을 검색해도 될까요?",
                "웹 페이지를 열어도 될까요?",
                "파일을 검색해도 될까요?",
                "생각해 봐도 될까요?",
                "{} 도구를 사용해도 될까요?",
            ],
            yes_no: "네, 아니요로 답해 주세요.",
            use_a_tool: "도구를 사용해도 될까요?",
            sorry: "죄송해요.",
            checking: "확인해 볼게요.",
            sample: "안녕하세요. 제 목소리는 이렇습니다.",
            code_on_screen: "코드는 화면에 있어요.",
            command_on_screen: "화면의 명령어",
        },
    },
    Language {
        code: "ar",
        name: "Arabic",
        native: "العربية",
        answers: AnswerWords {
            always: &[
                "لا تسأل مرة أخرى", "لا تسألني مرة أخرى", "لا تسأل بعد الآن", "لا تسألني بعد الآن", "بدون سؤال", "دائما", "في كل مرة",
                "كل مرة", "من الآن فصاعدا", "من الآن",
            ],
            deny: &["لا", "كلا", "لأ", "أبدا", "ممنوع", "توقف", "قف", "إلغاء", "ألغ", "الغي", "ارفض", "أرفض", "مرفوض", "لن", "ليس", "مش", "بلاش"],
            hedges: &[
                "لا أعرف", "لا أدري", "لست متأكدا", "لست متأكدة", "غير متأكد", "ربما", "يمكن", "قد", "انتظر", "لحظة", "دقيقة", "دعني أفكر",
                "مش عارف", "لا أعتقد",
            ],
            question_starts: &["ما", "ماذا", "لماذا", "كيف", "أين", "متى", "هل", "أي", "كم", "ليش", "ليه", "شو", "إيش"],
            consent: &[
                "نعم", "أجل", "ايوه", "أيوا", "أيوة", "بلى", "اه", "موافق", "موافقة", "حسنا", "طيب", "تمام", "ماشي", "أوكي", "اوكيه", "ok", "طبعا",
                "بالتأكيد", "أكيد", "بالطبع", "تفضل", "تفضلي", "اسمح", "أسمح", "مسموح", "افعل", "افعلها", "افعل ذلك", "نفذ", "نفذه", "استمر", "تابع",
                "واصل", "جيد", "ممتاز", "صحيح",
            ],
            filler: &[
                "هذه", "هذا", "المرة", "الآن", "فقط", "مرة", "واحدة", "من", "فضلك", "لو", "سمحت", "رجاء", "شكرا", "إذن", "يا", "لك", "بذلك", "ذلك",
                "على", "كل", "حال", "يلا", "هيا", "إم", "آه",
            ],
            agree: &["لا مشكلة", "لا بأس", "لا مانع", "لا مانع لدي", "ما في مشكلة", "مفيش مشكلة", "بدون مشكلة", "لم لا", "ليس لدي مانع"],
        },
        wake_fillers: &["يا", "هاي", "مرحبا", "اه", "آه", "إم", "امم", "طيب", "حسنا", "نعم", "أوكي", "إذن", "هيا", "أهلا", "ok"],
        phrases: Phrases {
            questions: [
                "هل يمكنني تنفيذ أمر؟",
                "هل يمكنني تعديل ملف؟",
                "هل يمكنني كتابة ملف؟",
                "هل يمكنني حذف ملف؟",
                "هل يمكنني نقل ملف؟",
                "هل يمكنني قراءة ملف؟",
                "هل يمكنني البحث في الويب؟",
                "هل يمكنني فتح صفحة ويب؟",
                "هل يمكنني البحث في الملفات؟",
                "هل يمكنني التفكير قليلا؟",
                "هل يمكنني استخدام {}؟",
            ],
            yes_no: "نعم أم لا، من فضلك.",
            use_a_tool: "هل يمكنني استخدام أداة؟",
            sorry: "عذرا.",
            checking: "سأتحقق من ذلك.",
            sample: "مرحبا. هكذا يبدو صوتي.",
            code_on_screen: "الشفرة على الشاشة.",
            command_on_screen: "الأمر على الشاشة",
        },
    },
    Language {
        code: "hi",
        name: "Hindi",
        native: "हिन्दी",
        answers: AnswerWords {
            always: &[
                "दोबारा मत पूछो", "दोबारा मत पूछना", "फिर से मत पूछो", "फिर मत पूछना", "मत पूछो", "हर बार", "अब से",
                "आगे से", "हमेशा",
            ],
            // "बस" is "enough": "बस करो" is "stop it".
            deny: &["नहीं", "नही", "ना", "न", "मत", "रुको", "रोको", "रद्द", "मना", "बस"],
            hedges: &[
                "पता नहीं", "मालूम नहीं", "पक्का नहीं", "शायद", "मुझे लगता", "सोचने दो", "एक मिनट", "रुकिए", "हम्म",
            ],
            question_starts: &["क्या", "क्यों", "कैसे", "कौन", "कहाँ", "कहां", "कब", "कौनसा"],
            consent: &[
                "हाँ", "हां", "हा", "जी", "ठीक", "बिल्कुल", "बिलकुल", "ज़रूर", "जरूर", "चलो", "करो", "कीजिए", "करिए",
                "अनुमति", "इजाज़त", "इजाजत", "सही", "अच्छा", "ओके", "ok", "हाँजी",
            ],
            filler: &[
                "है", "हैं", "तो", "अभी", "इस", "बार", "एक", "यह", "ये", "वो", "कर", "दो", "लो", "आप", "तुम", "मैं",
                "धन्यवाद", "शुक्रिया", "प्लीज़", "प्लीज", "कृपया", "अरे", "भाई", "दीजिए",
            ],
            agree: &["कोई बात नहीं", "कोई दिक्कत नहीं", "कोई समस्या नहीं", "कोई परेशानी नहीं"],
        },
        wake_fillers: &["अरे", "हे", "सुनो", "सुनिए", "हेलो", "हैलो", "ओके", "अच्छा", "तो", "हाँ", "जी", "भाई", "ए", "ok"],
        phrases: Phrases {
            questions: [
                "क्या मैं एक कमांड चला सकता हूँ?",
                "क्या मैं एक फ़ाइल बदल सकता हूँ?",
                "क्या मैं एक फ़ाइल लिख सकता हूँ?",
                "क्या मैं एक फ़ाइल मिटा सकता हूँ?",
                "क्या मैं एक फ़ाइल दूसरी जगह ले जा सकता हूँ?",
                "क्या मैं एक फ़ाइल पढ़ सकता हूँ?",
                "क्या मैं इंटरनेट पर खोज सकता हूँ?",
                "क्या मैं एक वेब पेज खोल सकता हूँ?",
                "क्या मैं आपकी फ़ाइलें खोज सकता हूँ?",
                "क्या मैं इस पर सोच सकता हूँ?",
                "क्या मैं {} इस्तेमाल कर सकता हूँ?",
            ],
            yes_no: "हाँ या नहीं?",
            use_a_tool: "क्या मैं एक टूल इस्तेमाल कर सकता हूँ?",
            sorry: "माफ़ कीजिए।",
            checking: "अभी देखते हैं।",
            sample: "नमस्ते। मेरी आवाज़ ऐसी है।",
            code_on_screen: "कोड स्क्रीन पर है।",
            command_on_screen: "स्क्रीन पर दिया गया कमांड",
        },
    },
    Language {
        code: "vi",
        name: "Vietnamese",
        native: "Tiếng Việt",
        answers: AnswerWords {
            always: &[
                "không cần hỏi lại", "đừng hỏi lại", "khỏi hỏi lại", "luôn luôn", "luôn", "mỗi lần", "từ nay", "từ giờ",
            ],
            deny: &["không", "ko", "đừng", "chưa", "dừng", "hủy", "huỷ", "từ chối", "cấm", "chẳng"],
            hedges: &[
                "không biết", "không chắc", "chưa chắc", "có lẽ", "có thể", "để tôi nghĩ", "chờ đã", "đợi đã", "khoan",
                "tôi nghĩ", "chắc là", "được không",
            ],
            question_starts: &[
                "gì", "cái gì", "tại sao", "sao", "vì sao", "như thế nào", "làm sao", "ai", "ở đâu", "đâu", "khi nào",
                "bao giờ", "nào", "có phải",
            ],
            consent: &[
                "vâng", "có", "dạ", "ừ", "ừm", "ờ", "được", "đồng ý", "cho phép", "chắc chắn", "tất nhiên", "dĩ nhiên",
                "đúng", "làm đi", "tiếp tục", "tiếp", "phải", "chấp nhận", "duyệt", "ok", "oke",
            ],
            filler: &[
                "rồi", "thì", "cứ", "đi", "nhé", "nha", "nhá", "ạ", "à", "lần", "này", "một", "bạn", "tôi", "em", "anh",
                "chị", "cảm ơn", "cám ơn", "xin", "làm", "vậy", "thế",
            ],
            agree: &["không sao", "không vấn đề gì", "không có gì", "không thành vấn đề", "được thôi"],
        },
        wake_fillers: &["này", "ê", "chào", "xin", "à", "ừ", "ờ", "ừm", "thì", "vâng", "dạ", "nè", "ok"],
        phrases: Phrases {
            questions: [
                "Tôi có thể chạy một lệnh không?",
                "Tôi có thể sửa một tệp không?",
                "Tôi có thể ghi một tệp không?",
                "Tôi có thể xóa một tệp không?",
                "Tôi có thể di chuyển một tệp không?",
                "Tôi có thể đọc một tệp không?",
                "Tôi có thể tìm trên mạng không?",
                "Tôi có thể mở một trang web không?",
                "Tôi có thể tìm trong các tệp của bạn không?",
                "Tôi có thể suy nghĩ một chút không?",
                "Tôi có thể dùng {} không?",
            ],
            yes_no: "Có hay không?",
            use_a_tool: "Tôi có thể dùng một công cụ không?",
            sorry: "Xin lỗi.",
            checking: "Để tôi xem.",
            sample: "Xin chào. Đây là giọng nói của tôi.",
            code_on_screen: "Mã nằm trên màn hình.",
            command_on_screen: "lệnh trên màn hình",
        },
    },
    Language {
        code: "id",
        name: "Indonesian",
        native: "Bahasa Indonesia",
        answers: AnswerWords {
            always: &[
                "jangan tanya lagi", "tidak usah tanya lagi", "nggak usah tanya lagi", "gak usah tanya lagi",
                "mulai sekarang", "setiap kali", "seterusnya", "selalu",
            ],
            deny: &[
                "tidak", "tak", "nggak", "ngga", "gak", "ga", "enggak", "engga", "jangan", "bukan", "batal", "batalkan",
                "berhenti", "tolak", "menolak", "dilarang",
            ],
            hedges: &[
                "tidak tahu", "nggak tahu", "gak tahu", "entah", "mungkin", "kayaknya", "sepertinya", "tidak yakin",
                "kurang yakin", "belum yakin", "tunggu", "sebentar", "saya rasa",
            ],
            question_starts: &[
                "apa", "apakah", "kenapa", "mengapa", "bagaimana", "gimana", "siapa", "di mana", "dimana", "kapan",
                "yang mana", "bisakah", "bolehkah",
            ],
            consent: &[
                "ya", "iya", "yap", "yup", "ok", "oke", "okay", "boleh", "silakan", "silahkan", "baik", "baiklah", "setuju",
                "izinkan", "diizinkan", "tentu", "pasti", "lanjut", "lanjutkan", "jalan", "jalankan", "sip", "gas", "betul",
                "benar",
            ],
            filler: &[
                "saja", "aja", "deh", "dong", "kok", "sih", "nah", "lah", "terus", "lalu", "ini", "itu", "kali", "sekali",
                "satu", "kamu", "anda", "saya", "aku", "terima", "kasih", "makasih", "tolong", "untuk", "yang", "sudah",
                "udah", "sekarang",
            ],
            agree: &["tidak masalah", "nggak masalah", "gak masalah", "tidak apa-apa", "nggak apa-apa", "gak apa-apa"],
        },
        wake_fillers: &["hai", "halo", "hei", "eh", "oke", "ok", "nah", "ya", "jadi", "em", "eum", "anu", "permisi", "tolong"],
        phrases: Phrases {
            questions: [
                "Bolehkah saya menjalankan perintah?",
                "Bolehkah saya mengubah sebuah berkas?",
                "Bolehkah saya menulis sebuah berkas?",
                "Bolehkah saya menghapus sebuah berkas?",
                "Bolehkah saya memindahkan sebuah berkas?",
                "Bolehkah saya membaca sebuah berkas?",
                "Bolehkah saya mencari di internet?",
                "Bolehkah saya membuka halaman web?",
                "Bolehkah saya mencari di berkas Anda?",
                "Bolehkah saya memikirkannya dulu?",
                "Bolehkah saya memakai {}?",
            ],
            yes_no: "Ya atau tidak?",
            use_a_tool: "Bolehkah saya memakai sebuah alat?",
            sorry: "Maaf.",
            checking: "Saya periksa dulu.",
            sample: "Halo. Beginilah suara saya.",
            code_on_screen: "Kodenya ada di layar.",
            command_on_screen: "perintah di layar",
        },
    },
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn locales() {
        for (locale, want) in [("de_DE.UTF-8@euro", "de"), ("pt-BR", "pt"), ("zh-Hant-TW", "zh"), ("es-419", "es"), ("C.UTF-8", ""), ("POSIX", ""), ("", "")] {
            assert_eq!(locale_language(locale), want, "{locale}");
        }
        let r = resolve_with("", "de_DE.UTF-8");
        assert_eq!((r.whisper.as_str(), r.code), ("de", "de"));
        // No locale, or one not in the list: English.
        assert_eq!(resolve_with("", "").code, "en");
        assert_eq!(resolve_with("", "th_TH.UTF-8").code, "en");
        assert_eq!(resolve_with("pt", "en_GB.UTF-8").code, "pt");
        // Something whisper knows but we don't: whisper gets it, the rest is English.
        let r = resolve_with("th", "de_DE.UTF-8");
        assert_eq!((r.whisper.as_str(), r.code), ("th", "en"));
        assert_eq!(resolve_with("auto", "").whisper, "auto");
        assert_eq!(resolve_with(" DE ", "").code, "de");
    }

    #[test]
    fn tables_are_complete() {
        let mut codes = std::collections::HashSet::new();
        for l in &LANGUAGES {
            assert!(codes.insert(l.code), "{} twice", l.code);
            // Chinese has none for now.
            assert_eq!(crate::voices::usual(l.code).is_some(), l.code != "zh", "{}", l.code);
            assert_eq!(l.question(AskKind::Tool, "Gmail").matches("Gmail").count(), 1, "{}", l.code);
            assert_eq!(l.question(AskKind::Tool, "Tool"), l.phrases.use_a_tool);
            for list in [l.answers.consent, l.answers.deny, l.answers.always, l.answers.filler, l.wake_fillers] {
                assert!(list.iter().all(|w| *w == w.to_lowercase() && !w.trim().is_empty()), "{}: {list:?}", l.code);
            }
            // A yes word that's also a no word would make "yes" deny.
            for w in l.answers.consent {
                assert!(!l.answers.deny.contains(w), "{}: {w} is both yes and no", l.code);
            }
            assert!(l.instruction().is_some() != l.is_english());
        }
    }
}
