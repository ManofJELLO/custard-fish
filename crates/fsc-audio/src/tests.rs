use super::*;

pub(crate) fn test_env() -> &'static ort::environment::Environment {
    onnx().unwrap()
}

/// The usual settings, or with `FSC_TEST_MODEL=small-q8_0` that model
/// alone, on the CPU: as a PC without a fast GPU hears. `parakeet`: with that
/// or Cohere, and whisper where neither knows the language. `usual`: as on this PC.
fn test_cfg() -> VoiceConfig {
    match std::env::var("FSC_TEST_MODEL") {
        Ok(model) if model == "usual" => VoiceConfig::default(),
        Ok(model) if model == "parakeet" => VoiceConfig { gpu: false, ..Default::default() },
        Ok(model) => VoiceConfig { whisper_model: model, gpu: false, wake_model: "".into(), cpu_model: "".into(), slow_cpu_model: "".into(), ..Default::default() },
        Err(_) => VoiceConfig::default(),
    }
}

/// `n` of the voices, women's and men's by turns. What one says, it says the
/// same way each time, so tests that need many takes ask several.
fn some_voices(n: usize) -> impl Iterator<Item = Tts> {
    let styles = ["M5", "F5", "M1", "F1", "M3", "F2", "M2", "F3", "M4", "F4"];
    styles.into_iter().take(n).map(|s| Tts::load(test_env(), &format!("en-{s}-supertonic"), 1.0, true).unwrap())
}

/// Whisper with `cfg`'s models. Paced (`FSC_TEST_PACED`), nothing goes by how
/// quick this PC was, which differs from run to run, and so would the words:
/// each run counts as 0.32 s, and a small model on the CPU goes through the
/// least of its window, as on a slow PC.
fn load_stt(cfg: &VoiceConfig) -> Stt {
    let mut stt = Stt::load(&models::speech_models(cfg), &cfg.spoken().whisper, cfg.gpu, &cfg.wake_phrase).unwrap();
    if paced().is_some() {
        // As quick as `paced` has the answers come.
        stt::pin_took(320);
        if !cfg.gpu && models::is_small(&models::whisper_path(cfg)) {
            stt.set_short_window(Some(stt::LEAST_WINDOW));
        }
    }
    stt
}

/// The voice tests' models, for CI: what `test_cfg` uses, with the voices,
/// and the voice-print model, each checked against its SHA-256.
/// `FSC_TEST_MODEL=small-q8_0 cargo test -p fsc-audio --release -- --ignored fetch_voice_test_models`
#[test]
#[ignore]
fn fetch_voice_test_models() {
    let cfg = test_cfg();
    let mut files = models::required(&cfg);
    // (On a GPU, only if asked for: most tests have whisper there.)
    files.extend(models::parakeet_path(&cfg).filter(|_| !cfg.gpu).iter().flat_map(|dir| models::Ear::Parakeet.files(dir, false)));
    files.push(models::speaker_file());
    for m in files.iter().filter(|m| !models::verified(m)) {
        eprintln!("fetching {}", m.path.display());
        models::download(m, |_, _| {}).unwrap();
        assert!(models::verified(m), "{} doesn't check out", m.path.display());
    }
}

/// Without a GPU, Parakeet and Cohere hear the languages they know, and whisper
/// the rest.
#[test]
#[ignore = "needs the models"]
fn the_model_goes_with_the_language() {
    let cfg = VoiceConfig { gpu: false, ..Default::default() };
    let models = models::speech_models(&cfg);
    let load = |m: &models::SpeechModels, language| Stt::load(m, language, false, &cfg.wake_phrase).unwrap();
    let stt = load(&models, "de");
    assert_eq!((stt.model.as_str(), &stt.cpu_fallback, stt.separate_wake()), ("parakeet-ultra", &None, false));
    assert!(["de", "en", "sv"].iter().all(|l| stt.suits(l)) && !["ja", "el", "tr", "auto"].iter().any(|l| stt.suits(l)));
    let stt = load(&models, "ja");
    assert_eq!((stt.model.as_str(), &stt.cpu_fallback, stt.separate_wake()), ("cohere-nano", &None, false));
    assert!(["ja", "zh", "el"].iter().all(|l| stt.suits(l)) && !["en", "tr", "auto"].iter().any(|l| stt.suits(l)));
    let stt = load(&models, "tr");
    assert!(stt.model.starts_with("ggml-") && stt.suits("hi") && stt.suits("auto") && !stt.suits("en") && !stt.suits("ja"));
    // There, but it won't run: whisper does it, and that's not tried over and over.
    let broken = std::env::temp_dir().join(format!("fsc-broken-ears-{}", std::process::id())).join("other");
    std::fs::create_dir_all(&broken).unwrap();
    for f in models::Ear::ALL.into_iter().flat_map(|e| [e.files(&broken, true), e.files(&broken, false)]).flatten() {
        std::fs::write(f.path, "{}").unwrap();
    }
    let all_broken = models::SpeechModels { parakeet: Some(broken.clone()), cohere: Some(broken.clone()), ..models.clone() };
    for language in ["en", "ja"] {
        let stt = load(&all_broken, language);
        assert!(stt.model.starts_with("ggml-") && stt.suits(language));
    }
    std::fs::remove_dir_all(broken.parent().unwrap()).unwrap();
    // One of them turned off changes nothing for the other.
    let stt = load(&models::SpeechModels { cohere: None, ..models.clone() }, "ja");
    assert!(stt.model.starts_with("ggml-") && stt.suits("ja") && stt.suits("el") && !stt.suits("en"));
    // With nothing but whisper there, nothing changes with the language.
    let stt = load(&models::SpeechModels { parakeet: None, cohere: None, ..models }, "ja");
    assert!(stt.suits("en"));
}

/// Whisper goes on hearing while the one that was downloaded for the language
/// loads beside it, and then that one hears.
#[test]
#[ignore = "needs the models"]
#[cfg(unix)]
fn what_was_downloaded_takes_whispers_place() {
    takes_whispers_place(false);
}

/// The same on the graphics.
#[test]
#[ignore = "needs the models and a fast GPU"]
#[cfg(all(unix, feature = "voice-gpu"))]
fn what_was_downloaded_takes_whispers_place_on_the_graphics() {
    takes_whispers_place(true);
}

#[cfg(unix)]
fn takes_whispers_place(gpu: bool) {
    let cfg = VoiceConfig { gpu, ..Default::default() };
    let there = models::speech_models(&cfg);
    let tmp = std::env::temp_dir().join(format!("fsc-better-{gpu}-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let dir = tmp.join("parakeet-ultra");
    let models = models::SpeechModels { parakeet: Some(dir.clone()), cohere: None, ..there.clone() };
    let speeds = tmp.join("speeds.json");
    let stt = Arc::new(Stt::load_knowing(&models, "en", gpu, &cfg.wake_phrase, Some(&speeds)).unwrap());
    let wants = stt.wants.clone().unwrap();
    assert_eq!(stt.on_gpu(), gpu);
    assert!(stt.model.starts_with("ggml-") && wants.starts_with(&dir) && stt.still_wants("en") == Some(wants.clone()));
    assert!(!stt.has_better("en"));
    // It comes.
    std::os::unix::fs::symlink(there.parakeet.unwrap(), &dir).unwrap();
    stt.has_come(&wants);
    assert!(stt.has_better("en") && !stt.has_better("tr") && stt.still_wants("en").is_none());
    let knew = std::fs::read(&speeds).ok();
    let (now, m, file) = (stt.clone(), models.clone(), speeds.clone());
    let better = Later::spawn("fsc-better", move || now.better(&m, "en", gpu, "custard fish", Some(&file))).unwrap();
    let mut e = Engine::new(cfg, |_| {});
    (e.stt, e.language, e.better) = (Some(stt.clone()), "en".into(), Some(better));
    let mut heard = 0;
    while e.better.is_some() {
        assert!(!e.being_analyzed() && e.stt.as_ref().unwrap().model.starts_with("ggml-"));
        stt.transcribe(&[0.0; 16_000]).unwrap();
        heard += 1;
        e.step_fetched();
    }
    let new = e.stt.clone().unwrap();
    assert_eq!((new.model.as_str(), new.has_better("en"), new.wants.is_none()), ("parakeet-ultra", false, true));
    assert_eq!(new.on_gpu(), gpu);
    new.transcribe(&[0.0; 16_000]).unwrap();
    assert!(heard > 0);
    // How quick they were beside each other says nothing for later starts.
    assert_eq!(std::fs::read(&speeds).ok(), knew);
    // The language was changed meanwhile, to one it doesn't know.
    let late = stt.better(&models, "en", gpu, "custard fish", Some(&speeds));
    (e.stt, e.language, e.better) = (Some(stt.clone()), "tr".into(), Some(Later::ready(late)));
    e.step_fetched();
    assert!(Arc::ptr_eq(e.stt.as_ref().unwrap(), &stt) && e.better.is_none());
    e.language = "en".into();
    // One that won't run changes nothing.
    std::fs::remove_file(&dir).unwrap();
    std::fs::create_dir_all(&dir).unwrap();
    for f in models::Ear::Parakeet.files(&dir, gpu) {
        std::fs::write(f.path, "{}").unwrap();
    }
    let failed = stt.better(&models, "en", gpu, "custard fish", Some(&speeds));
    e.stt = Some(stt.clone());
    e.better = Some(Later::ready(failed));
    e.step_fetched();
    assert!(Arc::ptr_eq(e.stt.as_ref().unwrap(), &stt) && e.better.is_none());
    std::fs::remove_dir_all(&tmp).unwrap();
}

/// With a fast GPU too, but for the languages whisper hears better there.
#[test]
#[ignore = "needs the models and a fast GPU"]
fn a_fast_gpu_has_whisper_for_some_languages() {
    let cfg = VoiceConfig::default();
    let models = models::speech_models(&cfg);
    let load = |language| Stt::load(&models, language, true, &cfg.wake_phrase).unwrap();
    let stt = load("en");
    assert_eq!((stt.model.as_str(), &stt.wants, stt.on_gpu()), ("parakeet-ultra", &None, cfg!(feature = "voice-gpu")));
    assert!(stt.suits("de") && !stt.suits("sv") && !stt.suits("ja"));
    drop(stt);
    let stt = load("ko");
    assert_eq!((stt.model.as_str(), &stt.wants, stt.on_gpu()), ("cohere-nano", &None, cfg!(feature = "voice-gpu")));
    assert!(stt.suits("el") && !stt.suits("sv") && !stt.suits("en"));
    drop(stt);
    let stt = load("sv");
    assert!(stt.model.starts_with("ggml-") && stt.on_gpu() && stt.wants.is_none());
    assert!(stt.suits("da") && stt.suits("tr") && !stt.suits("ja") && !stt.suits("en"));
    // Not downloaded yet: whisper, and it says what to get.
    let nowhere = models::SpeechModels { parakeet: Some("/nowhere/parakeet-ultra".into()), cohere: Some("/nowhere/cohere-nano".into()), ..models.clone() };
    for (language, encoder) in [("en", if cfg!(feature = "voice-gpu") { "parakeet-ultra/encoder-gpu.onnx" } else { "parakeet-ultra/encoder.onnx" }), ("zh", "cohere-nano/encoder.onnx")] {
        let stt = Stt::load(&nowhere, language, true, &cfg.wake_phrase).unwrap();
        assert!(stt.model.starts_with("ggml-") && stt.suits(language));
        assert_eq!(stt.wants.as_deref(), Some(std::path::Path::new("/nowhere").join(encoder).as_path()));
    }
}

/// The voice and Parakeet share the graphics: neither may spoil the other's work.
#[test]
#[ignore = "needs the models"]
fn it_hears_while_it_speaks() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let cfg = VoiceConfig::default();
    let stt = Stt::load(&models::speech_models(&cfg), "en", true, &cfg.wake_phrase).unwrap();
    let mut tts = Tts::load(test_env(), "en-NewYorkMan-supertonic", 1.0, true).unwrap();
    println!("hears on the {}, speaks on {:?}", if stt.on_gpu() { "graphics" } else { "CPU" }, tts.on());
    let mut pcm = Vec::new();
    io::Resampler::new(supertonic::SAMPLE_RATE, MIC_RATE).push(&tts.synth("What is the weather like in London today?").unwrap(), &mut pcm);
    let hear = || stt.hear(Listen::Said, &pcm, &AtomicBool::new(false)).unwrap();
    let alone = hear();
    assert!(alone.contains("weather like in London"), "{alone:?}");
    let done = AtomicBool::new(false);
    std::thread::scope(|s| {
        s.spawn(|| {
            for i in 0..60 {
                assert!(!tts.synth(&format!("This is sentence number {i}, said while something else is heard.")).unwrap().is_empty());
            }
            done.store(true, Ordering::SeqCst);
        });
        let (mut times, mut slowest) = (0, Duration::ZERO);
        while !done.load(Ordering::SeqCst) {
            let t = Instant::now();
            assert_eq!(hear(), alone);
            (times, slowest) = (times + 1, slowest.max(t.elapsed()));
        }
        println!("heard {times} times meanwhile, at most {slowest:.2?} each");
        assert!(times > 5);
    });
}

/// Supertonic says what FSC itself says, in each of its languages; whisper,
/// set to that language, must hear it back. Downloads it (400 MB) if need be.
/// `FSC_TEST_LANGS=en,de` for some of them, `FSC_TEST_STYLES=F1,M1` for which
/// voices, `FSC_TEST_WAV=folder` to keep what they said, `FSC_TEST_SAY=file`
/// for lines of your own ("en Hello."), and `FSC_TEST_MODEL=small-q8_0` for how
/// a PC without a fast GPU hears them.
/// `cargo test -p fsc-audio --release -- --ignored --nocapture supertonic_round_trip`
#[test]
#[ignore]
fn supertonic_round_trip() {
    use fsc_core::lang::{self, AskKind::*};
    let env = test_env();
    let set = |name: &str| std::env::var(name).ok();
    let list = |name: &str, usual: &str| set(name).unwrap_or(usual.into()).split(',').map(str::to_string).collect::<Vec<_>>();
    let base = test_cfg();
    let only = models::SpeechModels { main: models::whisper_path(&base), wake: None, cpu: None, slow: None, parakeet: None, cohere: None };
    let stt = Stt::load(&only, "en", base.gpu, &base.wake_phrase).unwrap();
    for m in models::voice_files("en-F1-supertonic").iter().filter(|m| !m.path.exists()) {
        models::download(m, |_, _| {}).unwrap();
    }
    assert!(models::voice_ready("en-F1-supertonic"));
    let letters = |t: &str| lang::lower(t).chars().filter(|c| c.is_alphanumeric()).collect::<Vec<_>>();
    // Letters to add, drop or change to make one the other.
    let apart = |a: &[char], b: &[char]| {
        let mut row: Vec<usize> = (0..=b.len()).collect();
        for (i, x) in a.iter().enumerate() {
            let mut corner = std::mem::replace(&mut row[0], i + 1);
            for (j, y) in b.iter().enumerate() {
                let least = (corner + (x != y) as usize).min(row[j] + 1).min(row[j + 1] + 1);
                corner = std::mem::replace(&mut row[j + 1], least);
            }
        }
        row[b.len()]
    };
    let own = set("FSC_TEST_SAY").map(|f| std::fs::read_to_string(f).unwrap());
    let langs = list("FSC_TEST_LANGS", "ar,bg,cs,da,de,el,en,es,et,fi,fr,hi,hr,hu,id,it,ja,ko,lt,lv,nl,pl,pt,ro,ru,sk,sl,sv,tr,uk,vi");
    let (mut wrong, mut all) = (0, 0);
    for l in lang::LANGUAGES.iter().filter(|l| langs.iter().any(|c| c == l.code)) {
        stt.set_language(l.code);
        let lines: Vec<String> = match &own {
            Some(own) => own.lines().filter_map(|line| Some(line.strip_prefix(l.code)?.strip_prefix(' ')?.to_string())).collect(),
            None => {
                let ask = [Command, Edit, Write, Delete, Move, Read, WebSearch, OpenPage, SearchFiles, Think].map(|k| l.question(k, ""));
                ask.into_iter().chain([l.phrases.sample, l.phrases.code_on_screen, l.phrases.sorry].map(str::to_string)).collect()
            }
        };
        for style in list("FSC_TEST_STYLES", "F1,M1") {
            let mut tts = Tts::load(env, &format!("{}-{style}-supertonic", l.code), 1.0, true).unwrap();
            let (mut bad, mut count) = (0, 0);
            for (i, line) in lines.iter().enumerate() {
                let pcm = tts.synth(line).unwrap();
                if let Some(dir) = set("FSC_TEST_WAV") {
                    save_wav(&std::path::Path::new(&dir).join(format!("{}-{style}-{i}.wav", l.code)), &pcm, supertonic::SAMPLE_RATE);
                }
                let mut audio = vec![0.0; PREROLL];
                io::Resampler::new(supertonic::SAMPLE_RATE, MIC_RATE).push(&pcm, &mut audio);
                audio.extend(vec![0.0; MIC_RATE as usize / 2]);
                let heard = stt.transcribe(&audio).unwrap();
                let (said, got) = (letters(line), letters(&heard));
                let n = apart(&said, &got);
                if own.is_some() || n * 10 > said.len() {
                    eprintln!("  {} {style} {line:?} was heard as {heard:?}", l.code);
                }
                bad += n;
                count += said.len();
            }
            eprintln!("{} {style}: {:.1}% of letters wrong, made {:.1} times as fast as it's said", l.code, 100.0 * bad as f32 / count.max(1) as f32, tts.speed());
            wrong += bad;
            all += count;
        }
    }
    let share = 100.0 * wrong as f32 / all.max(1) as f32;
    eprintln!("all: {share:.1}% of {all} letters wrong");
    assert!(own.is_some() || share < 5.0);
}

/// "Custard fish" as a speaker of each language says it, and whether that
/// wakes it. `FSC_TEST_LANGS`, `FSC_TEST_STYLES` and `FSC_TEST_MODEL` as above.
/// `cargo test -p fsc-audio --release -- --ignored --nocapture phrase_in_other_languages`
#[test]
#[ignore]
fn phrase_in_other_languages() {
    let list = |name: &str, usual: &str| std::env::var(name).unwrap_or(usual.into()).split(',').map(str::to_string).collect::<Vec<_>>();
    let cfg = test_cfg();
    let only = models::SpeechModels { main: models::whisper_path(&cfg), wake: None, cpu: None, slow: None, parakeet: None, cohere: None };
    let stt = Stt::load(&only, "en", cfg.gpu, &cfg.wake_phrase).unwrap();
    let said = [
        ("ru", "Кастард фиш", "какая завтра погода в Москве?"),
        ("uk", "Кастард фіш", "яка завтра погода у Києві?"),
        ("bg", "Къстърд фиш", "какво ще е времето утре в София?"),
        ("el", "Custard fish", "τι καιρό θα κάνει αύριο στην Αθήνα;"),
        ("hi", "कस्टर्ड फिश", "कल दिल्ली में मौसम कैसा रहेगा?"),
        ("ko", "커스터드 피시", "내일 서울 날씨 어때?"),
        ("ja", "カスタードフィッシュ", "明日の東京の天気は？"),
        ("ar", "كاسترد فيش", "كيف الطقس غدا في القاهرة؟"),
        ("tr", "Custard fish", "yarın hava nasıl olacak?"),
        ("vi", "Custard fish", "ngày mai thời tiết thế nào?"),
        ("de", "Custard fish", "wie wird das Wetter morgen?"),
        ("fr", "Custard fish", "quel temps fera-t-il demain ?"),
        ("es", "Custard fish", "¿qué tiempo hará mañana?"),
        ("pl", "Custard fish", "jaka będzie jutro pogoda?"),
    ];
    let codes = said.map(|(l, ..)| l).join(",");
    for (l, phrase, then) in said.iter().filter(|(l, ..)| list("FSC_TEST_LANGS", &codes).iter().any(|c| c == l)) {
        stt.set_language(l);
        let (mut woke, mut all) = (0, 0);
        for style in list("FSC_TEST_STYLES", "F1,F3,F5,M1,M3,M5") {
            let mut tts = Tts::load(test_env(), &format!("{l}-{style}-supertonic"), 1.0, true).unwrap();
            let mut audio = vec![0.0; PREROLL];
            io::Resampler::new(supertonic::SAMPLE_RATE, MIC_RATE).push(&tts.synth(&format!("{phrase}, {then}")).unwrap(), &mut audio);
            audio.extend(vec![0.0; MIC_RATE as usize / 2]);
            let heard = stt.transcribe(&audio).unwrap();
            let hit = wake::match_wake_after(&heard, &cfg.wake_phrase, wake::Lead::Fillers, l).is_some();
            if !hit {
                eprintln!("  {l} {style}: {heard:?}");
            }
            woke += usize::from(hit);
            all += 1;
        }
        eprintln!("{l}: woke {woke} of {all}");
    }
}

/// 16-bit mono.
fn save_wav(path: &std::path::Path, pcm: &[f32], rate: u32) {
    let size = pcm.len() as u32 * 2;
    let mut out = Vec::with_capacity(44 + size as usize);
    out.extend(b"RIFF");
    out.extend((36 + size).to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(16u32.to_le_bytes());
    out.extend([1u16, 1].map(u16::to_le_bytes).concat());
    out.extend([rate, rate * 2].map(u32::to_le_bytes).concat());
    out.extend([2u16, 16].map(u16::to_le_bytes).concat());
    out.extend(b"data");
    out.extend(size.to_le_bytes());
    out.extend(pcm.iter().flat_map(|s| ((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes()));
    std::fs::write(path, out).unwrap();
}

/// Each language's voice says a few things; whisper, set to that
/// language, must hear them back, and the answers must read right. Then
/// the English wake phrase with a German question. Downloads the voices.
/// `cargo test -p fsc-audio --release -- --ignored --nocapture languages_`
#[test]
#[ignore]
fn languages_round_trip() {
    use fsc_core::lang;
    use fsc_core::permission::{Answer, parse_answer};
    let env = test_env();
    let base = VoiceConfig::default();
    let only = models::SpeechModels { main: models::whisper_path(&base), wake: None, cpu: None, slow: None, parakeet: None, cohere: None };
    let stt = Arc::new(Stt::load(&only, "en", base.gpu, &base.wake_phrase).unwrap());
    let fetch = |voice: &str| {
        for m in models::voice_files(voice) {
            if !m.path.exists() {
                models::download(&m, |_, _| {}).unwrap_or_else(|e| panic!("{voice}: {e:#}"));
            }
        }
    };
    let say = |tts: &mut Tts, text: &str| {
        let pcm = tts.synth(text).unwrap();
        let mut rs = io::Resampler::new(supertonic::SAMPLE_RATE, MIC_RATE);
        let mut out = Vec::new();
        rs.push(&pcm, &mut out);
        out
    };
    let only: Option<String> = std::env::var("FSC_TEST_LANGS").ok();
    let mut failures: Vec<String> = Vec::new();
    for l in &lang::LANGUAGES {
        if only.as_ref().is_some_and(|o| !o.split(',').any(|c| c == l.code)) {
            continue;
        }
        let Some(voice) = fsc_core::voices::usual(l.code) else { continue };
        fetch(voice);
        let mut tts = Tts::load(env, voice, 1.0, true).unwrap();
        stt.set_language(l.code);
        let heard = |tts: &mut Tts, text: &str| stt.transcribe(&say(tts, text)).unwrap();
        let sample = heard(&mut tts, l.phrases.sample);
        let yes = heard(&mut tts, &format!("{}.", l.answers.consent[0]));
        let always = heard(&mut tts, &format!("{}, {}.", l.answers.consent[0], l.answers.always.last().unwrap()));
        let no = heard(&mut tts, &format!("{}.", l.answers.deny[0]));
        let q = heard(&mut tts, &l.question(lang::AskKind::Command, ""));
        eprintln!("{} {voice}\n  sample {sample:?}\n  yes {yes:?} always {always:?} no {no:?}\n  question {q:?}", l.code);
        if l.code == "de" {
            let said = "Ich möchte nicht, dass euch das Mädchen auslacht.";
            let got = heard(&mut tts, said).to_lowercase();
            if !got.contains("ich möchte nicht") || !got.contains("mädchen") {
                failures.push(format!("de: {said:?} was heard as {got:?}"));
            }
        }
        // One synthetic word is a harsh test (each take differs, and
        // whisper invents things for very short clips), so a miss is
        // reported, not failed: the question is asked again in real use.
        for (what, text, want) in [("yes", &yes, Answer::Once), ("always", &always, Answer::Always), ("no", &no, Answer::Deny)] {
            let got = parse_answer(text, l);
            if got != Some(want) {
                eprintln!("  WEAK {what}: heard {text:?} -> {got:?}");
            }
        }
    }
    // The English wake phrase, then German, heard as German.
    if only.as_ref().is_none_or(|o| o.contains("wake")) {
        fetch("de-M5-supertonic");
        let mut english = Tts::load(env, "en-M5-supertonic", 1.0, true).unwrap();
        let mut german = Tts::load(env, "de-M5-supertonic", 1.0, true).unwrap();
        stt.set_language("de");
        let mut cfg = base.clone();
        cfg.language = "de".into();
        let mut audio = say(&mut english, "Custard fish,");
        audio.extend(say(&mut german, "wie spät ist es?"));
        audio.extend(vec![0.0f32; MIC_RATE as usize * 2]);
        let mut vad = Vad::load(env, &models::vad_path()).unwrap();
        let mut det = WakeDetector::default();
        let mut hit = None;
        for c in audio.chunks(MIC_RATE as usize / 50) {
            tick();
            if let Some(h) = detect_wake(&mut det, c, &mut vad, &stt, &cfg, cfg.ignore_quieter_by, None) {
                hit = Some(h);
                break;
            }
        }
        let t = Instant::now();
        while hit.is_none() && t.elapsed() < Duration::from_secs(20) && !det.jobs.is_empty() {
            tick();
            hit = det.poll(&cfg.wake_phrase, "de");
        }
        eprintln!("wake (de): {hit:?}");
        if hit.is_none() {
            failures.push("the English wake phrase wasn't heard with language de".into());
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// The CPU's models going through only the part of whisper's window the
/// speech needs (`stt::window`) hear as well as with all of it: words
/// wrong against what was said, and nothing said twice. Downloads the
/// voices and models. `FSC_CPU_CODE=<packaging/cpu-code's output> cargo
/// test -p fsc-audio --release -- --ignored --nocapture short_window`
#[test]
#[ignore]
fn short_window_hears_as_well() {
    use fsc_core::lang;
    let env = test_env();
    let words = |s: &str| -> Vec<String> {
        s.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(String::from).collect()
    };
    // Words added, missing or changed.
    let wrong = |said: &[String], heard: &[String]| {
        let mut row: Vec<usize> = (0..=heard.len()).collect();
        for (i, a) in said.iter().enumerate() {
            let mut last = std::mem::replace(&mut row[0], i + 1);
            for (j, b) in heard.iter().enumerate() {
                let next = (last + (a != b) as usize).min(row[j] + 1).min(row[j + 1] + 1);
                last = std::mem::replace(&mut row[j + 1], next);
            }
        }
        row[heard.len()]
    };
    let fetch = |m: &models::ModelFile| {
        if !m.path.exists() {
            models::download(m, |_, _| {}).unwrap_or_else(|e| panic!("{}: {e:#}", m.label));
        }
    };
    const ENGLISH: &[&str] = &[
        "Yes.",
        "No, don't.",
        "Stop.",
        "What time is it?",
        "Set a timer for ten minutes.",
        "Remind me to call my mother at six tomorrow evening.",
        "What's the difference between a fish finger and a fish stick?",
        "Open my email, find the one from the landlord, and tell me what it says about the parking space.",
        "I was thinking about the holiday, and I can't decide between the coast and the mountains. Which would be cheaper in March, \
         and is there a train that goes most of the way, so that we don't need to hire a car?",
    ];
    let windows = [None, Some(stt::LEAST_WINDOW), Some(640), Some(768), Some(1024)];
    let mut totals = Vec::new();
    for model in ["small-q8_0", "base-q8_0"] {
        let cfg = VoiceConfig { whisper_model: model.into(), wake_model: "".into(), cpu_model: "".into(), slow_cpu_model: "".into(), ..Default::default() };
        models::required(&cfg).iter().for_each(fetch);
        let mut stt = Stt::load(&models::speech_models(&cfg), "en", false, &cfg.wake_phrase).unwrap();
        // Of clips under two seconds, and of the rest.
        let (mut errors, mut count, mut time) = ([[0usize; 2]; 5], [0usize; 2], [0f32; 5]);
        for code in ["en", "de", "fr", "es"] {
            let l = lang::LANGUAGES.iter().find(|l| l.code == code).unwrap();
            let voice = fsc_core::voices::usual(code).unwrap();
            models::voice_files(voice).iter().for_each(fetch);
            let mut tts = Tts::load(env, voice, 1.0, true).unwrap();
            stt.set_language(code);
            let mut lines = vec![l.phrases.sample.to_string(), l.question(lang::AskKind::Command, "")];
            lines.push(format!("{}, {}.", l.answers.consent[0], l.answers.always.last().unwrap()));
            if code == "en" {
                lines.extend(ENGLISH.iter().map(|s| s.to_string()));
            }
            for line in &lines {
                let pcm = tts.synth(line).unwrap();
                let mut rs = io::Resampler::new(supertonic::SAMPLE_RATE, MIC_RATE);
                // With the moment before and the pause after, as the mic has it.
                let mut audio = vec![0.0; PREROLL];
                rs.push(&pcm, &mut audio);
                audio.extend(vec![0.0; MIC_RATE as usize / 2]);
                let long = (pcm.len() > supertonic::SAMPLE_RATE as usize * 2) as usize;
                count[long] += words(line).len();
                for (i, least) in windows.into_iter().enumerate() {
                    stt.set_short_window(least);
                    let t = Instant::now();
                    let heard = stt.transcribe(&audio).unwrap();
                    time[i] += t.elapsed().as_secs_f32();
                    let n = wrong(&words(line), &words(&heard));
                    errors[i][long] += n;
                    if std::env::var_os("FSC_PROBE_ALL").is_some() && n > 0 {
                        eprintln!("  {model} {code} {least:?}: {line:?} -> {heard:?}");
                    }
                }
            }
        }
        for (i, least) in windows.iter().enumerate() {
            let [short, long] = errors[i];
            eprintln!("{model} {least:?}: wrong in short clips {short} of {}, in long ones {long} of {}, {:.1}s", count[0], count[1], time[i]);
        }
        totals.push((model, count, errors));
    }
    for (model, count, errors) in totals {
        let sum = |e: [usize; 2]| e[0] + e[1];
        let (all, short) = (sum(errors[0]), sum(errors[1]));
        assert!(short <= all + sum(count) / 50, "{model}: {short} words wrong with a short window, {all} with all of it");
    }
}

#[test]
fn talking_over_a_reply_is_read_right() {
    assert!(says_stop("Stop, stop.", "en"));
    assert!(says_stop("Hold on a second", "en"));
    assert!(says_stop("Nein.", "de"));
    assert!(!says_stop("Notably, yes", "en"));
    assert!(!says_stop("Okay.", "en"));
    assert!(just_a_nod("Mm-hm.", "en"));
    assert!(just_a_nod("M.M.H.M.", "en"));
    assert!(just_a_nod("Yeah, right.", "en"));
    assert!(!just_a_nod("Yeah, but what about Friday?", "en"));
    assert!(!just_a_nod("", "en"));
    let spoken = ["On Tuesday the plumber comes between two and four.", "So someone needs to be home."];
    assert!(sounds_like_ours("the plumber comes between two", &spoken, "en"));
    assert!(!sounds_like_ours("what about the plumber on Friday?", &spoken, "en"));
    assert!(!sounds_like_ours("plumber", &spoken, "en"));
    let spoken = ["May I edit report.docx?"];
    assert!(sounds_like_ours("edit report dot dock ex", &spoken, "en"));
    assert!(sounds_like_ours("May I edit report.docx?", &spoken, "en"));
    assert!(!sounds_like_ours("no, edit the other report", &spoken, "en"));
    let spoken = ["明日の東京は朝から晴れるでしょう。", "午後は風が強くなります。"];
    assert!(sounds_like_ours("明日の東京は朝から晴れるでしょう", &spoken, "ja"));
    assert!(sounds_like_ours("東京は朝から晴れる", &spoken, "ja"));
    assert!(!sounds_like_ours("明日の東京の気温は何度？", &spoken, "ja"));
    assert!(!sounds_like_ours("明後日の大阪はどうなりますか？", &spoken, "ja"));
    assert!(!sounds_like_ours("そうです", &spoken, "ja"));
    // There's a question in it, or only "stop".
    assert!(only_stop("Stop, stop, stop!", "en"));
    assert!(only_stop("No, wait.", "en"));
    assert!(only_stop("Oh, stop it.", "en"));
    assert!(!only_stop("Wait, what about Friday?", "en"));
    assert!(!only_stop("Okay.", "en"));
    // Chinese: no spaces, and 不 is in many words that aren't "no".
    assert!(says_stop("停！", "zh"));
    assert!(says_stop("别说了", "zh"));
    assert!(!says_stop("不错", "zh"));
    assert!(!says_stop("对不对？", "zh"));
    assert!(only_stop("停停停", "zh"));
    assert!(just_a_nod("对对对", "zh"));
    assert!(just_a_nod("不错。", "zh"));
    assert!(!just_a_nod("明天呢？", "zh"));
    assert!(word_count("明天呢？", "zh") >= BARGE_SHORT_WORDS);
}

/// Short words said over a reply: a "stop" must stop it, a nod mustn't.
/// As heard in `step_barge`, with the silence either side it has there.
/// `cargo test -p fsc-audio --release -- --ignored --nocapture short_words`
#[test]
#[ignore]
fn short_words_over_speech() {
    let cfg = test_cfg();
    let env = test_env();
    let stt = Arc::new(load_stt(&cfg));
    let stop = std::sync::atomic::AtomicBool::new(false);
    let (mut wrong, mut missed) = (Vec::new(), 0);
    for name in ["en-M1-supertonic", "en-F1-supertonic", "en-M5-supertonic", "en-F2-supertonic"] {
        let mut tts = match Tts::load(env, name, 1.0, true) {
            Ok(t) => t,
            Err(e) => {
                println!("{name}: {e:#}");
                continue;
            }
        };
        for (text, stops) in [
            ("Stop.", true), ("Stop!", true), ("Stop, stop.", true), ("Wait.", true), ("No.", true), ("Hold on.", true),
            ("Mm-hm.", false), ("Yeah.", false), ("Okay.", false), ("Right.", false), ("Uh-huh.", false), ("I see.", false),
        ] {
            let pcm = tts.synth(text).unwrap();
            let mut rs = io::Resampler::new(supertonic::SAMPLE_RATE, MIC_RATE);
            let mut audio = vec![0.0; PREROLL];
            rs.push(&pcm, &mut audio);
            audio.extend(std::iter::repeat_n(0.0, BARGE_ENDED));
            let said = stt.hear(Listen::Said, &audio, &stop).unwrap_or_default();
            let bare = stt.hear(Listen::Unprompted, &audio, &stop).unwrap_or_default();
            let (got, nod) = (says_stop(&said, "en"), just_a_nod(&said, "en"));
            println!("{name:22} {text:12} said {said:24?} bare {bare:24?} stop: {got} nod: {nod}");
            // A missed "stop" is a nuisance (Esc stops it); a nod that
            // stops the reply is worse.
            if got && !stops {
                wrong.push(format!("{name} {text} -> {said:?}"));
            }
            missed += usize::from(stops && !got);
        }
    }
    println!("{missed} stops missed");
    // The small models write "Yeah." as "no." now and then, whatever the
    // prompt (2 in 280 nods, 2026-12-25); the usual one didn't once.
    let may = usize::from(models::is_small(&models::whisper_path(&cfg)));
    assert!(wrong.len() <= may, "nods taken for a stop: {wrong:#?}");
}

/// Short commands said over a reply, heard with the usual prompt and with
/// `Listen::Over`'s: how many are heard right, and whether nods or noise
/// come out as commands. Needs the voices:
/// `cargo test -p fsc-audio --release -- --ignored --nocapture commands_over`
#[test]
#[ignore]
fn commands_over_speech() {
    let cfg = test_cfg();
    let env = test_env();
    let stt = Arc::new(load_stt(&cfg));
    let stop = std::sync::atomic::AtomicBool::new(false);
    use commands::SpokenCommand as C;
    let words: &[(&str, Option<C>)] = &[
        ("Stop.", Some(C::Stop)), ("Wait.", Some(C::Pause)), ("Pause.", Some(C::Pause)), ("Hold on.", Some(C::Pause)),
        ("Go on.", Some(C::Resume)), ("Louder.", Some(C::Louder)), ("Quieter.", Some(C::Quieter)), ("Faster.", Some(C::Faster)),
        ("Slower.", Some(C::Slower)), ("Say that again.", Some(C::Repeat)), ("Goodbye.", Some(C::HangUp)),
        ("Mm-hm.", None), ("Yeah.", None), ("Okay.", None), ("Right.", None), ("I see.", None), ("Uh-huh.", None),
    ];
    let mut score = [(0, 0); 2]; // (right, false commands) for each prompt
    let mut seed = 1u32;
    let mut noise = |len: usize, level: f32| -> Vec<f32> {
        (0..len)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                (seed as f32 / u32::MAX as f32 - 0.5) * level
            })
            .collect()
    };
    let bursts: Vec<(String, Vec<f32>)> =
        [0.02, 0.1, 0.3].iter().map(|l| (format!("noise {l}"), noise(MIC_RATE as usize * 4 / 10, *l))).collect();
    for name in ["en-M1-supertonic", "en-F1-supertonic", "en-M5-supertonic", "en-F2-supertonic"] {
        let Ok(mut tts) = Tts::load(env, name, 1.0, true) else { continue };
        let mut cases: Vec<(String, Option<C>, Vec<f32>)> = Vec::new();
        for (text, c) in words {
            let pcm = tts.synth(text).unwrap();
            let mut rs = io::Resampler::new(supertonic::SAMPLE_RATE, MIC_RATE);
            let mut audio = vec![0.0; PREROLL];
            rs.push(&pcm, &mut audio);
            cases.push((text.to_string(), *c, audio));
        }
        if name == "en-M1-supertonic" {
            cases.extend(bursts.iter().map(|(t, a)| (t.clone(), None, [vec![0.0; PREROLL], a.clone()].concat())));
        }
        for (text, want, mut audio) in cases {
            audio.extend(std::iter::repeat_n(0.0, BARGE_ENDED));
            let mut line = format!("{name:22} {text:16}");
            for (i, how) in [Listen::Said, Listen::Over].into_iter().enumerate() {
                let said = stt.hear(how, &audio, &stop).unwrap_or_default();
                let got = commands::heard(&said, "en");
                score[i].0 += usize::from(got == want);
                score[i].1 += usize::from(want.is_none() && got.is_some());
                line += &format!(" | {said:20?} {got:?}");
            }
            println!("{line}");
        }
    }
    println!("usual prompt: {} right, {} false commands", score[0].0, score[0].1);
    println!("over prompt:  {} right, {} false commands", score[1].0, score[1].1);
}

/// Only the user's voice wakes it, once it's learned: the New York man is the
/// user, learned from reading a passage; F5 and M2 (and he over F5 talking
/// 10 dB quieter) say the phrase too. Most of the voices are too alike for
/// this, more than people are: over eight sentences M1 is 0.38 to 0.49 like
/// M5, these two 0.20 at most like him. Needs the voices and the speaker model:
/// `cargo test -p fsc-audio --release -- --ignored --nocapture only_my_voice`
#[test]
#[ignore]
fn only_my_voice_wakes_it() {
    let _paced = pace_if_asked();
    let cfg = test_cfg();
    let env = test_env();
    let mut vad = Vad::load(env, &models::vad_path()).unwrap();
    let stt = Arc::new(load_stt(&cfg));
    let voice = |name: &str| Tts::load(env, name, 1.0, true).unwrap();
    let (mut user, mut woman, mut man) = (voice("en-NewYorkMan-supertonic"), voice("en-F5-supertonic"), voice("en-M2-supertonic"));
    let say = |tts: &mut Tts, text: &str| {
        let pcm = tts.synth(text).unwrap();
        let mut rs = io::Resampler::new(supertonic::SAMPLE_RATE, MIC_RATE);
        let mut out = Vec::new();
        rs.push(&pcm, &mut out);
        out
    };
    let passage = say(
        &mut user,
        "Every morning I make a cup of tea and look out of the window. Some days the garden is full of birds, and some \
         days it rains so hard that I can barely see the fence. I like to plan the day before anyone else is awake: what \
         to cook, who to call, and which jobs can wait until tomorrow. When the kettle clicks off, the house starts to \
         wake up too. On Sundays we walk down to the river and feed the ducks.",
    );
    let speaker = Arc::new(std::sync::Mutex::new(speaker::Speaker::load(env, &models::speaker_path()).unwrap()));
    let print = speaker::learn(&mut speaker.lock().unwrap(), &passage).unwrap();
    let known = Arc::new(speaker::Known { speaker, print });
    let silence = vec![0.0f32; MIC_RATE as usize * 2];
    let run = |vad: &mut Vad, audio: &[f32]| {
        vad.reset();
        let mut det = WakeDetector::default();
        let mut spotted = false;
        let t = Instant::now();
        for c in audio.chunks(MIC_RATE as usize / 50) {
            tick();
            let hit = detect_wake(&mut det, c, vad, &stt, &cfg, cfg.ignore_quieter_by, Some(known.clone()));
            spotted |= det.take_news().spotted;
            if hit.is_some() {
                return (hit, spotted);
            }
        }
        while t.elapsed() < Duration::from_secs(20) && !det.jobs.is_empty() {
            tick();
            let hit = det.poll(&cfg.wake_phrase, "en");
            spotted |= det.take_news().spotted;
            if hit.is_some() {
                return (hit, spotted);
            }
        }
        (None, spotted)
    };
    let phrase = "Custard fish, what time is it?";
    for (who, tts) in [("the woman", &mut woman), ("the man", &mut man)] {
        let mut a = say(tts, phrase);
        eprintln!("{who}: {:.2} like the user's", known.like(&a).unwrap());
        a.extend(&silence);
        let (hit, spotted) = run(&mut vad, &a);
        assert!(hit.is_none() && !spotted, "{who} woke it: {hit:?}, spotted {spotted}");
    }
    let mut a = say(&mut user, phrase);
    eprintln!("the user: {:.2}", known.like(&a).unwrap());
    a.extend(&silence);
    let (hit, spotted) = run(&mut vad, &a);
    assert!(hit.is_some() && spotted, "the user didn't wake it");
    // Over someone else talking, 10 dB quieter.
    let talk = say(&mut woman, "and then we walked all the way down to the harbour to look at the boats, and the weather was lovely all day long");
    let mut b = say(&mut user, phrase);
    let p = |x: &[f32]| x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let gain = (p(&b) / p(&talk) / 10.0).sqrt();
    b.iter_mut().zip(talk.iter().cycle()).for_each(|(x, t)| *x += t * gain);
    eprintln!("the user over talk: {:.2}", known.like(&b).unwrap());
    b.extend(&silence);
    assert!(run(&mut vad, &b).0.is_some(), "the user over talk didn't wake it");
}

/// Speech from a voice through the wake detector, as the mic would deliver
/// it. Needs the models: `cargo test -p fsc-audio --release -- --ignored wake_`.
#[test]
#[ignore]
fn wake_detector_end_to_end() {
    let _paced = pace_if_asked();
    let cfg = test_cfg();
    let env = test_env();
    let mut vad = Vad::load(env, &models::vad_path()).unwrap();
    let voice = std::env::var("FSC_TEST_VOICE").unwrap_or_else(|_| cfg.voice());
    let mut tts = Tts::load(env, &voice, 1.0, true).unwrap();
    let stt = Arc::new(load_stt(&cfg));
    let say = |tts: &mut Tts, text: &str| {
        let pcm = tts.synth(text).unwrap();
        let mut rs = io::Resampler::new(supertonic::SAMPLE_RATE, MIC_RATE);
        let mut out = Vec::new();
        rs.push(&pcm, &mut out);
        out
    };
    let silence = vec![0.0f32; MIC_RATE as usize * 2];
    let run = |vad: &mut Vad, audio: &[f32]| {
        vad.reset();
        let mut det = WakeDetector::default();
        let t = Instant::now();
        // In real time, as a mic delivers it, so transcriptions keep pace.
        let news = |det: &mut WakeDetector| {
            let into = det.speech_so_far();
            let n = det.take_news();
            if n != WakeNews::default() {
                eprintln!("  {:.2}s {n:?}", t.elapsed().as_secs_f32());
            }
            // The log's "spotted … into the speech": the phrase and a little
            // after it, not the quiet before. Over other talk, nothing: when
            // the phrase began isn't known.
            if n.spotted
                && let Some(into) = into
            {
                eprintln!("  spotted {into:.2}s into the speech");
                assert!((0.6..3.5).contains(&into), "spotted {into:.2}s into the speech");
            }
        };
        for c in audio.chunks(MIC_RATE as usize / 50) {
            tick();
            let hit = detect_wake(&mut det, c, vad, &stt, &cfg, cfg.ignore_quieter_by, None);
            news(&mut det);
            if hit.is_some() {
                eprintln!("  {:.2}s wake", t.elapsed().as_secs_f32());
                return hit;
            }
        }
        // Let the last transcriptions finish.
        while t.elapsed() < Duration::from_secs(20) && !det.jobs.is_empty() {
            tick();
            let hit = det.poll(&cfg.wake_phrase, "en");
            news(&mut det);
            if hit.is_some() {
                eprintln!("  {:.2}s wake", t.elapsed().as_secs_f32());
                return hit;
            }
        }
        None
    };

    // A plain wake-up with a command.
    let mut a = say(&mut tts, "Custard fish, what time is it?");
    a.extend(&silence);
    let hit = run(&mut vad, &a).expect("plain wake");
    eprintln!("plain: {hit:?}");

    // The phrase said over other speech that never pauses (#7) and after
    // more than the early check's worth of it (#6).
    let mut b = say(
        &mut tts,
        "and then we walked all the way down to the harbour to look at the boats, and the weather was lovely, \
         Custard fish, what time is it?",
    );
    b.extend(&silence);
    let hit = run(&mut vad, &b).expect("wake after continuous speech");
    eprintln!("continuous: {hit:?}");
    // On a slow PC, its whisper 2 s behind, with talk carrying on after
    // the question (a TV): speech that's turned down late mustn't take
    // the phrase after it along.
    if paced().is_some() {
        later::pace(Some(|name| if name == "fsc-turn" { 5 } else { 60 }));
        let mut d = say(
            &mut tts,
            "and then we walked all the way down to the harbour to look at the boats, and the weather was lovely, \
             Custard fish, what time is it? and after that we went back home and had tea with the neighbours \
             and talked about the garden for a while.",
        );
        d.extend(&silence);
        let hit = run(&mut vad, &d).expect("wake amid continuous speech, on a slow PC");
        eprintln!("continuous, slow PC: {hit:?}");
        later::pace(paced());
    }

    // A slow start: the early check lands partway into the phrase (#6).
    let mut h = say(&mut tts, "Hey, um... so... hmm, okay.");
    h.extend(say(&mut tts, "Custard fish, what time is it?"));
    h.extend(&silence);
    let hit = run(&mut vad, &h).expect("wake after a hesitation");
    eprintln!("hesitation: {hit:?}");

    // No phrase: nothing.
    let mut c = say(&mut tts, "and then we walked all the way down to the harbour to look at the boats.");
    c.extend(&silence);
    assert!(run(&mut vad, &c).is_none());
}

/// The same in languages Cohere and Parakeet hear: the phrase and a question
/// as their speakers say them, alone and amid other talk, then "stop", "yes"
/// and "no". `FSC_TEST_MODEL=parakeet` for the CPU, `usual` for the graphics;
/// `FSC_TEST_LANGS` as above:
/// `cargo test -p fsc-audio --release -- --ignored --nocapture other_languages_wake_it`
#[test]
#[ignore = "needs the models"]
fn other_languages_wake_it() {
    use fsc_core::permission::{Answer, parse_answer};
    let _paced = pace_if_asked();
    let mut vad = Vad::load(test_env(), &models::vad_path()).unwrap();
    let (mut missed, mut weak) = (Vec::new(), Vec::new());
    for (language, phrase, question, keeps, talk) in [
        ("ja", "カスタードフィッシュ", "明日の東京の天気は？", "天気", "昨日は友達と海まで歩いて、船を見てから家に帰りました。"),
        ("ko", "커스터드 피쉬", "내일 서울 날씨 어때?", "날씨", "어제는 친구와 바다까지 걸어가서 배를 보고 집에 돌아왔어요."),
        ("ar", "كاسترد فيش", "كيف الطقس غدا في القاهرة؟", "الطقس", "مشينا أمس إلى الميناء لنرى القوارب وكان الجو جميلا."),
        ("vi", "Custard fish", "ngày mai thời tiết thế nào?", "thời tiết", "Hôm qua chúng tôi đi bộ ra bến cảng để xem thuyền."),
        ("el", "Custard fish", "τι καιρό θα κάνει αύριο στην Αθήνα;", "καιρό", "Χθες περπατήσαμε μέχρι το λιμάνι για να δούμε τις βάρκες."),
        ("de", "Custard fish", "wie wird das Wetter morgen?", "Wetter", "Gestern sind wir zum Hafen gelaufen und haben uns die Boote angesehen."),
    ] {
        if std::env::var("FSC_TEST_LANGS").is_ok_and(|o| !o.split(',').any(|c| c == language)) {
            continue;
        }
        let cfg = VoiceConfig { language: language.into(), ..test_cfg() };
        let stt = Arc::new(load_stt(&cfg));
        println!("{language}: {} on the {}", stt.model, if stt.on_gpu() { "GPU" } else { "CPU" });
        assert!(!stt.wake_differs() || stt.model.starts_with("ggml-"));
        for style in ["F5", "M5"] {
            let mut tts = Tts::load(test_env(), &format!("{language}-{style}-supertonic"), 1.0, true).unwrap();
            let mut say = |text: &str| {
                let mut out = Vec::new();
                io::Resampler::new(supertonic::SAMPLE_RATE, MIC_RATE).push(&tts.synth(text).unwrap(), &mut out);
                out
            };
            for (how, text, wakes) in [("alone", format!("{phrase}, {question}"), true), ("amid talk", format!("{talk} {phrase}, {question}"), true), ("not said", talk.to_string(), false)] {
                let audio = [vec![0.0; PREROLL], say(&text), vec![0.0; MIC_RATE as usize * 2]].concat();
                vad.reset();
                let mut det = WakeDetector::default();
                let t = Instant::now();
                let mut hit = None;
                for c in audio.chunks(MIC_RATE as usize / 50) {
                    tick();
                    hit = hit.or_else(|| detect_wake(&mut det, c, &mut vad, &stt, &cfg, cfg.ignore_quieter_by, None));
                }
                while hit.is_none() && t.elapsed() < Duration::from_secs(30) && !det.jobs.is_empty() {
                    tick();
                    hit = det.poll(&cfg.wake_phrase, language);
                }
                println!("  {style} {how}: {hit:?}");
                if hit.is_some() != wakes || hit.is_some_and(|(_, asked)| !asked.contains(keeps)) {
                    missed.push(format!("{language} {style} {how}"));
                }
            }
            // One word from a voice that isn't a person is a harsh test, so a
            // few may go wrong.
            let l = fsc_core::lang::find(language).unwrap();
            let mut hear = |what, text: &str| {
                let audio = [vec![0.0; PREROLL], say(text), vec![0.0; BARGE_ENDED]].concat();
                stt.hear(what, &audio, &std::sync::atomic::AtomicBool::new(false)).unwrap()
            };
            let stop = fsc_core::commands::all(language).next().unwrap();
            let (stopped, yes, no) = (hear(Listen::Over, stop), hear(Listen::Said, l.answers.consent[0]), hear(Listen::Said, l.answers.deny[0]));
            println!("  {style} stop {stopped:?} yes {yes:?} no {no:?}");
            let right = [
                commands::heard(&stopped, language) == Some(commands::SpokenCommand::Stop),
                parse_answer(&yes, l) == Some(Answer::Once),
                parse_answer(&no, l) == Some(Answer::Deny),
            ];
            weak.extend(["stop", "yes", "no"].iter().zip(right).filter(|(_, ok)| !ok).map(|(what, _)| format!("{language} {style} {what}")));
        }
    }
    println!("missed {missed:?}\nshort words not understood {weak:?}");
    assert!(missed.len() <= 2 && weak.len() <= 6, "{missed:?} {weak:?}");
}

/// `FSC_TEST_PACED` set (as in CI): answers from the background come as on a
/// quick PC, exactly (the turn model 0.1 s, transcriptions 0.3 s), nothing
/// waits in real time, and the voices leave out their random noise (`tts`): the same
/// result every time, on any machine, however slow.
fn paced() -> Option<later::Pace> {
    std::env::var_os("FSC_TEST_PACED").is_some().then_some((|name: &str| if name == "fsc-turn" { 3 } else { 10 }) as later::Pace)
}

/// Paced for the rest of the test, if `paced` says so.
fn pace_if_asked() -> Unpace {
    later::pace(paced());
    Unpace
}

/// A step of real time (20 ms), unless paced.
fn tick() {
    if paced().is_none() {
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Back to threads, however the test ends.
struct Unpace;
impl Drop for Unpace {
    fn drop(&mut self) {
        later::pace(None);
    }
}

/// How many words whisper gets wrong in plain requests, with the usual
/// prompt and with others (`FSC_PROBE_PROMPTS`, `|` between; `{usual}` is
/// the usual one), counted on what's sent (`without_thinking`).
/// `FSC_TEST_MODEL=small-q8_0 FSC_TEST_PACED=1 cargo test -p fsc-audio --release -- --ignored --nocapture probe_prompt_words`
#[test]
#[ignore]
fn probe_prompt_words() {
    let cfg = test_cfg();
    let env = test_env();
    let stt = load_stt(&cfg);
    let voices = std::env::var("FSC_TEST_VOICES")
        .unwrap_or_else(|_| "en-M5-supertonic,en-M1-supertonic,en-F5-supertonic,en-F2-supertonic,en-F1-supertonic".into());
    let usual = stt::prompt_for("en", &cfg.wake_phrase);
    let mut prompts = vec![usual.clone()];
    if let Ok(more) = std::env::var("FSC_PROBE_PROMPTS") {
        prompts.extend(more.split('|').map(|p| p.replace("{usual}", &usual)));
    }
    let lines = [
        "Set a timer for ten minutes.",
        "What's the weather going to be like in Paris tomorrow?",
        "Remind me to call the dentist on Thursday afternoon.",
        "How many tablespoons are in a quarter cup?",
        "Turn off the lights in the living room.",
        "Can you summarise the last email from my manager?",
        "Open the project folder and run the tests again.",
        "Who won the football match last night?",
        "Add eggs, milk and bread to the shopping list.",
        "Explain how a heat pump works in simple terms.",
        "Play something relaxing by Brian Eno.",
        "What's twelve percent of three hundred and forty?",
    ];
    let words = |s: &str| -> Vec<String> {
        s.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(String::from).collect()
    };
    // Words added, missing or changed.
    let wrong = |said: &[String], heard: &[String]| {
        let mut row: Vec<usize> = (0..=heard.len()).collect();
        for (i, a) in said.iter().enumerate() {
            let mut next = vec![i + 1];
            for (j, b) in heard.iter().enumerate() {
                next.push((row[j] + usize::from(a != b)).min(row[j + 1] + 1).min(next[j] + 1));
            }
            row = next;
        }
        row[heard.len()]
    };
    let mut errors = vec![0; prompts.len()];
    // Whole requests whose words say more is coming: they'd wait longer.
    let mut unfinished = vec![0; prompts.len()];
    let mut total = 0;
    for voice in voices.split(',') {
        let mut tts = Tts::load(env, voice, 1.0, true).unwrap();
        for line in lines {
            let pcm = tts.synth(line).unwrap();
            let mut rs = io::Resampler::new(supertonic::SAMPLE_RATE, MIC_RATE);
            let mut audio = Vec::new();
            rs.push(&pcm, &mut audio);
            let said = words(line);
            total += said.len();
            let mut heard_all = Vec::new();
            for (i, prompt) in prompts.iter().enumerate() {
                let raw = stt.transcribe_wake_prompted(&audio, prompt).unwrap_or_default();
                let ends = fsc_core::turn_words::ending(&raw, "en");
                unfinished[i] += usize::from(ends == fsc_core::turn_words::Ending::Unfinished);
                let heard = fsc_core::turn_words::without_thinking(&raw, "en");
                let n = wrong(&said, &words(&heard));
                errors[i] += n;
                heard_all.push(format!("{n} {ends:?} {raw:?}"));
            }
            eprintln!("{voice:22} {}", heard_all.join(" | "));
        }
    }
    for (i, prompt) in prompts.iter().enumerate() {
        eprintln!("prompt {i} {prompt:?}: {} words wrong of {total}; {} of {} heard as unfinished", errors[i], unfinished[i], lines.len() * voices.split(',').count());
    }
}

/// Questions that trail off on a filler ("…like, um,") and the same ones
/// finished ("…like?"): does whisper keep the filler, so the words say more
/// is coming, and what does the end-of-turn model make of the pause? With
/// the usual prompt and with others (`FSC_PROBE_PROMPTS`, `|` between).
/// `FSC_TEST_MODEL=small-q8_0 FSC_TEST_PACED=1 cargo test -p fsc-audio --release -- --ignored --nocapture probe_trailing`
#[test]
#[ignore]
fn probe_trailing_fillers() {
    use fsc_core::turn_words::{Ending, ending};
    let cfg = test_cfg();
    let env = test_env();
    let stt = load_stt(&cfg);
    let mut model = turn::Turn::load(env).unwrap();
    let voices = std::env::var("FSC_TEST_VOICES")
        .unwrap_or_else(|_| "en-M5-supertonic,en-M1-supertonic,en-F5-supertonic,en-F2-supertonic,en-F1-supertonic".into());
    let usual = stt::prompt_for("en", &cfg.wake_phrase);
    let mut prompts = vec![usual.clone()];
    if let Ok(more) = std::env::var("FSC_PROBE_PROMPTS") {
        prompts.extend(more.split('|').map(|p| p.replace("{usual}", &usual)));
    }
    let questions = [
        "what's the weather going to be like",
        "can you turn on the kitchen lights",
        "how long should I boil an egg",
        "what time does the shop close",
        "remind me to call my mother",
        "tell me a joke about cats",
        "what's the capital of Australia",
        "play some music by the Beatles",
    ];
    let quiet = |s: f32| vec![0.0f32; (s * MIC_RATE as f32) as usize];
    // Per prompt: fillers kept, of so many; finished heard as finished.
    let mut kept = vec![0; prompts.len()];
    let mut finished = vec![0; prompts.len()];
    let mut wrong = vec![0; prompts.len()];
    let (mut trailing, mut done) = (0, 0);
    let (mut p_trailing, mut p_done) = (Vec::new(), Vec::new());
    for voice in voices.split(',') {
        let mut tts = Tts::load(env, voice, 1.0, true).unwrap();
        let mut say = |text: &str| {
            let pcm = tts.synth(text).unwrap();
            let mut rs = io::Resampler::new(supertonic::SAMPLE_RATE, MIC_RATE);
            let mut out = Vec::new();
            rs.push(&pcm, &mut out);
            let end = out.iter().rposition(|v| v.abs() > 0.01).map_or(0, |i| i + 1);
            out.truncate(end);
            out
        };
        for q in questions {
            for tail in [", um,", ", uh,", ", er,", ", hmm,", "?"] {
                let speech = say(&format!("Custard fish, {q}{tail}"));
                let at = |s: f32| [speech.clone(), quiet(s)].concat();
                let (p1, p2) = (model.done(&at(0.25)).unwrap(), model.done(&at(1.0)).unwrap());
                let is_done = tail == "?";
                if is_done {
                    done += 1;
                    p_done.push(p1);
                } else {
                    trailing += 1;
                    p_trailing.push(p1);
                }
                let mut heard = Vec::new();
                for (i, prompt) in prompts.iter().enumerate() {
                    let text = stt.transcribe_wake_prompted(&at(0.3), prompt).unwrap_or_default();
                    let after = wake::match_wake_after(&text, &cfg.wake_phrase, wake::Lead::Fillers, "en").unwrap_or(text.clone());
                    let e = ending(&after, "en");
                    match (is_done, e) {
                        (false, Ending::Unfinished) => kept[i] += 1,
                        (true, Ending::Finished) => finished[i] += 1,
                        (true, Ending::Unfinished) => wrong[i] += 1,
                        _ => {}
                    }
                    heard.push(format!("{e:?} {after:?}"));
                }
                eprintln!("{voice:22} {:44} p {p1:.2} {p2:.2} | {}", format!("{q}{tail}"), heard.join(" | "));
            }
        }
    }
    let share = |v: &[f32], f: fn(f32) -> bool| v.iter().filter(|&&p| f(p)).count();
    eprintln!("\nend-of-turn model at 0.25 s: trailing off, sure it's done (p >= 0.5): {} of {trailing}; finished, sure: {} of {done}",
        share(&p_trailing, |p| p >= 0.5), share(&p_done, |p| p >= 0.5));
    for t in [0.1f32, 0.2, 0.3] {
        let below = |v: &[f32]| v.iter().filter(|&&p| p < t).count();
        eprintln!("  p < {t}: trailing off {} of {trailing}, finished {} of {done}", below(&p_trailing), below(&p_done));
    }
    for (i, prompt) in prompts.iter().enumerate() {
        eprintln!("prompt {i} {prompt:?}: filler kept {} of {trailing}; finished heard so {} of {done}, as unfinished {}", kept[i], finished[i], wrong[i]);
    }
}

/// The end-of-turn model through the wake detector, in real time: how
/// soon a question ends after the voice stops, with and without it, and
/// that pauses mid-sentence aren't taken for the end. Needs the models:
/// `cargo test -p fsc-audio --release -- --ignored turn_ends`.
#[test]
#[ignore]
fn turn_ends_when_they_sound_done() {
    let cfg = test_cfg();
    let env = test_env();
    let mut vad = Vad::load(env, &models::vad_path()).unwrap();
    let stt = Arc::new(load_stt(&cfg));
    let model: turn::Shared = Arc::new(std::sync::Mutex::new(turn::Turn::load(env).unwrap()));
    let voices = std::env::var("FSC_TEST_VOICES").unwrap_or_else(|_| "en-M5-supertonic,en-M1-supertonic,en-F5-supertonic".into());
    let quiet = |s: f32| vec![0.0f32; (s * MIC_RATE as f32) as usize];
    // What it heard after the phrase, and how long after the voice stopped.
    // `late`: as on a slow PC, how many looks (one a 32 ms chunk) each
    // kind of answer from the background comes late, exactly; `None`: as
    // fast as this machine is, in real time.
    let run_late = |vad: &mut Vad, audio: &[f32], spoken: usize, turn: Option<turn::Shared>, late: Option<later::Pace>| -> (String, f32) {
        vad.reset();
        later::pace(late);
        let _unpace = Unpace;
        let mut det = WakeDetector { turn, ..WakeDetector::default() };
        let t = Instant::now();
        let mut finished = None;
        let mut fed = 0;
        for c in audio.chunks(MIC_RATE as usize / 50) {
            if late.is_none() {
                std::thread::sleep(Duration::from_millis(20));
            }
            fed += c.len();
            let hit = detect_wake(&mut det, c, vad, &stt, &cfg, cfg.ignore_quieter_by, None);
            if det.take_news().finishing && finished.is_none() {
                finished = Some(fed);
            }
            if let Some((_, rest)) = hit {
                let at = finished.unwrap_or(fed);
                return (rest, (at as f32 - spoken as f32) / MIC_RATE as f32);
            }
        }
        while t.elapsed() < Duration::from_secs(20) && !det.jobs.is_empty() {
            tick();
            if let Some((_, rest)) = det.poll(&cfg.wake_phrase, "en") {
                return (rest, (finished.unwrap_or(fed) as f32 - spoken as f32) / MIC_RATE as f32);
            }
        }
        (String::new(), f32::NAN)
    };
    let run = |vad: &mut Vad, audio: &[f32], spoken: usize, turn: Option<turn::Shared>| run_late(vad, audio, spoken, turn, paced());
    let (mut sooner, mut was) = (Vec::new(), Vec::new());
    for voice in voices.split(',') {
        let mut tts = Tts::load(env, voice, 1.0, true).unwrap();
        let say = |tts: &mut Tts, text: &str| {
            let pcm = tts.synth(text).unwrap();
            let mut rs = io::Resampler::new(supertonic::SAMPLE_RATE, MIC_RATE);
            let mut out = Vec::new();
            rs.push(&pcm, &mut out);
            // The voice's own quiet at the end isn't the user's pause.
            let end = out.iter().rposition(|v| v.abs() > 0.01).map_or(0, |i| i + 1);
            out.truncate(end);
            out
        };
        eprintln!("{voice}");
        for q in ["Custard fish, what time is it?", "Custard fish, how long should I boil an egg?"] {
            let mut a = say(&mut tts, q);
            let spoken = a.len();
            a.extend(quiet(3.0));
            let (with, t1) = run(&mut vad, &a, spoken, Some(model.clone()));
            let (without, t0) = run(&mut vad, &a, spoken, None);
            eprintln!("  {q:?}: ended {t1:.2}s after the voice ({t0:.2}s without): {with:?} / {without:?}");
            assert!(!with.trim().is_empty(), "{q}");
            sooner.push(t1);
            was.push(t0);
        }
        // A pause after a word that needs more: not the end.
        let mut a = say(&mut tts, "Custard fish, set a timer for");
        a.extend(quiet(1.2));
        a.extend(say(&mut tts, "ten minutes."));
        let spoken = a.len();
        a.extend(quiet(3.0));
        let (with, t1) = run(&mut vad, &a, spoken, Some(model.clone()));
        eprintln!("  timer for... ten minutes: {with:?} {t1:.2}s");
        assert!(with.to_lowercase().contains("ten") || with.contains("10"), "cut off: {with:?}");
        // Thinking longer than the usual pause.
        let mut a = say(&mut tts, "Custard fish, what's the weather going to be like, um,");
        a.extend(quiet(2.0));
        a.extend(say(&mut tts, "in Paris tomorrow?"));
        let spoken = a.len();
        a.extend(quiet(4.0));
        let (with, t1) = run(&mut vad, &a, spoken, Some(model.clone()));
        let (without, _) = run(&mut vad, &a, spoken, None);
        eprintln!("  weather, um... in Paris: {with:?} {t1:.2}s (without: {without:?})");
        // On slow PCs, exactly. The end-of-turn model is small: quick on
        // any CPU; whisper isn't. Transcriptions 1 s and 2 s late (with
        // the turn model 0.15 s), then everything 1 s late.
        // A small model (a PC without a fast GPU) can leave out the "um", and
        // then the words say the question was finished: whether it does
        // depends on the CPU code (AVX2 or not), so that isn't a failure
        // there, only reported. The big one keeps it.
        let fillers_kept = !models::is_small(&models::whisper_path(&cfg));
        let slow_pcs: [(&str, later::Pace); 3] = [
            ("whisper 1 s late", |name| if name == "fsc-turn" { 5 } else { 30 }),
            ("whisper 2 s late", |name| if name == "fsc-turn" { 5 } else { 60 }),
            ("everything 1 s late", |_| 30),
        ];
        for (how, late) in slow_pcs {
            let (slow, _) = run_late(&mut vad, &a, spoken, Some(model.clone()), Some(late));
            eprintln!("  weather, um... in Paris, {how}: {slow:?}");
            if fillers_kept {
                assert!(slow.contains("Paris"), "cut off while thinking on a slow PC ({how}): {slow:?}");
            } else if !slow.contains("Paris") {
                eprintln!("  KNOWN LIMIT: cut off while thinking on a slow PC ({how}): the small model left out the \"um\"");
            }
        }
        if !with.contains("Paris") {
            eprintln!("  WEAK: cut off while thinking");
        }
    }
    let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
    eprintln!("questions ended {:.2}s after the voice on average ({:.2}s without)", mean(&sooner), mean(&was));
    assert!(mean(&sooner) < mean(&was) - 0.3);
}

#[test]
fn live_text_leaves_out_the_phrase() {
    let phrase = "Fishsticks and custard";
    assert_eq!(after_phrase("Fishsticks and custard, what time is it?", phrase, "en"), "what time is it?");
    assert_eq!(after_phrase("Basics and custard tell me three.", phrase, "en"), "tell me three.");
    assert_eq!(after_phrase("Fish sticks and custard, tell me", phrase, "en"), "tell me");
    assert_eq!(after_phrase("Fish sticks in custody tell me", phrase, "en"), "custody tell me");
    let phrase = "custard fish";
    assert_eq!(after_phrase("Custard fish, what time is it?", phrase, "en"), "what time is it?");
    assert_eq!(after_phrase("Pasted fish tell me three.", phrase, "en"), "tell me three.");
    assert_eq!(after_phrase("Custard phish tell me", phrase, "en"), "tell me");
    // The old phrase works with it too.
    assert_eq!(after_phrase("Basics and custard tell me three.", phrase, "en"), "tell me three.");
    assert_eq!(after_phrase("Basics and", phrase, "en"), "");
    assert_eq!(after_phrase("费士提克斯今天天气怎么样", phrase, "zh"), "费士提克斯今天天气怎么样");
}

/// A word that trails off after the pause began doesn't hold up the end,
/// but what was transcribed before it is no use any more.
#[test]
fn a_soft_word_in_the_pause_counts() {
    let mut pause = Pause::default();
    (0..15).for_each(|_| pause.add(0.1, false));
    assert_eq!(pause, Pause { silence: 15 * CHUNK, quiet: 15 * CHUNK });
    // Once the phrase is heard, soft speech isn't taken for the user's.
    pause.add(0.4, false);
    assert_eq!(pause, Pause { silence: 16 * CHUNK, quiet: 0 });
    pause.add(0.1, false);
    assert_eq!(pause, Pause { silence: 17 * CHUNK, quiet: CHUNK });
    // Someone else, far off: not the user's word.
    pause.add(0.9, false);
    assert_eq!(pause, Pause { silence: 18 * CHUNK, quiet: 2 * CHUNK });
}

/// The recheck of a spot the whole transcript lost: the audio an early
/// check first hears the phrase in, and a little after, is still heard
/// as the phrase by the main model with no prompt at all. Whisper
/// misspells one now and then, so it's how often that counts. Also once
/// with `FSC_TEST_MODEL=small-q8_0`.
#[test]
#[ignore]
fn the_phrase_is_heard_without_the_prompt() {
    let cfg = test_cfg();
    let mut voices: Vec<Tts> = some_voices(4).collect();
    let stt = load_stt(&cfg);
    let hit = |heard: &str| wake::match_wake_after(heard, &cfg.wake_phrase, wake::Lead::Fillers, "en").is_some();
    let (mut takes, mut spotted, mut unprompted) = (0, 0, 0);
    // FSC's phrase, and the one it had up to 0.31.
    let said = [
        "{phrase}. For gaming, is there any disadvantage to using Windows 10?",
        "{phrase}, what's the weather like tomorrow?",
        "Hey {phrase}, open my email.",
        "Okay, {phrase}. Set a timer for ten minutes.",
        "{phrase}, how far away is the moon?",
        "Um, {phrase}, play some music.",
        "{phrase}. Remind me to call my mother at six.",
        "Hey, {phrase}. What does this error mean?",
    ];
    for (phrase, text) in ["custard fish", "fishsticks and custard"].into_iter().flat_map(|p| said.map(|t| (p, t))) {
        let text = &text.replace("{phrase}", phrase);
        for tts in &mut voices {
            takes += 1;
            // From before the speech, as the detector keeps it: cut right
            // at the first word, whisper takes the phrase for the end of
            // the prompt and leaves it out, one time in ten.
            let mut audio = vec![0.0; PREROLL];
            io::Resampler::new(supertonic::SAMPLE_RATE, MIC_RATE).push(&tts.synth(text).unwrap(), &mut audio);
            // The head an early check first hears the phrase in.
            let head = (0..4)
                .map(|i| (EARLY_CHECK + i * RECHECK).min(audio.len()))
                .find(|&len| hit(&stt.transcribe_wake(&audio[..len]).unwrap()));
            let Some(len) = head else {
                eprintln!("  never spotted in {text:?}");
                continue;
            };
            spotted += 1;
            let heard = stt.hear(Listen::Unprompted, &audio[..recheck_len(len, audio.len())], &Default::default()).unwrap();
            if hit(&heard) {
                unprompted += 1;
            } else {
                eprintln!("  not the phrase without the prompt: {heard:?}");
            }
        }
    }
    eprintln!("of {takes} takes, {spotted} spotted, {unprompted} of those heard without the prompt");
    assert!(spotted * 20 >= takes * 19, "spotted only {spotted} of {takes}");
    assert!(unprompted * 10 >= spotted * 8, "without the prompt, heard only {unprompted} of {spotted}");
}

/// How often saying the phrase wakes it, in several voices: with the usual models, and by the CPU's with all of whisper's
/// window and with less of it. Decided as `WakeDetector` does. `cargo
/// test -p fsc-audio --release -- --ignored --nocapture wake_phrase_rate`
#[test]
#[ignore]
fn wake_phrase_rate() {
    let usual = VoiceConfig::default();
    let mut voices: Vec<Tts> = some_voices(4).collect();
    let mut clips = Vec::new();
    // FSC's phrase, and the one it had up to 0.31.
    let said = [
        "{phrase}.",
        "{phrase}, what time is it?",
        "{phrase}, what's the weather like tomorrow?",
        "Hey {phrase}, open my email.",
        "Okay, {phrase}. Set a timer for ten minutes.",
        "Um, {phrase}, play some music.",
    ];
    for (phrase, text) in ["custard fish", "fishsticks and custard"].into_iter().flat_map(|p| said.map(|t| (p, t))) {
        let text = &text.replace("{phrase}", phrase);
        for tts in &mut voices {
            let pcm = tts.synth(text).unwrap();
            let mut rs = io::Resampler::new(supertonic::SAMPLE_RATE, MIC_RATE);
            let mut audio = vec![0.0; PREROLL];
            rs.push(&pcm, &mut audio);
            // The pause that ends it.
            audio.extend(vec![0.0; usual.end_silence_ms as usize * MIC_RATE as usize / 1000]);
            clips.push(audio);
        }
    }
    let rate = |name: &str, stt: &Stt| -> f32 {
        let hit = |heard: &str| wake::match_wake_after(heard, &usual.wake_phrase, wake::Lead::Fillers, "en").is_some();
        let (mut early, mut whole, mut woke, mut time) = (0, 0, 0, 0f32);
        for audio in &clips {
            let head = [EARLY_CHECK, EARLY_CHECK + RECHECK].map(|n| n.min(audio.len())).into_iter().find(|&n| {
                let t = Instant::now();
                let heard = stt.transcribe_wake(&audio[..n]).unwrap();
                time = time.max(t.elapsed().as_secs_f32());
                hit(&heard)
            });
            early += head.is_some() as usize;
            let all = stt.transcribe_wake(audio).unwrap();
            whole += hit(&all) as usize;
            let rescued = || {
                head.is_some_and(|n| hit(&stt.hear(Listen::Unprompted, &audio[..recheck_len(n, audio.len())], &Default::default()).unwrap()))
            };
            if hit(&all) || rescued() {
                woke += 1;
            } else {
                eprintln!("  missed (early: {}): {all:?}", head.is_some());
            }
        }
        let n = clips.len();
        eprintln!("{name}: woke {woke}/{n}; spotted early {early}, in the whole {whole}; at most {time:.2}s");
        woke as f32 / n as f32
    };
    rate("usual models", &Stt::load(&models::speech_models(&usual), "en", true, &usual.wake_phrase).unwrap());
    for model in ["small-q8_0", "base-q8_0"] {
        let cfg = VoiceConfig { whisper_model: model.into(), wake_model: "".into(), cpu_model: "".into(), slow_cpu_model: "".into(), ..Default::default() };
        let mut stt = Stt::load(&models::speech_models(&cfg), "en", false, &cfg.wake_phrase).unwrap();
        for brief in [None, Some(768), Some(stt::LEAST_WINDOW)] {
            stt.set_short_window(brief);
            let rate = rate(&format!("{model} {brief:?}"), &stt);
            // base runs "Um," into the phrase, whatever the window.
            let least = if model.starts_with("base") { 0.7 } else { 0.9 };
            assert!(rate > least, "{model} {brief:?} misses the phrase too often");
        }
    }
}

/// What's heard of a wake-up begun early in the pause after it has the
/// phrase as often as with all of the pause. Once with
/// `FSC_TEST_MODEL=small-q8_0`, once with `base-q8_0`.
#[test]
#[ignore]
fn a_short_pause_hears_the_phrase_as_well() {
    let cfg = test_cfg();
    let mut voices: Vec<Tts> = some_voices(4).collect();
    let mut stt = Stt::load(&models::speech_models(&cfg), "en", cfg.gpu, &cfg.wake_phrase).unwrap();
    stt.set_short_window(Some(stt::LEAST_WINDOW));
    let whole = cfg.end_silence_ms as usize * MIC_RATE as usize / 1000;
    let (mut hits, mut takes) = ([0; 2], 0);
    // FSC's phrase, and the one it had up to 0.31.
    let said = [
        "{phrase}.",
        "{phrase}, what time is it?",
        "Hey {phrase}, open my email.",
        "Okay, {phrase}. Set a timer for ten minutes.",
    ];
    for (phrase, text) in ["custard fish", "fishsticks and custard"].into_iter().flat_map(|p| said.map(|t| (p, t))) {
        let text = &text.replace("{phrase}", phrase);
        for tts in &mut voices {
            let mut audio = vec![0.0; PREROLL];
            io::Resampler::new(supertonic::SAMPLE_RATE, MIC_RATE).push(&tts.synth(text).unwrap(), &mut audio);
            let speech = audio.len();
            audio.resize(speech + whole, 0.0);
            takes += 1;
            for (n, pause) in [whole, MIC_RATE as usize * 2 / 5].into_iter().enumerate() {
                let heard = stt.transcribe_wake(&audio[..speech + pause]).unwrap();
                if wake::match_wake_after(&heard, &cfg.wake_phrase, wake::Lead::Fillers, "en").is_some() {
                    hits[n] += 1;
                } else {
                    eprintln!("  missed, {pause} samples of pause: {heard:?}");
                }
            }
        }
    }
    eprintln!("all of the pause {}/{takes}, the start of it {}/{takes}", hits[0], hits[1]);
    assert!(hits[1] + 2 >= hits[0]);
}

/// How often the early wake check "hears" the phrase in short sounds that
/// aren't it, per prompt. `cargo test -p fsc-audio --release -- --ignored
/// false_wake_probe --nocapture`.
#[test]
#[ignore]
fn false_wake_probe() {
    let cfg = test_cfg();
    let env = test_env();
    let voice = cfg.voice();
    let mut tts = Tts::load(env, &voice, 1.0, true).unwrap();
    let stt = load_stt(&cfg);
    let say = |tts: &mut Tts, text: &str| {
        let pcm = tts.synth(text).unwrap();
        let mut rs = io::Resampler::new(supertonic::SAMPLE_RATE, MIC_RATE);
        let mut out = Vec::new();
        rs.push(&pcm, &mut out);
        out
    };
    let rate = MIC_RATE as usize;
    // A cheap repeatable noise source.
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut noise = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f32 / (1u64 << 53) as f32 * 2.0 - 1.0
    };
    let mut clips: Vec<(String, Vec<f32>)> = Vec::new();
    for text in [
        "Okay.", "Yes.", "No.", "Hmm.", "Uh huh.", "Thanks.", "What?", "Hey.", "Right.", "Oh no.", "Sure thing.",
        "Fish.", "Custard.", "Dinner.", "Hello there.", "Come here.", "Good dog.", "See you later.", "One moment.",
        "Let me think.", "I don't know.", "Oh, nice.", "Wait.", "Excuse me.", "Bless you.", "Alright then.",
    ] {
        let pcm = say(&mut tts, text);
        clips.push((format!("said {text:?}"), pcm));
    }
    for (name, secs, level) in [("cough-like burst", 0.25, 0.5), ("breath", 0.8, 0.05), ("long noise", 1.5, 0.2), ("loud burst", 0.1, 0.9)] {
        let n = (rate as f32 * secs) as usize;
        let pcm = (0..n).map(|i| noise() * level * (1.0 - i as f32 / n as f32)).collect();
        clips.push((name.into(), pcm));
    }
    // Key clicks: short decaying impulses.
    let mut clicks = vec![0.0f32; rate * 3 / 2];
    for k in 0..12 {
        let at = k * rate / 9;
        for i in 0..200 {
            clicks[at + i] = noise() * 0.6 * (1.0 - i as f32 / 200.0);
        }
    }
    clips.push(("typing".into(), clicks));
    let hum: Vec<f32> = (0..rate * 3 / 2).map(|i| (i as f32 * 120.0 * std::f32::consts::TAU / rate as f32).sin() * 0.2).collect();
    clips.push(("120 Hz hum".into(), hum));
    let chord: Vec<f32> = (0..rate * 3 / 2)
        .map(|i| {
            let t = i as f32 / rate as f32;
            [261.6f32, 329.6, 392.0].iter().map(|f| (t * f * std::f32::consts::TAU).sin()).sum::<f32>() * 0.08
        })
        .collect();
    clips.push(("music chord".into(), chord));

    let current = super::stt::prompt_for("en", &cfg.wake_phrase);
    let prompts = [("current", current.clone()), ("none", String::new()), ("phrase only", "Custard fish.".to_string())];
    for (label, prompt) in &prompts {
        let mut hits = Vec::new();
        for (name, pcm) in &clips {
            // As the early check sees it: the preroll and up to 1.5 s.
            let mut seg = vec![0.0f32; PREROLL / 2];
            seg.extend(pcm.iter().take(EARLY_CHECK));
            let heard = stt.transcribe_wake_prompted(&seg, prompt).unwrap_or_default();
            if wake::match_wake_after(&heard, &cfg.wake_phrase, wake::Lead::Fillers, "en").is_some() {
                hits.push(format!("{name} -> {heard:?}"));
            }
            if std::env::var_os("FSC_PROBE_ALL").is_some() {
                eprintln!("  [{label}] {name}: {heard:?}");
            }
        }
        eprintln!("prompt {label} ({prompt:?}): {} of {} clips heard as the wake phrase", hits.len(), clips.len());
        for h in &hits {
            eprintln!("    {h}");
        }
    }
}

#[test]
fn a_dropped_spot_keeps_what_was_heard() {
    let phrase = "fishsticks and custard";
    let mut det = WakeDetector::default();
    det.start(vec![0.0; EARLY_CHECK], EARLY_CHECK, wake::Lead::Fillers);
    det.check = Check::Waiting;
    let job = |det: &WakeDetector, done: bool, text: &str| {
        let rx = Later::ready(Heard { text: text.to_string(), ..Heard::default() });
        Job { generation: det.generation, done, lead: wake::Lead::Fillers, heard: det.heard, len: EARLY_CHECK, level: Level::default(), since: Instant::now(), ended: None, rx, got: None, _wanted: Wanted::default() }
    };
    let early = job(&det, false, "Fish sticks and custard");
    det.jobs.push_back(early);
    assert!(det.poll(phrase, "en").is_none());
    assert!(det.take_news().spotted);
    let full = job(&det, true, "Fish, I said, sticks to the pan and the custard went everywhere today");
    det.jobs.push_back(full);
    assert!(det.poll(phrase, "en").is_none());
    assert!(det.take_news().dropped);
    assert_eq!(det.spot_heard, "Fish sticks and custard");
    assert!(det.drop_heard.starts_with("Fish, I said"));
}

#[test]
fn a_spot_the_whole_transcript_lost_stands_when_heard_again() {
    // 2026-12-11: the early look heard "Fishsticks And Custard.", the whole
    // segment's transcript only the question after it.
    let phrase = "fishsticks and custard";
    let mut det = WakeDetector::default();
    det.start(vec![0.0; EARLY_CHECK], EARLY_CHECK, wake::Lead::Fillers);
    det.check = Check::Waiting;
    let job = |det: &WakeDetector, done: bool, heard: Heard| {
        let rx = Later::ready(heard);
        Job { generation: det.generation, done, lead: wake::Lead::Fillers, heard: det.heard, len: EARLY_CHECK, level: Level::default(), since: Instant::now(), ended: None, rx, got: None, _wanted: Wanted::default() }
    };
    let early = job(&det, false, Heard { text: "Fishsticks And Custard.".into(), ..Heard::default() });
    det.jobs.push_back(early);
    assert!(det.poll(phrase, "en").is_none());
    assert!(det.take_news().spotted);
    assert_eq!(det.heard_head, (EARLY_CHECK, wake::Lead::Fillers));
    let question = "For gaming, is there any disadvantage to using Windows 10?";
    let full = job(
        &det,
        true,
        Heard { text: question.into(), main: Some(question.into()), confirmed: true, ..Heard::default() },
    );
    det.jobs.push_back(full);
    assert_eq!(det.poll(phrase, "en"), Some(("Fishsticks And Custard.".into(), question.into())));
    assert!(!det.take_news().dropped);
}

#[test]
fn a_spot_over_other_speech_opens_the_popup_only_when_heard_again() {
    // 2026-12-11: "Hi, I'm Fishsticks And Custard." in a look carrying on
    // from other speech; the whole segment was something else.
    let phrase = "fishsticks and custard";
    let lead = wake::Lead::Any(OVERLAP_LEADING_WORDS);
    let job = |det: &WakeDetector, done: bool, heard: Heard| {
        let rx = Later::ready(heard);
        Job { generation: det.generation, done, lead: det.lead, heard: det.heard, len: OVERLAP + RECHECK, level: Level::default(), since: Instant::now(), ended: None, rx, got: None, _wanted: Wanted::default() }
    };
    let echo = "Hi, I'm Fishsticks And Custard.";
    for confirmed in [false, true] {
        let mut det = WakeDetector::default();
        det.start(vec![0.0; OVERLAP + RECHECK], OVERLAP + RECHECK, lead);
        det.check = Check::Waiting;
        det.jobs.push_back(job(&det, false, Heard { text: echo.into(), confirmed, ..Heard::default() }));
        assert!(det.poll(phrase, "en").is_none());
        assert_eq!(det.take_news().spotted, confirmed);
        assert!(det.heard, "the finished segment still gets the last word");
        let full = "We're still looking at the GRR and the KICK program.";
        det.jobs.push_back(job(&det, true, Heard { text: full.into(), ..Heard::default() }));
        assert!(det.poll(phrase, "en").is_none());
        assert!(det.take_news().dropped);
    }
    // Not heard again, but the finished segment has it: woken all the same.
    let mut det = WakeDetector::default();
    det.start(vec![0.0; OVERLAP + RECHECK], OVERLAP + RECHECK, lead);
    det.check = Check::Waiting;
    det.jobs.push_back(job(&det, false, Heard { text: echo.into(), ..Heard::default() }));
    assert!(det.poll(phrase, "en").is_none());
    assert!(!det.take_news().spotted);
    let full = "and so on. Fishsticks and custard, what time is it?";
    det.jobs.push_back(job(&det, true, Heard { text: full.into(), ..Heard::default() }));
    assert_eq!(det.poll(phrase, "en").map(|(_, rest)| rest).as_deref(), Some("what time is it?"));
}

#[test]
fn first_words_cuts_long_text() {
    assert_eq!(first_words("Fish sticks and custard", 10), "Fish sticks and custard");
    assert_eq!(first_words("one two three four", 2), "one two…");
    assert_eq!(first_words("", 3), "");
}

#[test]
fn onset_needs_a_run_and_tolerates_dips() {
    let mut o = Onset::default();
    assert!(!o.step(0.9));
    assert!(!o.step(0.9));
    assert!(!o.step(0.4)); // between OFF and ON: neither counts nor resets
    assert!(o.step(0.9));
    assert!(o.step(0.4));
    assert!(!o.step(0.1)); // below OFF resets
    assert!(!o.step(0.9));
    o.reset();
    assert!(!o.step(0.9));
}

/// A reply is spoken without a pause while whisper listens for the wake
/// phrase beside it, as on a PC with speakers. For a slow PC, run it with
/// `FSC_TEST_MODEL=small-q8_0` on two processors (`taskset -c 12,13`)
/// with busy loops on both. Nothing is heard: the speaker is a pretend one.
#[test]
#[ignore]
fn reply_without_pauses() {
    let cfg = test_cfg();
    let voice = cfg.voice();
    let tts = Tts::load(test_env(), &voice, 1.0, true).unwrap();
    eprintln!("{:.1} times as fast as it's said", tts.speed());
    let stt = Arc::new(load_stt(&cfg));
    for listening in [false, true] {
        let tts = Tts::load(test_env(), &voice, 1.0, true).unwrap();
        let player = Player::silent(supertonic::SAMPLE_RATE);
        let said = report::say_reply(&cfg, Voice::start(tts).unwrap(), stt.clone(), player, listening);
        eprintln!("listening {listening}: {said:.2?}");
        assert!(said.finished && said.started.is_some());
        assert_eq!(said.waits.0, 0);
    }
}

/// It loads in the background: what's to be said meanwhile waits for it
/// without holding anything else up, and the UI isn't left waiting if it
/// never comes.
#[test]
fn speech_waits_for_the_voice() {
    let (tx, events) = mpsc::channel();
    let mut e = Engine::new(VoiceConfig::default(), move |ev| {
        let _ = tx.send(ev);
    });
    let (go, gone) = mpsc::channel::<()>();
    let slow = move || {
        let _ = gone.recv();
        Err(anyhow::anyhow!("no such voice"))
    };
    e.voice_loading = Some(Later::spawn("test", slow).unwrap());
    e.starting = true;
    e.queue_speech("Hello.".into());
    e.take_voice();
    assert!(e.voice_loading.is_some() && e.starting && e.unsaid == ["Hello."]);
    assert!(events.try_recv().is_err());
    // Stopped, it isn't said later.
    e.command(Cmd::Hold(true));
    assert!(e.held_since.is_some());
    e.stop_speaking();
    assert!(e.unsaid.is_empty() && e.held_since.is_none());
    e.queue_speech("Hello again.".into());
    go.send(()).unwrap();
    while e.voice_loading.is_some() {
        e.take_voice();
        std::thread::yield_now();
    }
    assert!(e.tts.is_none() && !e.starting && e.unsaid.is_empty());
    assert!(matches!(events.try_recv(), Ok(AudioEvent::Voice { ok: false, .. })));
    assert!(matches!(events.try_recv(), Ok(AudioEvent::SpeakingDone)));
    assert!(events.try_recv().is_err());
}

/// This PC's speed is timed with nothing else going on: not the voice, whether
/// it's loading or speaking.
#[test]
fn nothing_is_said_while_the_pc_is_analyzed() {
    let (tx, events) = mpsc::channel();
    let mut e = Engine::new(VoiceConfig::default(), move |ev| {
        let _ = tx.send(ev);
    });
    let (go, gone) = mpsc::channel::<()>();
    let slow = move || {
        let _ = gone.recv();
        Err(anyhow::anyhow!("no such voice"))
    };
    e.voice_loading = Some(Later::spawn("test", slow).unwrap());
    e.command(Cmd::Analyze);
    e.step_analyze();
    assert!(e.being_analyzed() && e.analyzing.is_none(), "it waits for the voice");
    go.send(()).unwrap();
    while e.voice_loading.is_some() {
        e.take_voice();
        std::thread::yield_now();
    }
    assert!(matches!(events.try_recv(), Ok(AudioEvent::Voice { ok: false, .. })));
    e.queue_speech("Hello.".into());
    assert!(e.unsaid == ["Hello."] && events.try_recv().is_err());
    (e.analyze_next, e.analyzing) = (None, Some((Reload::Analysis, Later::ready(Err(anyhow::anyhow!("no models"))))));
    e.take_analysis();
    assert!(!e.being_analyzed() && e.unsaid.is_empty());
    assert!(matches!(events.try_recv(), Ok(AudioEvent::Analyzed(None))));
    assert!(matches!(events.try_recv(), Ok(AudioEvent::SpeakingDone)));
}

/// Another language's models are on their way: what's being said is still
/// recorded, and heard with those.
#[test]
fn a_change_of_language_keeps_the_recording() {
    let (tx, events) = mpsc::channel();
    let mut e = Engine::new(VoiceConfig::default(), move |ev| {
        let _ = tx.send(ev);
    });
    let coming = || Later::ready(Err(anyhow::anyhow!("no models")));
    e.begin_listening(Mic::heard(&[]), false, Vec::new(), true, true);
    assert!(matches!(events.try_recv(), Ok(AudioEvent::MicLive)));
    // (There are none before this one either.)
    e.command(Cmd::Language { whisper: "ja".into(), voice: String::new() });
    assert!(e.only_reloading() && e.listening.is_some());
    e.analyze_next = None;
    e.analyzing = Some((Reload::Language, coming()));
    let l = e.listening.as_mut().unwrap();
    (l.speech_start, l.last_speech) = (Some(0), MIC_RATE as usize);
    l.pcm = vec![0.1; MIC_RATE as usize];
    e.command(Cmd::Finish);
    // They didn't load, which it says, and that nothing was dictated.
    assert!(!e.being_analyzed());
    let said: Vec<_> = events.try_iter().filter(|ev| !matches!(ev, AudioEvent::Voice { .. })).collect();
    assert!(
        matches!(&said[..], [AudioEvent::Transcribing, AudioEvent::Analyzed(None), AudioEvent::Error(_), AudioEvent::Dictated(text)] if text.is_empty()),
        "{said:?}"
    );
}

/// Asked for while another language's models load, it comes after.
#[test]
fn the_pc_is_analyzed_after_a_change_of_language() {
    let (tx, events) = mpsc::channel();
    let mut e = Engine::new(VoiceConfig::default(), move |ev| {
        let _ = tx.send(ev);
    });
    e.analyzing = Some((Reload::Language, Later::ready(Err(anyhow::anyhow!("no models")))));
    e.command(Cmd::Analyze);
    assert!(!e.only_reloading());
    e.step_analyze();
    e.take_analysis();
    assert_eq!((e.analyze_next, e.analyzing.is_none()), (Some(Reload::Analysis), true));
    assert!(events.try_recv().is_err(), "the UI waits for the analysis");
}

/// Missing models that were downloaded are loaded, and the UI hears it once.
#[test]
fn downloaded_models_are_loaded_and_the_ui_told() {
    let (tx, events) = mpsc::channel();
    let mut e = Engine::new(VoiceConfig::default(), move |ev| {
        let _ = tx.send(ev);
    });
    let none = |why| Some((why, Later::ready(Err(anyhow::anyhow!("no models")))));
    let done = |e: &mut Engine<_>| {
        e.analyzing = none(e.analyze_next.take().unwrap());
        e.take_analysis();
    };
    // Not while a language's are loading, which began without them, nor
    // while someone's talking.
    e.analyzing = none(Reload::Language);
    e.command(Cmd::Downloaded(Box::default()));
    e.step_downloaded();
    e.take_analysis();
    assert!(matches!(events.try_iter().collect::<Vec<_>>()[..], [AudioEvent::Analyzed(None)]) && e.downloaded.is_some());
    e.conversation = true;
    e.step_downloaded();
    assert!(!e.being_analyzed());
    e.conversation = false;
    e.step_downloaded();
    done(&mut e);
    assert!(matches!(events.try_iter().collect::<Vec<_>>()[..], [AudioEvent::Ready { stt: false, .. }]));
    // An analysis that's asked for just then finds them: it answers both.
    e.command(Cmd::Downloaded(Box::default()));
    e.step_downloaded();
    e.command(Cmd::Analyze);
    assert_eq!(e.analyze_next, Some(Reload::Analysis));
    done(&mut e);
    assert!(matches!(events.try_iter().collect::<Vec<_>>()[..], [AudioEvent::Analyzed(None), AudioEvent::Ready { .. }]));
    assert!(e.downloaded.is_none());
}

/// What this PC turned out to need is loaded without a restart, but not while
/// anyone's talking or has just been, and it's no reason to stop hearing.
#[test]
fn a_model_that_came_in_the_background_waits_for_quiet() {
    let mut e = Engine::new(VoiceConfig::default(), |_| {});
    let ago = |d: Duration| Instant::now().checked_sub(d);
    let path = std::path::Path::new("/nowhere/parakeet-ultra/encoder.onnx");
    e.fetch_came(path, true, None);
    e.conversation = true;
    // It has to be quiet since the talking, not since it came.
    e.fetched = ago(QUIET);
    e.step_fetched();
    e.conversation = false;
    e.step_fetched();
    assert!(e.fetched.is_some());
    // Nor while a phone is heard.
    let phone = e.phones.clone();
    e.fetched = ago(QUIET);
    e.step_fetched();
    assert!(e.fetched.is_some());
    drop(phone);
    e.fetched = ago(QUIET);
    e.step_fetched();
    assert!(e.fetched.is_none() && !e.being_analyzed());
    // It came while others load: those that come of that are told of it.
    e.fetching = Some((path.into(), Later::ready(true)));
    e.analyze_next = Some(Reload::Analysis);
    e.step_fetched();
    assert!(e.fetching.is_some() && e.fetched.is_none());
    e.analyze_next = None;
    e.step_fetched();
    assert!(e.fetching.is_none() && e.fetched.take().is_some());
    // It's in, and of no use: once, and nobody was kept waiting.
    e.better = Some(Later::ready(Err(anyhow::anyhow!("no memory for it"))));
    e.conversation = true;
    e.step_fetched();
    assert!(e.better.is_some(), "not in the middle of a conversation");
    e.conversation = false;
    e.step_fetched();
    assert!(e.better.is_none() && e.fetched.is_none() && e.fetch_at.is_none());
}

/// With no network yet, say: it's tried again, but not for ever.
#[test]
fn a_model_that_didnt_come_is_tried_again() {
    let mut e = Engine::new(VoiceConfig::default(), |_| {});
    let path = std::path::Path::new("/nowhere/parakeet-ultra/encoder.onnx");
    for n in 1..=FETCHES {
        e.fetch_came(path, false, Some(path.into()));
        let next = e.fetch_at.map(|at| at.saturating_duration_since(Instant::now()).as_secs().div_ceil(60));
        assert_eq!((e.fetched, next), (None, (n < FETCHES).then_some(10 << (n - 1))));
    }
    // Another language since: that one's is fetched, as if for the first time.
    // (There's no such place, so nothing really is.)
    e.fetch_came(path, false, Some("/nowhere/cohere-nano/encoder.onnx".into()));
    assert_eq!((e.fetch_fails, e.fetched), (0, None));
}

#[test]
fn own_voice_covers_every_mention() {
    let mut e = Engine::new(VoiceConfig::default(), |_| {});
    let now = Instant::now();
    assert!(!e.own_voice());
    // Made ahead, to be said in a while: not our voice yet.
    e.said_phrase = vec![now + Duration::from_secs(10)];
    assert!(!e.own_voice());
    // One being said now, and that one after it.
    e.said_phrase.insert(0, now);
    assert!(e.own_voice());
}

#[test]
fn a_paused_reply_carries_on() {
    let mut e = Engine::new(VoiceConfig::default(), |_| {});
    let paused = |e: &mut Engine<_>, spotted: bool, ago: Duration| {
        e.speaking = Some(Speaking::new(Player::silent(MIC_RATE)));
        let player = &e.speaking.as_ref().unwrap().player;
        player.enqueue(&vec![0.1; MIC_RATE as usize]);
        player.pause(true);
        (e.spotted, e.paused) = (spotted, Instant::now().checked_sub(ago));
    };
    let goes_on = |e: &Engine<_>| {
        std::thread::sleep(Duration::from_millis(60));
        e.speaking.as_ref().unwrap().player.queued_secs() < 1.0
    };
    // The wake word is muted before it's settled.
    paused(&mut e, true, Duration::ZERO);
    e.command(Cmd::WakeEnabled(false));
    assert!(goes_on(&e) && e.paused.is_none());
    // It was heard, and the UI is about to stop the reply.
    paused(&mut e, false, Duration::ZERO);
    e.step_watch();
    assert!(!goes_on(&e));
    // It never did.
    paused(&mut e, false, PAUSED_MAX * 2);
    e.step_watch();
    assert!(goes_on(&e));
    // Stopped: the next reply is heard.
    paused(&mut e, false, Duration::ZERO);
    e.stop_speaking();
    e.speaking.as_ref().unwrap().player.enqueue(&vec![0.1; MIC_RATE as usize]);
    assert!(goes_on(&e));
}

#[test]
fn a_pause_moves_when_the_phrase_is_said() {
    let mut e = Engine::new(VoiceConfig::default(), |_| {});
    let pause = |e: &mut Engine<_>, ago: u64| {
        e.speaking = Some(Speaking::new(Player::silent(MIC_RATE)));
        let from = Instant::now().checked_sub(Duration::from_secs(ago));
        (e.paused, e.paused_from) = (from, from);
        // It was to be said 5 s into the pause.
        e.said_phrase = vec![from.unwrap() + Duration::from_secs(5)];
    };
    // Held for a minute, then carried on: it comes in 5 s.
    pause(&mut e, 60);
    e.resume();
    let left = e.said_phrase[0].saturating_duration_since(Instant::now()).as_secs_f32();
    assert!((left - 5.0).abs() < 0.5, "{left}");
    // Stopped instead: it was never said, so a wake phrase now is the user's.
    pause(&mut e, 10);
    e.stop_speaking();
    assert!(!e.own_voice() && e.said_phrase.is_empty());
}

#[test]
fn a_speaker_nobody_uses_is_let_go() {
    let mut e = Engine::new(VoiceConfig::default(), |_| {});
    // Opened after the wake phrase, and then nothing was said.
    e.speaking = Some(Speaking::new(Player::silent(MIC_RATE)));
    e.step_speak();
    assert!(e.speaking.as_ref().unwrap().idle_since.is_some());
    // In a conversation it stays.
    e.conversation = true;
    e.speaking.as_mut().unwrap().idle_since = Instant::now().checked_sub(Duration::from_secs(9));
    e.step_speak();
    assert!(e.speaking.is_some());
    e.conversation = false;
    e.step_speak();
    assert!(e.speaking.is_none());
}

#[test]
fn a_reply_ends_when_the_speaker_is_gone() {
    let (tx, events) = mpsc::channel();
    let mut e = Engine::new(VoiceConfig::default(), move |ev| {
        let _ = tx.send(ev);
    });
    for (ago, ends) in [(SPEAKER_GONE_MAX / 2, false), (SPEAKER_GONE_MAX * 2, true)] {
        let mut s = Speaking::new(Player::silent(MIC_RATE));
        s.player.lose(ago);
        s.queue.push_back("Hello.".into());
        e.speaking = Some(s);
        e.step_speak();
        assert_eq!(e.speaking.is_none(), ends);
        assert_eq!(events.try_iter().filter(|e| matches!(e, AudioEvent::SpeakingDone)).count(), ends as usize);
    }
}

#[test]
fn a_reply_waits_for_the_user_not_for_silence() {
    let (tx, events) = mpsc::channel();
    let mut e = Engine::new(VoiceConfig::default(), move |ev| {
        let _ = tx.send(ev);
    });
    e.conversation = true;
    let listen = |e: &mut Engine<_>, follow_up: bool, working: bool| {
        e.held = None;
        e.begin_listening(Mic::heard(&[0.0; 16]), follow_up, Vec::new(), true, false);
        e.listening.as_mut().unwrap().working = working;
        let mut s = Speaking::new(Player::silent(MIC_RATE));
        s.queue.push_back("Here it is.".into());
        e.speaking = Some(s);
    };
    let gave_way = || events.try_iter().any(|e| matches!(e, AudioEvent::GaveWay));
    // Nobody is speaking: the mic goes back to listening for an interruption.
    listen(&mut e, true, true);
    assert!(!e.wait_for_user());
    assert!(gave_way() && e.listening.is_none() && e.held.is_some());
    // The user is: it waits, and a moment more once they're done.
    listen(&mut e, true, true);
    e.listening.as_mut().unwrap().speech_start = Some(0);
    assert!(e.wait_for_user());
    assert!(!gave_way() && e.listening.is_some());
    e.listening = None;
    e.speak_after = Some(Instant::now());
    assert!(e.wait_for_user());
    e.speak_after = Instant::now().checked_sub(AFTER_USER * 2);
    assert!(!e.wait_for_user());
    // They pressed the talk key to speak.
    listen(&mut e, false, false);
    assert!(e.wait_for_user());
    listen(&mut e, true, true);
    e.command(Cmd::Listen { follow_up: false, dictate: false, working: false });
    let l = e.listening.as_ref().unwrap();
    assert!(l.anyone && !l.follow_up && !l.working);
    assert!(e.speaking.as_ref().unwrap().more(), "the reply that waits is kept");
    // Nor for long, if they then say nothing.
    listen(&mut e, true, false);
    e.command(Cmd::Listen { follow_up: false, dictate: false, working: false });
    assert!(!e.listening.as_ref().unwrap().follow_up && e.wait_for_user());
    // One that came just as it was to listen is kept too.
    listen(&mut e, true, true);
    e.listening = None;
    e.command(Cmd::Listen { follow_up: true, dictate: false, working: true });
    assert!(e.speaking.as_ref().unwrap().more());
    // What's being said already isn't cut off by it.
    listen(&mut e, true, true);
    e.listening.as_mut().unwrap().speech_start = Some(0);
    e.speaking.as_mut().unwrap().active = true;
    assert!(!e.wait_for_user() && e.listening.is_some());
}

#[test]
fn listening_along_doesnt_hang_up() {
    let mut e = Engine::new(VoiceConfig::default(), |_| {});
    e.conversation = true;
    let long_ago = Instant::now().checked_sub(Duration::from_secs(600));
    e.begin_listening(Mic::heard(&[]), true, Vec::new(), true, false);
    let l = e.listening.as_mut().unwrap();
    (l.working, l.live) = (true, long_ago);
    // The agent is done: the wait for a follow-up starts now.
    e.command(Cmd::Listen { follow_up: true, dictate: false, working: false });
    let l = e.listening.as_ref().unwrap();
    assert!(!l.working && l.live.unwrap().elapsed() < Duration::from_secs(5));
    // Asked again, it isn't put off.
    e.listening.as_mut().unwrap().live = long_ago;
    e.command(Cmd::Listen { follow_up: true, dictate: false, working: false });
    assert_eq!(e.listening.as_ref().unwrap().live, long_ago);
}

/// What a mic heard: `ours` chunks (1.0) over our speech, `guard` (2.0) as
/// it may be heard still, then `next`; each how much like speech it was.
fn tail(ours: &[f32], guard: &[f32], next: &[f32]) -> Tail {
    let mut t = Tail::default();
    ours.iter().for_each(|p| t.hear(true, true, *p, &[1.0; CHUNK]));
    guard.iter().for_each(|p| t.hear(false, true, *p, &[2.0; CHUNK]));
    next.iter().for_each(|p| t.hear(false, false, *p, &[3.0; CHUNK]));
    t
}

/// How many chunks of those are the user's (`Tail::voice`).
fn theirs(t: &Tail) -> (usize, usize) {
    let (voice, over) = t.voice();
    let of = |v: f32| voice.iter().filter(|x| **x == v).count() / CHUNK;
    assert_eq!(of(1.0), over / CHUNK);
    (of(1.0), of(2.0))
}

#[test]
fn a_voice_over_the_end_of_our_speech_is_kept_from_its_start() {
    let (on, off) = (0.9, 0.1);
    let kept = |guard: &[f32], next: &[f32]| theirs(&tail(&[off; 20], guard, next)).1;
    // They began as our speech ended, and went on: from just before that.
    assert_eq!(kept(&[off, off, off, off, on, on, on, on], &[on, on, on, on]), 5);
    // A short pause between words is part of it.
    assert_eq!(kept(&[off, off, on, on, off, off, on, on], &[on, on, off, on]), 7);
    // Our own voice dying away, then nothing, or the user later on.
    assert_eq!(kept(&[on, on, on, on, on, off, off, off], &[off, off, off, off]), 0);
    assert_eq!(kept(&[on, on, on, on, off, off, off, off], &[on, on, on, on]), 0);
    assert_eq!(kept(&[on; 8], &[on, off, off, off]), 0);
    // Asked for very soon: the voice had gone on through the guard.
    assert_eq!(kept(&[off, off, on, on, on, on, on, on], &[on, on]), 7);
    assert_eq!(kept(&[off, off, off, off, off, off, off, on], &[on, on]), 0);
    // Nothing known of what came next.
    assert_eq!(kept(&[on; 8], &[]), 0);
    assert_eq!(kept(&[], &[on; 5]), 0);
}

#[test]
fn a_voice_over_a_short_phrase_of_ours_is_kept_whole() {
    let (on, off) = (0.9, 0.1);
    // A voice all through and on: ours is in there too, which is said.
    assert_eq!(theirs(&tail(&[on; 20], &[on; 8], &[on; 5])), (20, 8));
    // They began after it.
    assert_eq!(theirs(&tail(&[on; 20], &[off, off, off, off, on, on, on, on], &[on; 5])), (0, 5));
    // It was only ours.
    assert_eq!(theirs(&tail(&[on; 20], &[on, on, on, off, off, off, off, off], &[off; 5])), (0, 0));
    // A long reply isn't kept, only what came once it was due to end.
    assert_eq!(theirs(&tail(&[on; FLOOR_CHUNKS * 3], &[on; 8], &[on; 5])), (0, 8));
    // The next phrase starts over.
    let mut t = tail(&[on; 20], &[on; 8], &[on; 5]);
    t.hear(true, true, on, &[1.0; CHUNK]);
    assert_eq!((t.audio.len(), t.probs.len(), t.next.len(), t.ours), (CHUNK, 1, 0, 1));
}

#[test]
fn what_was_over_our_speech_is_soon_forgotten() {
    let mut e = Engine::new(VoiceConfig::default(), |_| {});
    e.begin_listening(Mic::heard(&[]), true, Vec::new(), true, false);
    let l = e.listening.as_mut().unwrap();
    l.ours = Some(("Let me check.".into(), 1000));
    l.unsure = Some(vec!["Let me check.".into()]);
    assert_eq!(l.over_ours(400), Some(("Let me check.", 1000)));
    // They began after it: "Let me know…" is all theirs.
    assert_eq!(l.over_ours(1000), None);
    // It wasn't the user: nor is it over what they say next.
    l.start_over(Gate::new(0.0, near::Voice::default()));
    assert!(l.over_ours(400).is_none() && l.unsure.is_none());
}

#[test]
fn a_nod_to_our_last_word_isnt_a_question() {
    let only = |text: &str, last: &str| only_over(text, &["You have two meetings today.".into(), last.into()], "en");
    let last = "Both of them are online.";
    assert!(only("Mm-hm.", last) && only("Yeah, okay.", last) && only("them are online", last));
    assert!(!only("Yeah, what about Friday?", last) && !only("No, I meant Friday.", last) && !only("Stop.", last));
    // Unless we asked something.
    assert!(!only("Yeah.", "Shall I move one of them?"));
}

#[test]
fn a_follow_up_starts_with_what_was_said_over_our_last_word() {
    let mut e = Engine::new(VoiceConfig::default(), |_| {});
    e.conversation = true;
    let over = |e: &mut Engine<_>, gap: usize| {
        let mut held = Held::new(Mic::heard(&[]));
        held.spoke = true;
        held.after_speech.extend([9.0; CHUNK]);
        e.held = Some(held);
        let mut s = Speaking::new(Player::silent(MIC_RATE));
        s.active = true;
        e.speaking = Some(s);
        let mut audio = vec![1.0; 4 * CHUNK]; // ours, before them
        audio.extend([2.0; 6 * CHUNK]);
        e.barge.over = Some(Over {
            since: Instant::now(),
            audio,
            pre: 4 * CHUNK,
            talked: 6 * CHUNK,
            gap,
            level: Level::default(),
            cut: None,
            check: None,
            short: false,
        });
        e.step_speak();
        assert!(!e.speaking.as_ref().unwrap().active && e.barge.over.is_none());
        let mut early = Early::default();
        assert!(e.take_mic(Some(&mut early)).is_some());
        assert_eq!((early.over, early.unsure), (0, early.audio.len() > CHUNK));
        early.audio
    };
    // All they said, once, and next to nothing of ours.
    let early = over(&mut e, 0);
    assert_eq!(early.len(), 7 * CHUNK);
    assert_eq!(early.iter().filter(|x| **x == 2.0).count(), 6 * CHUNK);
    // Between two words just then, it's no different.
    assert_eq!(over(&mut e, BARGE_ENDED / 2).len(), 7 * CHUNK);
    // They'd stopped before we did.
    assert_eq!(over(&mut e, BARGE_ENDED), [9.0; CHUNK]);
}

#[test]
fn our_own_words_are_left_out_of_what_was_said_over_them() {
    let without = |text, ours| without_ours(text, ours, "en");
    let ours = "Let me check.";
    assert_eq!(without("Let me check. What time is the next train?", ours), "What time is the next train?");
    assert_eq!(without("Me check, what time is it?", ours), "what time is it?");
    assert_eq!(without("What time is it? Let me check.", ours), "What time is it? Let me check.");
    assert_eq!(without("Check the mail, let me know.", ours), "the mail, let me know."); // the price of it
    assert_eq!(without("Let me check.", ours), "");
    assert_eq!(without("...", ours), "");
    assert_eq!(without_ours("Je vérifie. Quelle heure est-il ?", "Je vérifie.", "fr"), "Quelle heure est-il ?");
    assert_eq!(without_ours("我查一下。现在几点？", "我查一下。", "zh"), "现在几点？");
}

/// Questions said by the voices, for the phone's own speech recognition to
/// hear, and what whisper makes of the same recordings (docs/PHONE.md).
/// `FSC_CLIPS=DIR cargo test -p fsc-audio --release -- --ignored phone_clips_`
#[test]
#[ignore]
fn phone_clips_said() {
    const SAID: [&str; 12] = [
        "What's the weather like tomorrow afternoon?",
        "Set a timer for twenty five minutes.",
        "Remind me to call the dentist at half past nine on Thursday.",
        "What did the last commit in the custard fish repository change?",
        "Open Firefox and look up train times to Edinburgh.",
        "Is the nightly backup finished, and did it report any errors?",
        "How much is three hundred and forty euros in Canadian dollars?",
        "Send Marcus a message saying I'm running ten minutes late.",
        "Why does my Python script say module not found?",
        "Turn the music down a little and skip this song.",
        "Which of my downloads are bigger than two gigabytes?",
        "Yes, go ahead.",
    ];
    let dir = std::path::PathBuf::from(std::env::var("FSC_CLIPS").unwrap());
    // Others to say, one a line.
    let say = std::env::var("FSC_CLIPS_SAY").unwrap_or(SAID.join("\n"));
    let env = test_env();
    let mut list = String::new();
    for voice in ["en-M5-supertonic", "en-F1-supertonic", "en-BritishWoman-supertonic", "en-M1-supertonic", "en-NewYorkMan-supertonic"] {
        let mut tts = Tts::load(env, voice, 1.0, false).unwrap();
        for (i, said) in say.lines().enumerate() {
            let mut out = vec![0.0; MIC_RATE as usize / 2];
            io::Resampler::new(supertonic::SAMPLE_RATE, MIC_RATE).push(&tts.synth(said).unwrap(), &mut out);
            out.extend(vec![0.0; MIC_RATE as usize * 3 / 2]);
            let bytes: Vec<u8> = out.iter().flat_map(|s| ((s * 32767.0) as i16).to_le_bytes()).collect();
            let name = format!("{:02}-{}", i + 1, &voice[3..voice.rfind('-').unwrap()]);
            std::fs::write(dir.join(format!("{name}-clean.pcm")), bytes).unwrap();
            list.push_str(&format!("{name}\t{said}\n"));
        }
    }
    std::fs::write(dir.join("said.txt"), list).unwrap();
}

#[test]
#[ignore]
fn phone_clips_heard() {
    let dir = std::path::PathBuf::from(std::env::var("FSC_CLIPS").unwrap());
    let stt = load_stt(&test_cfg());
    let mut clips: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|f| f.unwrap().path()).filter(|p| p.extension().is_some_and(|e| e == "pcm")).collect();
    clips.sort();
    let mut heard = String::new();
    for clip in clips {
        let pcm: Vec<f32> = std::fs::read(&clip).unwrap().as_chunks::<2>().0.iter().map(|b| i16::from_le_bytes(*b) as f32 / 32768.0).collect();
        let t = Instant::now();
        let text = stt.transcribe(&pcm).unwrap();
        heard.push_str(&format!("{}\t{}\t{text}\n", clip.file_stem().unwrap().display(), t.elapsed().as_millis()));
    }
    let model = std::env::var("FSC_TEST_MODEL").unwrap_or("usual".into());
    std::fs::write(dir.join(format!("whisper-{model}.txt")), heard).unwrap();
}

/// How soon Supertonic starts and how fast it goes on, on the graphics and on
/// the CPU, and what memory it takes. `taskset -c 12,13` for a small PC.
/// `cargo test -p fsc-audio --release --features voice-gpu -- --ignored --nocapture supertonic_speed`
#[test]
#[ignore]
fn supertonic_speed() {
    const REPLY: &str = "I looked through the folder, and three files match what you asked for. \
        The newest is the report from last Thursday, which is in your documents. \
        The other two are older drafts, so you can probably delete them. \
        Do you want me to open the report, or should I clean up the drafts first?";
    let used = || std::fs::read_to_string("/proc/self/status").ok().and_then(|s| s.lines().find(|l| l.starts_with("VmRSS"))?.split_whitespace().nth(1)?.parse::<u64>().ok()).unwrap_or(0) / 1024;
    // Seconds of processor time so far, over all cores.
    let cores = || {
        let stat = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
        let after: Vec<&str> = stat.rsplit(')').next().unwrap_or("").split_whitespace().collect();
        [11, 12].iter().filter_map(|i| after.get(*i)?.parse::<f32>().ok()).sum::<f32>() / 100.0
    };
    for m in models::voice_files("en-F5-supertonic").iter().filter(|m| !m.path.exists()) {
        models::download(m, |_, _| {}).unwrap();
    }
    assert!(models::voice_ready("en-F5-supertonic"));
    let mut said: Option<Vec<f32>> = None;
    for gpu in [true, false] {
        if std::env::var("FSC_TEST_ON").is_ok_and(|on| (on == "gpu") != gpu) {
            continue;
        }
        let (before, t) = (used(), Instant::now());
        let mut tts = Tts::load(test_env(), "en-F5-supertonic", 1.0, gpu).unwrap();
        let (on, loaded) = (tts.on(), t.elapsed());
        for go in 0..3 {
            let (t, busy, mut first, mut secs, mut dry, mut parts) = (Instant::now(), cores(), None, 0.0, 0.0f32, 0);
            tts.synth_parts(REPLY, 0.0, |pcm| {
                let now = t.elapsed().as_secs_f32();
                let start = *first.get_or_insert(now);
                // Said so far, had it played since the first part came.
                dry = dry.max(now - start - secs);
                secs += pcm.len() as f32 / 44_100.0;
                parts += 1;
                true
            })
            .unwrap();
            let all = t.elapsed().as_secs_f32();
            println!("{on:?} go {go}: starts after {:.2}s, {secs:.1}s of speech in {all:.2}s ({:.1}x), {parts} parts, longest pause {dry:.2}s, {:.2}s of processor time", first.unwrap(), secs / all, cores() - busy);
        }
        println!("{on:?}: loaded in {loaded:.1?}, {} MB more memory", used().saturating_sub(before));
        // Both make the same of the same noise.
        let pcm = tts.synth("The newest is the report from last Thursday.").unwrap();
        assert!((1.5..5.0).contains(&(pcm.len() as f32 / 44_100.0)), "{} samples", pcm.len());
        if let Some(other) = &said {
            let off = pcm.iter().zip(other).map(|(a, b)| (a - b).powi(2)).sum::<f32>().sqrt() / pcm.iter().map(|a| a * a).sum::<f32>().sqrt();
            println!("off by {off:.4}");
            assert!(off < 0.3, "the graphics and the CPU say it differently: {off}");
        }
        said = Some(pcm);
    }
}

/// A question is transcribed once, from soon after its last word: a second
/// time has to wait for the first, as a GPU can't stop halfway.
#[test]
#[ignore]
fn a_question_is_transcribed_once() {
    let _unpace = pace_if_asked();
    let cfg = test_cfg();
    let env = test_env();
    let (heard, events) = mpsc::channel();
    let mut e = Engine::new(cfg.clone(), move |ev| {
        if let AudioEvent::Transcript(text) = ev {
            let _ = heard.send(text);
        }
    });
    e.stt = Some(Arc::new(load_stt(&cfg)));
    e.vad = Some(Vad::load(env, &models::vad_path()).unwrap());
    e.turn = Some(Arc::new(std::sync::Mutex::new(turn::Turn::load(env).unwrap())));
    let mut tts = Tts::load(env, "en-M5-supertonic", 1.0, false).unwrap();
    let mut more = 0;
    for question in ["What time is it in Paris?", "How long should I boil an egg?", "What's the weather like tomorrow?", "Who wrote the play about the prince of Denmark?", "How far away is the moon?"] {
        let mut audio = vec![0.001; MIC_RATE as usize / 2];
        io::Resampler::new(supertonic::SAMPLE_RATE, MIC_RATE).push(&tts.synth(question).unwrap(), &mut audio);
        audio.truncate(audio.iter().rposition(|v| v.abs() > 0.01).map_or(0, |i| i + 1));
        audio.extend(vec![0.001; MIC_RATE as usize * 4]);
        e.begin_listening(Mic::heard(&[]), false, Vec::new(), true, false);
        let (mut of, mut runs, mut ended) = (None, 0, None);
        for chunk in audio.chunks(MIC_RATE as usize / 50) {
            tick();
            let Some(l) = e.listening.as_mut() else { break };
            l.mic = Mic::heard(chunk);
            ended = Some(l.pcm.len() + chunk.len() - l.last_speech);
            e.step_listen();
            let now = e.listening.as_ref().and_then(|l| l.ahead.as_ref()).map(|a| a.of);
            if now.is_some() && now != of {
                runs += 1;
            }
            of = now.or(of);
        }
        let text = events.try_recv().unwrap_or_default();
        eprintln!("{question:?}: {runs} transcriptions, over {:.2}s after the last word: {text:?}", ended.unwrap_or(0) as f32 / MIC_RATE as f32);
        assert!(!text.is_empty());
        more += runs - 1;
    }
    assert_eq!(more, 0, "transcribed again");
}

/// Said into a phone, as its sound comes in: heard to the end and no
/// further, a pause to think isn't that, and "only when I tap Send" is kept.
/// `cargo test -p fsc-audio --release -- --ignored --nocapture from_afar`
#[test]
#[ignore]
fn heard_from_afar() {
    let cfg = test_cfg();
    let env = test_env();
    let stt = Arc::new(load_stt(&cfg));
    let turn: turn::Shared = Arc::new(Mutex::new(turn::Turn::load(env).unwrap()));
    // (voice, language, what's said with the seconds of quiet after each, ends itself, what's to be in it)
    type Case = (&'static str, &'static str, &'static [(&'static str, f32)], bool, &'static [&'static str]);
    let cases: [Case; 7] = [
        ("en-M1-supertonic", "en-US", &[("What's the capital of France?", 5.0)], true, &["capital of france"]),
        ("en-F1-supertonic", "en-GB", &[("What was the, um,", 1.0), ("cause of the First World War?", 5.0)], true, &["cause of the first world war"]),
        ("en-M1-supertonic", "en", &[("Tell me about Berlin.", 3.0), ("And about Paris.", 3.0)], false, &["berlin", "paris"]),
        ("en-M3-supertonic", "en", &[("Explain how a refrigerator works, and why the back of it gets warm while the inside stays cold.", 5.0)], true, &["refrigerator", "stays cold"]),
        ("de-F2-supertonic", "de-DE", &[("Wie wird das Wetter morgen in Hamburg?", 5.0)], true, &["wetter morgen in hamburg"]),
        ("de-F2-supertonic", "no such language", &[("Wie wird das Wetter morgen in Hamburg?", 5.0)], true, &["wetter morgen in hamburg"]),
        ("", "en", &[("", 12.0)], true, &[]),
    ];
    for (voice, language, parts, ends, want) in cases {
        let mut pcm = vec![0.0; MIC_RATE as usize / 2];
        if !voice.is_empty() {
            let mut tts = Tts::load(env, voice, 1.0, true).unwrap();
            for (text, quiet) in parts {
                let mut rs = io::Resampler::new(supertonic::SAMPLE_RATE, MIC_RATE);
                rs.push(&tts.synth(text).unwrap(), &mut pcm);
                pcm.extend(std::iter::repeat_n(0.0, (quiet * MIC_RATE as f32) as usize));
            }
        } else {
            pcm.resize((parts[0].1 * MIC_RATE as f32) as usize, 0.0);
        }
        let (sound, from) = mpsc::channel();
        let (tell, told) = mpsc::channel();
        let ears = afar::Ears { stt: stt.clone(), turn: Some(turn.clone()), env: env.clone(), pause: 24_000, longest: 60 * 16_000, nobody: 8 * 16_000, phone: Arc::default() };
        ears.start(&models::vad_path(), Afar { language: language.into(), ends, patient: false }, from, Box::new(move |h| drop(tell.send(h))));
        let began = Instant::now();
        // As fast as it's said, a tenth of a second at a time.
        let mut news = Vec::new();
        let mut all = None;
        for some in pcm.chunks(1600) {
            let _ = sound.send(Piece::Sound(some.to_vec()));
            std::thread::sleep(Duration::from_millis(100));
            while let Ok(h) = told.try_recv() {
                news.push(format!("{:.1}s {h:?}", began.elapsed().as_secs_f32()));
                if let HeardAfar::Said(text) = h {
                    all = Some(text);
                }
            }
            if all.is_some() {
                break;
            }
        }
        assert!(ends || all.is_none(), "it ended by itself");
        let _ = sound.send(Piece::End);
        while all.is_none() {
            let h = told.recv_timeout(Duration::from_secs(30)).expect("no end to it");
            news.push(format!("{:.1}s {h:?}", began.elapsed().as_secs_f32()));
            if let HeardAfar::Said(text) = h {
                all = Some(text);
            }
        }
        println!("{voice} ({language}), {:.1}s of sound:", pcm.len() as f32 / 16000.0);
        news.iter().for_each(|n| println!("    {n}"));
        let all = all.unwrap().to_lowercase();
        assert!(want.iter().all(|w| all.contains(w)), "{all:?}");
        assert!(!want.is_empty() || all.is_empty(), "{all:?}");
    }
}

#[test]
fn who_began_it_goes_on_with_it() {
    let by = |woken: bool, likes: &[Option<f32>]| {
        let mut c = Caller::default();
        if woken {
            c.woke();
        }
        likes.iter().for_each(|like| c.asks(Later::ready(*like)));
        c.guest()
    };
    // Begun by the user: only they go on with it, however short what they
    // then say with the talk key.
    assert!(!by(false, &[]) && !by(false, &[Some(0.6)]) && !by(false, &[Some(0.6), None]) && !by(true, &[None]));
    // By someone else, or too briefly to tell, until the user is heard.
    assert!(by(false, &[Some(0.1)]) && by(false, &[None]) && !by(false, &[None, Some(0.6)]));
    // A guest who joins in with the talk key, and the user speaking after one.
    assert!(by(false, &[Some(0.6), Some(0.1)]) && by(true, &[Some(0.1)]) && by(false, &[Some(0.1), Some(0.6)]));

    // A second question while the first is still being compared.
    let (tell, slow) = mpsc::channel();
    let mut c = Caller::default();
    c.asks(Later::spawn("test", move || slow.recv().unwrap()).unwrap());
    c.asks(Later::ready(Some(0.6)));
    assert!(!c.guest(), "the user was heard");
    tell.send(Some(0.1)).unwrap();
    let t = Instant::now();
    while !c.guest() {
        assert!(t.elapsed() < Duration::from_secs(5), "the guest was forgotten");
        std::thread::yield_now();
    }

    let mut e = Engine::new(VoiceConfig::default(), |_| {});
    e.conversation = true;
    e.caller.asks(Later::ready(Some(0.1)));
    assert!(e.caller.guest());
    e.command(Cmd::Conversation(false));
    assert!(!e.caller.guest(), "the next conversation is the user's again");
    // A question that came in after hanging up.
    e.caller.asks(Later::ready(Some(0.1)));
    e.command(Cmd::Conversation(true));
    assert!(!e.caller.guest());

    // What's listened for after the phrase alone wasn't asked with the talk
    // key; a press while it waits for a follow-up is.
    e.begin_listening(Mic::heard(&[]), false, Vec::new(), true, false);
    assert!(e.listening.as_ref().unwrap().pressed);
    e.command(Cmd::Woken);
    assert!(!e.listening.as_ref().unwrap().pressed);
    e.begin_listening(Mic::heard(&[]), true, Vec::new(), true, false);
    assert!(!e.listening.as_ref().unwrap().pressed);
    e.command(Cmd::Listen { follow_up: false, dictate: false, working: false });
    assert!(e.listening.as_ref().unwrap().pressed);
}

/// Someone else than the user asks with the talk key, and goes on. Needs
/// the models and voices of `only_my_voice_wakes_it`.
#[test]
#[ignore]
fn only_my_voice_lets_a_guest_go_on() {
    let _paced = pace_if_asked();
    let cfg = test_cfg();
    let env = test_env();
    let (send, events) = mpsc::channel();
    let mut e = Engine::new(cfg.clone(), move |ev| {
        let _ = send.send(ev);
    });
    e.stt = Some(Arc::new(load_stt(&cfg)));
    e.vad = Some(Vad::load(env, &models::vad_path()).unwrap());
    e.conversation = true;
    let say = |voice: &str, text: &str| {
        let mut tts = Tts::load(env, voice, 1.0, false).unwrap();
        let mut out = vec![0.001; MIC_RATE as usize / 2];
        io::Resampler::new(supertonic::SAMPLE_RATE, MIC_RATE).push(&tts.synth(text).unwrap(), &mut out);
        out.extend(vec![0.001; MIC_RATE as usize * 4]);
        out
    };
    let (user, guest) = ("en-NewYorkMan-supertonic", "en-M2-supertonic");
    let speaker = Arc::new(std::sync::Mutex::new(speaker::Speaker::load(env, &models::speaker_path()).unwrap()));
    let passage = say(
        user,
        "Every morning I make a cup of tea and look out of the window. Some days the garden is full of birds, and some \
         days it rains so hard that I can barely see the fence. I like to plan the day before anyone else is awake: what \
         to cook, who to call, and which jobs can wait until tomorrow.",
    );
    let print = speaker::learn(&mut speaker.lock().unwrap(), &passage).unwrap();
    e.known = Some(Arc::new(speaker::Known { speaker, print }));
    // What was heard of it: nothing if the voice was ignored.
    let ask = |e: &mut Engine<_>, voice: &str, text: &str, follow_up: bool| {
        e.held = None;
        e.begin_listening(Mic::heard(&[]), follow_up, Vec::new(), true, false);
        for chunk in say(voice, text).chunks(MIC_RATE as usize / 50) {
            tick();
            let Some(l) = e.listening.as_mut() else { break };
            l.mic = Mic::heard(chunk);
            e.step_listen();
        }
        e.listening = None;
        events.try_iter().find_map(|ev| if let AudioEvent::Transcript(t) = ev { Some(t) } else { None })
    };
    for (first, second, taken) in [(guest, guest, true), (guest, user, true), (user, guest, false), (user, user, true)] {
        assert!(ask(&mut e, first, "What time is it in Paris right now?", false).is_some(), "the talk key works for anyone");
        for question in ["How long should I boil an egg?", "And what's the weather like there tomorrow?"] {
            let heard = ask(&mut e, second, question, true);
            eprintln!("{first} asked, then {second}: {heard:?}");
            assert_eq!(heard.is_some(), taken);
        }
        e.command(Cmd::Conversation(false));
        e.conversation = true;
    }
}
