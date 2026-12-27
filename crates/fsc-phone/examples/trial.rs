//! The computer's end, for trying the phone app before fscd has one.
//!
//!     cargo run --example trial -- FOLDER [--echo] [--relay]
//!
//! Prints the code to give the phone, and answers it with Claude (no tools),
//! or says what it was asked back. Lends its voices to the phone. `--relay`: only through the relay, as when
//! away from home behind a strict network. FOLDER keeps its key, so the code
//! stays.

use anyhow::{Context, Result};
use fsc_phone::code::{self, Code};
use base64::Engine;
use fsc_phone::message::{self, FromComputer, FromPhone, Voice};
use fsc_phone::sound::Packer;
use iroh::endpoint::{Incoming, presets};
use iroh::{Endpoint, SecretKey};
use std::collections::HashMap;
use std::process::Stdio;
use std::sync::Arc;
use std::time::Instant;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::{mpsc, watch};

const PERSONA: &str = "You are Custard Fish, a voice assistant. What you write is read aloud by a phone, so answer in one to three short, plain sentences, with no lists, headings or Markdown.";

#[tokio::main]
async fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let dir = std::path::PathBuf::from(args.next().context("which folder?")?);
    let (mut echo, mut relay) = (false, false);
    for a in args {
        match a.as_str() {
            "--echo" => echo = true,
            "--relay" => relay = true,
            _ => anyhow::bail!("{a}?"),
        }
    }
    std::fs::create_dir_all(&dir)?;
    let file = dir.join("computer.key");
    let kept = std::fs::read(&file).ok().filter(|b| b.len() == 48);
    let (key, code) = match kept {
        Some(b) => {
            let key = SecretKey::from_bytes(b[..32].try_into()?);
            let code = Code { computer: key.public(), secret: b[32..].try_into()? };
            (key, code)
        }
        None => {
            let key = SecretKey::generate();
            let code = Code::new(key.public())?;
            write_private(&file, &[&key.to_bytes()[..], &code.secret[..]].concat())?;
            (key, code)
        }
    };
    let mut builder = Endpoint::builder(presets::N0).secret_key(key).alpns(vec![fsc_phone::ALPN.to_vec()]);
    if relay {
        builder = builder.clear_ip_transports();
    }
    let endpoint = builder.bind().await?;
    write_private(&dir.join("code"), code.to_string().as_bytes())?;
    endpoint.online().await;
    println!("ready; the code is in {}", dir.join("code").display());
    let answers = Arc::new(Answers::start(echo)?);
    while let Some(incoming) = endpoint.accept().await {
        let secret = code.secret_text();
        let answers = answers.clone();
        tokio::spawn(async move {
            let from = incoming.remote_addr();
            if let Err(e) = serve(incoming, secret, &answers).await {
                println!("{} from {from:?}: {e:#}", clock());
            }
        });
    }
    Ok(())
}

fn write_private(file: &std::path::Path, what: &[u8]) -> Result<()> {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;
    std::fs::OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).open(file)?.write_all(what)?;
    Ok(())
}

/// The answers so far. They go on when the phone's connection breaks, and it
/// asks for the rest over the next one.
struct Answers {
    ask: mpsc::UnboundedSender<(u64, String)>,
    say: Sayer,
    given: watch::Sender<HashMap<u64, Given>>,
}

/// What's to be said in one of the computer's voices.
type Sayer = std::sync::mpsc::Sender<(u64, Say)>;

enum Say {
    Text(String),
    /// That's all of it; `error` is for `Done`.
    End(Option<String>),
}

/// The computer's voices, to lend to a phone.
const VOICES: [(&str, &str); 3] = [("en_GB-alan-medium", "Alan"), ("en-F5-supertonic", "Supertonic F5"), ("en-M5-supertonic", "Supertonic M5")];

#[derive(Default)]
struct Given {
    text: String,
    /// The voice to say it with, and the Opus packets so far, in base64.
    voice: Option<String>,
    sound: Vec<String>,
    /// The phone doesn't want it any more.
    stopped: bool,
    /// `Some(error)` when that was all.
    done: Option<Option<String>>,
}

type AllGiven = watch::Sender<HashMap<u64, Given>>;

/// Says it all in turn, on a thread of its own.
fn speak(todo: std::sync::mpsc::Receiver<(u64, Say)>, given: AllGiven) {
    let mut voices: HashMap<String, fsc_audio::Aloud> = HashMap::new();
    // Beforehand, or the first answer waits for it.
    for (name, _) in VOICES {
        match fsc_audio::Aloud::load(name, 1.0, false) {
            Ok(v) => drop(voices.insert(name.into(), v)),
            Err(e) => println!("{name}: {e:#}"),
        }
    }
    println!("{} voices are ready", voices.len());
    let mut packer: Option<(u64, Packer, Instant, f32)> = None;
    for (id, say) in todo {
        let (voice, stopped) = given.borrow().get(&id).map(|g| (g.voice.clone(), g.stopped)).unwrap_or_default();
        let add = |packets: Vec<Vec<u8>>| {
            given.send_modify(|g| g.entry(id).or_default().sound.extend(packets.iter().map(|p| base64::engine::general_purpose::STANDARD.encode(p))));
        };
        let said = (|| match (&say, voice) {
            (Say::Text(text), Some(name)) if !stopped => {
                let at = Instant::now();
                let voice = voices.get_mut(&name).with_context(|| format!("no voice {name}"))?;
                let rate = voice.sample_rate();
                if packer.as_ref().is_none_or(|p| p.0 != id) {
                    packer = Some((id, Packer::new(rate)?, Instant::now(), 0.0));
                }
                let (_, packer, began, seconds) = packer.as_mut().context("no packer")?;
                let mut first = true;
                voice.say(text, (*seconds - began.elapsed().as_secs_f32()).max(0.0), |pcm| {
                    if std::mem::take(&mut first) {
                        println!("{name}: sound after {} ms", at.elapsed().as_millis());
                    }
                    *seconds += pcm.len() as f32 / rate as f32;
                    // A bit at a time: the first is on its way while the rest is packed.
                    let wanted = || given.borrow().get(&id).is_none_or(|g| !g.stopped);
                    pcm.chunks(rate as usize / 5).all(|some| wanted() && packer.push(some).map(add).is_ok())
                })
            }
            (Say::End(_), Some(_)) => match packer.as_mut().filter(|p| p.0 == id) {
                Some(p) => p.1.finish().map(add),
                None => Ok(()),
            },
            _ => Ok(()),
        })();
        if let Err(e) = said {
            println!("no sound: {e:#}");
        }
        if let Say::End(error) = say {
            given.send_modify(|g| g.entry(id).or_default().done = Some(error));
        }
    }
}

/// Where the first sentence in `text` ends, if one does.
fn sentence(text: &str) -> Option<usize> {
    text.char_indices().zip(text.chars().skip(1)).find(|((_, c), next)| matches!(c, '.' | '!' | '?') && next.is_whitespace()).map(|((i, _), _)| i + 1)
}

impl Answers {
    fn start(echo: bool) -> Result<Self> {
        let (ask, mut asked) = mpsc::unbounded_channel::<(u64, String)>();
        let given = watch::Sender::new(HashMap::new());
        let (say, todo) = std::sync::mpsc::channel();
        let (to, sayer) = (given.clone(), say.clone());
        std::thread::spawn(move || speak(todo, to));
        let to = given.clone();
        tokio::spawn(async move {
            let mut claude = None;
            while let Some((id, text)) = asked.recv().await {
                println!("{} asked: {text}", clock());
                if to.borrow().get(&id).is_some_and(|g| g.stopped) {
                    println!("not wanted any more");
                    let _ = sayer.send((id, Say::End(None)));
                    continue;
                }
                if echo {
                    let text = format!("You said: {text}");
                    to.send_modify(|g| g.entry(id).or_default().text = text.clone());
                    let _ = sayer.send((id, Say::Text(text)));
                    let _ = sayer.send((id, Say::End(None)));
                    continue;
                }
                if claude.is_none() {
                    claude = Claude::start().inspect_err(|e| println!("{e:#}")).ok();
                }
                let answered = match &mut claude {
                    Some(c) => c.answer(id, &text, &to, &sayer).await,
                    None => Err(anyhow::anyhow!("Claude couldn't be started")),
                };
                if let Err(e) = answered {
                    println!("{e:#}");
                    claude = None;
                    let _ = sayer.send((id, Say::End(Some(e.to_string()))));
                }
            }
        });
        Ok(Self { ask, say, given })
    }
}

impl Answers {
    /// Whether it wasn't asked before.
    fn new_one(&self, id: u64, voice: Option<String>) -> bool {
        let mut new = false;
        self.given.send_modify(|g| {
            g.entry(id).or_insert_with(|| {
                new = true;
                Given { voice, ..Default::default() }
            });
        });
        new
    }
}

async fn serve(incoming: Incoming, secret: String, answers: &Answers) -> Result<()> {
    let connection = incoming.await?;
    let (mut to, from) = connection.accept_bi().await?;
    let mut from = BufReader::new(from);
    match message::read(&mut from).await? {
        Some(FromPhone::Hello { secret: Some(s), name }) if code::same(&s, &secret) => println!("{name} connected"),
        _ => {
            message::write(&mut to, &FromComputer::Refused).await?;
            to.finish()?;
            connection.closed().await;
            anyhow::bail!("refused {}", connection.remote_id().fmt_short());
        }
    }
    let name = std::fs::read_to_string("/etc/hostname").unwrap_or_default().trim().to_string();
    let voices = VOICES.iter().map(|(id, name)| Voice { id: (*id).into(), name: (*name).into() }).collect();
    message::write(&mut to, &FromComputer::Welcome { name, voices }).await?;
    // Read apart: a read given up halfway would lose half a line.
    let (heard, mut hearing) = mpsc::unbounded_channel();
    tokio::spawn(async move {
        while let Ok(Some(m)) = message::read::<FromPhone>(&mut from).await {
            if heard.send(m).is_err() {
                break;
            }
        }
    });
    let mut given = answers.given.subscribe();
    // The question it waits for, and how much of the answer it has.
    let mut telling: Option<(u64, usize, usize)> = None;
    loop {
        tokio::select! {
            m = hearing.recv() => match m {
                None => break,
                Some(FromPhone::Ask { id, text, have, voice, heard }) => {
                    message::write(&mut to, &FromComputer::Got { id }).await?;
                    telling = Some((id, have, heard));
                    if answers.new_one(id, voice) {
                        answers.ask.send((id, text))?;
                    } else {
                        println!("asked again, with {have} letters and {heard} packets");
                    }
                }
                Some(FromPhone::Say { id, text, voice, heard }) => {
                    message::write(&mut to, &FromComputer::Got { id }).await?;
                    telling = Some((id, 0, heard));
                    if answers.new_one(id, Some(voice)) {
                        answers.say.send((id, Say::Text(text)))?;
                        answers.say.send((id, Say::End(None)))?;
                    }
                }
                Some(FromPhone::Ping { id }) => message::write(&mut to, &FromComputer::Pong { id }).await?,
                Some(FromPhone::Stop) => if let Some((id, ..)) = telling.take() {
                    answers.given.send_modify(|g| g.entry(id).or_default().stopped = true);
                },
                Some(FromPhone::Hello { .. }) => {}
            },
            _ = given.changed() => {}
        }
        let Some((id, have, heard)) = telling else { continue };
        let (more, sound, done) = given
            .borrow_and_update()
            .get(&id)
            .map(|g| (g.text.chars().skip(have).collect::<String>(), g.sound[heard.min(g.sound.len())..].to_vec(), g.done.clone()))
            .unwrap_or_default();
        telling = Some((id, have + more.chars().count(), heard + sound.len()));
        if !more.is_empty() {
            message::write(&mut to, &FromComputer::Text { id, text: more }).await?;
        }
        // (A second at a time: no line too long.)
        for packets in sound.chunks(50) {
            message::write(&mut to, &FromComputer::Sound { id, packets: packets.to_vec() }).await?;
        }
        if let Some(error) = done {
            telling = None;
            message::write(&mut to, &FromComputer::Done { id, error }).await?;
        }
    }
    println!("the phone left");
    Ok(())
}

/// The time of day, in UTC.
fn clock() -> String {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
    let s = t.as_secs() % 86400;
    format!("{:02}:{:02}:{:02}.{:03}", s / 3600, s / 60 % 60, s % 60, t.subsec_millis())
}

struct Claude {
    _child: tokio::process::Child,
    input: tokio::process::ChildStdin,
    lines: tokio::io::Lines<BufReader<tokio::process::ChildStdout>>,
}

impl Claude {
    fn start() -> Result<Self> {
        let mut child = tokio::process::Command::new("claude")
            .args(["-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose"])
            .args(["--include-partial-messages", "--no-session-persistence", "--tools", "", "--strict-mcp-config"])
            .args(["--setting-sources", "", "--model", "sonnet", "--system-prompt", PERSONA])
            .current_dir(std::env::temp_dir())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .context("couldn't start claude")?;
        let input = child.stdin.take().context("no way in")?;
        let lines = BufReader::new(child.stdout.take().context("no way out")?).lines();
        Ok(Self { _child: child, input, lines })
    }

    async fn answer(&mut self, id: u64, text: &str, to: &AllGiven, say: &Sayer) -> Result<()> {
        let mut unsaid = String::new();
        let at = Instant::now();
        let line = serde_json::json!({ "type": "user", "message": { "role": "user", "content": text } });
        self.input.write_all(format!("{line}\n").as_bytes()).await?;
        self.input.flush().await?;
        let mut first = true;
        let mut given = to.subscribe();
        let mut stopped = false;
        loop {
            let line = tokio::select! {
                line = self.lines.next_line() => Some(line?),
                () = async { drop(given.wait_for(|g| g.get(&id).is_some_and(|g| g.stopped)).await) }, if !stopped => None,
            };
            let Some(line) = line else {
                // They went on talking, or pressed the button.
                stopped = true;
                println!("stopped after {} ms", at.elapsed().as_millis());
                let line = serde_json::json!({ "type": "control_request", "request_id": format!("stop-{id}"), "request": { "subtype": "interrupt" } });
                self.input.write_all(format!("{line}\n").as_bytes()).await?;
                self.input.flush().await?;
                continue;
            };
            let Some(line) = line else { break };
            let Ok(v) = serde_json::from_str::<serde_json::Value>(&line) else { continue };
            if let Some(more) = v["event"]["delta"]["text"].as_str() {
                if std::mem::take(&mut first) {
                    println!("first words after {} ms", at.elapsed().as_millis());
                }
                to.send_modify(|g| g.entry(id).or_default().text.push_str(more));
                unsaid.push_str(more);
                while let Some(end) = sentence(&unsaid) {
                    say.send((id, Say::Text(unsaid.drain(..end).collect())))?;
                }
            } else if v["type"] == "result" {
                println!("answered after {} ms", at.elapsed().as_millis());
                let error = (v["is_error"] == true && !stopped).then(|| v["result"].as_str().unwrap_or("Claude failed").to_string());
                say.send((id, Say::Text(unsaid)))?;
                say.send((id, Say::End(error)))?;
                return Ok(());
            }
        }
        anyhow::bail!("Claude stopped")
    }
}
