//! The computer's end, for trying the phone app before fscd has one.
//!
//!     cargo run --example trial -- FOLDER [--echo] [--relay]
//!
//! Prints the code to give the phone, and answers it with Claude (no tools),
//! or says what it was asked back. `--relay`: only through the relay, as when
//! away from home behind a strict network. FOLDER keeps its key, so the code
//! stays.

use anyhow::{Context, Result};
use fsc_phone::code::{self, Code};
use fsc_phone::message::{self, FromComputer, FromPhone};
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
                let at = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |t| t.as_secs() % 86400);
                println!("{at} s, from {from:?}: {e:#}");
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
    given: watch::Sender<HashMap<u64, Given>>,
}

#[derive(Default)]
struct Given {
    text: String,
    /// `Some(error)` when that was all.
    done: Option<Option<String>>,
}

impl Answers {
    fn start(echo: bool) -> Result<Self> {
        let (ask, mut asked) = mpsc::unbounded_channel::<(u64, String)>();
        let given = watch::Sender::new(HashMap::new());
        let to = given.clone();
        tokio::spawn(async move {
            let mut claude = None;
            while let Some((id, text)) = asked.recv().await {
                println!("asked: {text}");
                if echo {
                    to.send_modify(|g| *g.entry(id).or_default() = Given { text: format!("You said: {text}"), done: Some(None) });
                    continue;
                }
                if claude.is_none() {
                    claude = Claude::start().inspect_err(|e| println!("{e:#}")).ok();
                }
                let answered = match &mut claude {
                    Some(c) => c.answer(id, &text, &to).await,
                    None => Err(anyhow::anyhow!("Claude couldn't be started")),
                };
                if let Err(e) = answered {
                    println!("{e:#}");
                    claude = None;
                    to.send_modify(|g| g.entry(id).or_default().done = Some(Some(e.to_string())));
                }
            }
        });
        Ok(Self { ask, given })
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
    message::write(&mut to, &FromComputer::Welcome { name }).await?;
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
    let mut telling: Option<(u64, usize)> = None;
    loop {
        tokio::select! {
            m = hearing.recv() => match m {
                None => break,
                Some(FromPhone::Ask { id, text, have }) => {
                    message::write(&mut to, &FromComputer::Got { id }).await?;
                    telling = Some((id, have));
                    let mut new = false;
                    answers.given.send_modify(|g| {
                        g.entry(id).or_insert_with(|| {
                            new = true;
                            Given::default()
                        });
                    });
                    if new {
                        answers.ask.send((id, text))?;
                    } else {
                        println!("asked again, with {have} letters");
                    }
                }
                Some(FromPhone::Ping { id }) => message::write(&mut to, &FromComputer::Pong { id }).await?,
                Some(FromPhone::Stop) => telling = None,
                Some(FromPhone::Hello { .. }) => {}
            },
            _ = given.changed() => {}
        }
        let Some((id, have)) = telling else { continue };
        let (more, done) = given.borrow_and_update().get(&id).map(|g| (g.text.chars().skip(have).collect::<String>(), g.done.clone())).unwrap_or_default();
        if !more.is_empty() {
            telling = Some((id, have + more.chars().count()));
            message::write(&mut to, &FromComputer::Text { id, text: more }).await?;
        }
        if let Some(error) = done {
            telling = None;
            message::write(&mut to, &FromComputer::Done { id, error }).await?;
        }
    }
    println!("the phone left");
    Ok(())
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

    async fn answer(&mut self, id: u64, text: &str, to: &watch::Sender<HashMap<u64, Given>>) -> Result<()> {
        let at = Instant::now();
        let line = serde_json::json!({ "type": "user", "message": { "role": "user", "content": text } });
        self.input.write_all(format!("{line}\n").as_bytes()).await?;
        self.input.flush().await?;
        let mut first = true;
        while let Some(line) = self.lines.next_line().await? {
            let Ok(v) = serde_json::from_str::<serde_json::Value>(&line) else { continue };
            if let Some(more) = v["event"]["delta"]["text"].as_str() {
                if std::mem::take(&mut first) {
                    println!("first words after {} ms", at.elapsed().as_millis());
                }
                to.send_modify(|g| g.entry(id).or_default().text.push_str(more));
            } else if v["type"] == "result" {
                println!("answered after {} ms", at.elapsed().as_millis());
                let error = (v["is_error"] == true).then(|| v["result"].as_str().unwrap_or("Claude failed").to_string());
                to.send_modify(|g| g.entry(id).or_default().done = Some(error));
                return Ok(());
            }
        }
        anyhow::bail!("Claude stopped")
    }
}
