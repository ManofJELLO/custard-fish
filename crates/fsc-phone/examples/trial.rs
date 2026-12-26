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
use std::process::Stdio;
use std::time::Instant;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::mpsc;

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
    while let Some(incoming) = endpoint.accept().await {
        let secret = code.secret_text();
        tokio::spawn(async move {
            let from = incoming.remote_addr();
            if let Err(e) = serve(incoming, secret, echo).await {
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

async fn serve(incoming: Incoming, secret: String, echo: bool) -> Result<()> {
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
    let (say, mut said) = mpsc::unbounded_channel();
    let writing = tokio::spawn(async move {
        while let Some(m) = said.recv().await {
            message::write(&mut to, &m).await?;
        }
        anyhow::Ok(())
    });
    let mut claude = if echo { None } else { Some(Claude::start(say.clone())?) };
    while let Some(m) = message::read(&mut from).await? {
        match m {
            FromPhone::Ask { id, text } => {
                println!("asked: {text}");
                match &mut claude {
                    Some(c) => c.ask(id, &text).await?,
                    None => {
                        say.send(FromComputer::Text { id, text: format!("You said: {text}") })?;
                        say.send(FromComputer::Done { id, error: None })?;
                    }
                }
            }
            FromPhone::Ping { id } => say.send(FromComputer::Pong { id })?,
            FromPhone::Stop | FromPhone::Hello { .. } => {}
        }
    }
    println!("the phone left");
    writing.abort();
    Ok(())
}

struct Claude {
    _child: tokio::process::Child,
    input: tokio::process::ChildStdin,
    asked: std::sync::Arc<std::sync::Mutex<(u64, Instant)>>,
}

impl Claude {
    fn start(say: mpsc::UnboundedSender<FromComputer>) -> Result<Self> {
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
        let mut lines = BufReader::new(child.stdout.take().context("no way out")?).lines();
        let asked = std::sync::Arc::new(std::sync::Mutex::new((0, Instant::now())));
        let now = asked.clone();
        tokio::spawn(async move {
            let mut first = true;
            while let Ok(Some(line)) = lines.next_line().await {
                let Ok(v) = serde_json::from_str::<serde_json::Value>(&line) else { continue };
                let (id, at) = *now.lock().unwrap();
                if let Some(text) = v["event"]["delta"]["text"].as_str() {
                    if std::mem::take(&mut first) {
                        println!("first words after {} ms", at.elapsed().as_millis());
                    }
                    let _ = say.send(FromComputer::Text { id, text: text.into() });
                } else if v["type"] == "result" {
                    first = true;
                    let error = (v["is_error"] == true).then(|| v["result"].as_str().unwrap_or("Claude failed").to_string());
                    println!("answered after {} ms", at.elapsed().as_millis());
                    let _ = say.send(FromComputer::Done { id, error });
                }
            }
        });
        Ok(Self { _child: child, input, asked })
    }

    async fn ask(&mut self, id: u64, text: &str) -> Result<()> {
        *self.asked.lock().unwrap() = (id, Instant::now());
        let line = serde_json::json!({ "type": "user", "message": { "role": "user", "content": text } });
        self.input.write_all(format!("{line}\n").as_bytes()).await?;
        self.input.flush().await?;
        Ok(())
    }
}
