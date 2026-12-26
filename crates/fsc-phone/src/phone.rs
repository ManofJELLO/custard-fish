//! The phone's end. The app makes one `Phone`, says which computer to call,
//! and hears what happens through its `Listener`.

use anyhow::{Context, Result, bail};
use iroh::endpoint::{Connection, presets};
use iroh::{Endpoint, SecretKey};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::BufReader;
use tokio::sync::mpsc;

use crate::code::Code;
use crate::message::{self, FromComputer, FromPhone};

/// Called from one of `Phone`'s own threads.
#[uniffi::export(with_foreign)]
pub trait Listener: Send + Sync {
    fn heard(&self, event: Event);
}

#[derive(Debug, Clone, PartialEq, uniffi::Enum)]
pub enum Event {
    Connecting,
    /// `took_ms`: from asking to connect until it was ready.
    Connected { computer: String, took_ms: u64 },
    /// The connection now goes `directly`, or through a relay.
    Way { directly: bool, round_trip_ms: u64 },
    Text { id: u64, text: String },
    Done { id: u64, error: Option<String> },
    /// It isn't connected, and why.
    Lost { why: String },
}

#[derive(uniffi::Object)]
pub struct Phone {
    runtime: tokio::runtime::Runtime,
    listener: Arc<dyn Listener>,
    dir: PathBuf,
    name: String,
    /// To the connection there is, if any.
    say: Mutex<Option<mpsc::UnboundedSender<FromPhone>>>,
    /// Kept between connections: starting it takes a while.
    endpoint: Arc<tokio::sync::OnceCell<Endpoint>>,
    asked: AtomicU64,
}

#[uniffi::export]
impl Phone {
    /// `dir`: a folder only this app can read, for its key. `name`: what the
    /// computer is to call this phone.
    #[uniffi::constructor]
    pub fn new(dir: String, name: String, listener: Arc<dyn Listener>) -> Arc<Self> {
        let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build();
        Arc::new(Self {
            runtime: runtime.expect("no threads left"),
            listener,
            dir: dir.into(),
            name,
            say: Mutex::default(),
            endpoint: Arc::default(),
            asked: AtomicU64::new(0),
        })
    }

    /// Connect to the computer in this code, unless it's connected already.
    pub fn connect(&self, code: String) {
        let mut say = self.say.lock().unwrap();
        if say.as_ref().is_some_and(|s| !s.is_closed()) {
            return;
        }
        let (tx, rx) = mpsc::unbounded_channel();
        *say = Some(tx);
        let (listener, dir, name, endpoint) = (self.listener.clone(), self.dir.clone(), self.name.clone(), self.endpoint.clone());
        self.runtime.spawn(async move {
            listener.heard(Event::Connecting);
            let why = match talk(&code, dir, name, &endpoint, rx, &listener).await {
                Ok(()) => "the computer closed the connection".into(),
                Err(e) => format!("{e:#}"),
            };
            listener.heard(Event::Lost { why });
        });
    }

    /// Ask, even while still connecting: it goes once that's done. Returns
    /// the question's number, or `None` if there's no connection.
    pub fn ask(&self, text: String) -> Option<u64> {
        let id = self.asked.fetch_add(1, Ordering::Relaxed) + 1;
        self.send(FromPhone::Ask { id, text }).then_some(id)
    }

    pub fn stop(&self) {
        self.send(FromPhone::Stop);
    }

    pub fn disconnect(&self) {
        self.say.lock().unwrap().take();
    }
}

impl Phone {
    fn send(&self, message: FromPhone) -> bool {
        self.say.lock().unwrap().as_ref().is_some_and(|s| s.send(message).is_ok())
    }
}

/// This phone's own key, which is how the computer knows it again.
fn key(dir: &std::path::Path) -> Result<SecretKey> {
    let file = dir.join("phone.key");
    if let Ok(bytes) = std::fs::read(&file)
        && let Ok(bytes) = <[u8; 32]>::try_from(&bytes[..])
    {
        return Ok(SecretKey::from_bytes(&bytes));
    }
    let key = SecretKey::generate();
    std::fs::write(&file, key.to_bytes()).context("couldn't keep this phone's key")?;
    Ok(key)
}

const REACH: Duration = Duration::from_secs(15);

/// Connect, and pass messages both ways until it ends.
async fn talk(
    code: &str,
    dir: PathBuf,
    name: String,
    endpoint: &tokio::sync::OnceCell<Endpoint>,
    mut say: mpsc::UnboundedReceiver<FromPhone>,
    listener: &Arc<dyn Listener>,
) -> Result<()> {
    let began = Instant::now();
    let code: Code = code.parse()?;
    let endpoint = endpoint
        .get_or_try_init(|| async { anyhow::Ok(Endpoint::builder(presets::N0).secret_key(key(&dir)?).bind().await?) })
        .await?;
    let connection = tokio::time::timeout(REACH, endpoint.connect(code.computer, crate::ALPN))
        .await
        .context("the computer can't be reached: is it awake, with Custard Fish running?")??;
    let (mut to, from) = connection.open_bi().await?;
    let mut from = BufReader::new(from);
    message::write(&mut to, &FromPhone::Hello { secret: Some(code.secret_text()), name }).await?;
    let computer = match message::read(&mut from).await? {
        Some(FromComputer::Welcome { name }) => name,
        Some(FromComputer::Refused) => bail!("the computer doesn't know this phone"),
        _ => bail!("the computer didn't answer"),
    };
    listener.heard(Event::Connected { computer, took_ms: began.elapsed().as_millis() as u64 });
    let ways = tokio::spawn(watch_way(connection.clone(), listener.clone()));
    let writes = async {
        while let Some(m) = say.recv().await {
            message::write(&mut to, &m).await?;
        }
        // `disconnect`.
        anyhow::Ok(())
    };
    let reads = async {
        while let Some(m) = message::read(&mut from).await? {
            match m {
                FromComputer::Text { id, text } => listener.heard(Event::Text { id, text }),
                FromComputer::Done { id, error } => listener.heard(Event::Done { id, error }),
                FromComputer::Welcome { .. } | FromComputer::Refused | FromComputer::Pong { .. } => {}
            }
        }
        anyhow::Ok(())
    };
    let ended = tokio::select! {
        r = writes => r,
        r = reads => r,
    };
    ways.abort();
    connection.close(0u32.into(), b"bye");
    ended
}

/// Say which way the connection goes, whenever that changes.
async fn watch_way(connection: Connection, listener: Arc<dyn Listener>) {
    let mut last = None;
    loop {
        let now = connection.paths().iter().find(|p| p.is_selected()).map(|p| (p.is_ip(), p.rtt()));
        if let Some((directly, rtt)) = now
            && last != Some(directly)
        {
            last = Some(directly);
            listener.heard(Event::Way { directly, round_trip_ms: rtt.as_millis() as u64 });
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
}
