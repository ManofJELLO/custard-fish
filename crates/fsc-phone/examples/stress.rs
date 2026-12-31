//! Both ends of the link over a network that's bad on purpose: slow, losing
//! packets, and gone for seconds in the middle of answers. Every answer has to
//! arrive whole, and every question to be asked once. In a network of its own,
//! as nobody else's should be broken (needs iroh's `iroh-relay`):
//!
//!     cargo build -p fsc-phone --example stress
//!     unshare -rn target/debug/examples/stress RELAY-PROGRAM [ROUNDS]

use anyhow::{Context, Result, ensure};
use fsc_phone::computer::{Computer, Heard, Host, Id};
use fsc_phone::message::Voice;
use fsc_phone::phone::{Event, Listener, Phone, Why};
use fsc_phone::sound::Packer;
use std::collections::HashMap;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use std::time::{Duration, Instant};

const VOICE: &str = "en-F5-supertonic";

fn ms(n: u64) -> Duration {
    Duration::from_millis(n)
}

/// The pieces of the answer to "NUMBER PIECES EVERY-MS": each other, and not
/// all of them ASCII.
fn pieces(question: &str) -> Vec<String> {
    let n: Vec<usize> = question.split(' ').map(|n| n.parse().unwrap()).collect();
    (0..n[1]).map(|k| format!("Wörter {}/{k} – ça va. ", n[0])).collect()
}

/// An agent that answers in pieces.
#[derive(Default)]
struct Agent {
    computer: OnceLock<Computer>,
    asked: Mutex<HashMap<Id, usize>>,
    allowed: Mutex<HashMap<String, tokio::sync::oneshot::Sender<bool>>>,
    stopped: AtomicUsize,
}

struct Desk(Arc<Agent>);

impl Host for Desk {
    fn voices(&self, _: &str) -> Vec<Voice> {
        vec![Voice { id: VOICE.into(), name: "F5".into() }]
    }

    fn heard(&self, what: Heard) {
        let a = self.0.clone();
        match what {
            Heard::Ask { id, text, voice, .. } => {
                *a.asked.lock().unwrap().entry(id).or_default() += 1;
                tokio::spawn(async move {
                    let computer = a.computer.get().unwrap();
                    let every = ms(text.rsplit(' ').next().unwrap().parse().unwrap());
                    let all = pieces(&text);
                    let mut packer = Packer::new(48000).unwrap();
                    for (k, piece) in all.iter().enumerate() {
                        computer.text(id, piece);
                        if voice.is_some() {
                            computer.sound(id, &packer.push(&[0.1; 960]).unwrap());
                        }
                        if id.number % 7 == 0 && k == all.len() / 2 {
                            let (tell, told) = tokio::sync::oneshot::channel();
                            let ask = format!("ask {}", id.number);
                            a.allowed.lock().unwrap().insert(ask.clone(), tell);
                            computer.permission(id, &ask, "May I run a command?", "ls");
                            if !told.await.unwrap_or(false) {
                                return computer.done(id, Some("refused".into()));
                            }
                            computer.permission_closed(id, &ask);
                        }
                        if !every.is_zero() {
                            tokio::time::sleep(every).await;
                        }
                    }
                    computer.done(id, None);
                });
            }
            Heard::Answer { ask, allow, .. } => {
                if let Some(tell) = a.allowed.lock().unwrap().remove(&ask) {
                    let _ = tell.send(allow);
                }
            }
            Heard::Stop(_) => {
                a.stopped.fetch_add(1, Ordering::Relaxed);
            }
            _ => {}
        }
    }
}

struct Tell(mpsc::Sender<Event>);

impl Listener for Tell {
    fn heard(&self, event: Event) {
        let _ = self.0.send(event);
    }
}

/// How the network is from now on (`tc`'s netem). Everything here goes over `lo`.
fn network(how: &str) -> Result<()> {
    let args = format!("qdisc replace dev lo root netem {how}");
    ensure!(Command::new("tc").args(args.split(' ')).status()?.success(), "tc {args}");
    Ok(())
}

const GOOD: &str = "delay 1ms";
const MOBILE: &str = "delay 45ms 15ms loss 2%";
const GONE: &str = "loss 100%";

/// What this process holds: memory (KB), threads, open files.
fn holds() -> String {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let of = |name: &str| status.lines().find_map(|l| l.strip_prefix(name)).unwrap().trim().to_string();
    format!("{} of memory, {} threads, {} files", of("VmRSS:"), of("Threads:"), std::fs::read_dir("/proc/self/fd").unwrap().count())
}

/// Bytes over `lo` so far.
fn sent() -> u64 {
    let all = std::fs::read_to_string("/proc/net/dev").unwrap();
    all.lines().find_map(|l| l.trim().strip_prefix("lo:")).unwrap().split_whitespace().nth(8).unwrap().parse().unwrap()
}

/// What happens to the line in the middle of an answer.
#[derive(Debug, Clone, Copy)]
enum Trouble {
    None,
    Gone(u64),
    /// Android says that the network is another one.
    Changed,
    /// The app is closed and opened again.
    Closed,
}

struct Rig {
    agent: Arc<Agent>,
    phone: Arc<Phone>,
    events: mpsc::Receiver<Event>,
    code: String,
    n: usize,
}

struct Got {
    text: String,
    sound: usize,
    lost: Option<Why>,
    id: u64,
    first: Duration,
}

impl Rig {
    /// Ask for so many pieces, one every so many ms, and break the line 0.1 s
    /// after the first of them.
    fn ask(&mut self, count: usize, every: u64, voice: bool, trouble: Trouble, then: &str) -> Result<(String, Got)> {
        self.n += 1;
        let question = format!("{} {count} {every}", self.n);
        let id = self.phone.ask(question.clone(), voice.then(|| VOICE.into()), false, false, true, None);
        let got = self.hear(id, trouble, then)?;
        Ok((question, got))
    }

    fn hear(&mut self, id: u64, trouble: Trouble, then: &str) -> Result<Got> {
        let began = Instant::now();
        let mut got = Got { text: String::new(), sound: 0, lost: None, id, first: Duration::ZERO };
        loop {
            match self.events.recv_timeout(ms(120_000)).context("nothing came of it")? {
                Event::Text { id: i, text } if i == id => {
                    if got.text.is_empty() {
                        got.first = began.elapsed();
                        std::thread::sleep(ms(100));
                        match trouble {
                            Trouble::None => {}
                            Trouble::Gone(for_ms) => {
                                network(GONE)?;
                                std::thread::sleep(ms(for_ms));
                                network(then)?;
                            }
                            Trouble::Changed => self.phone.network_changed(),
                            Trouble::Closed => {
                                self.phone.disconnect();
                                std::thread::sleep(ms(300));
                                self.phone.connect(self.code.clone(), "en-US".into());
                            }
                        }
                    }
                    got.text += &text;
                }
                Event::Sound { id: i, pcm } if i == id => got.sound += pcm.len() / 1920,
                Event::Permission { id: i, ask, .. } if i == id => self.phone.answer(ask, true),
                Event::Done { id: i, lost, error } if i == id => {
                    ensure!(error.is_none(), "{error:?}");
                    got.lost = lost;
                    return Ok(got);
                }
                _ => {}
            }
        }
    }

    fn whole(&self, question: &str, got: &Got, voice: bool) -> Result<()> {
        let all = pieces(question);
        ensure!(got.lost.is_none(), "lost: {:?}", got.lost);
        ensure!(got.text == all.concat(), "{} letters in place of {}", got.text.len(), all.concat().len());
        ensure!(!voice || got.sound == all.len(), "{} packets of sound in place of {}", got.sound, all.len());
        let asked = self.agent.asked.lock().unwrap().iter().find(|(i, _)| i.number == got.id).map(|(_, n)| *n);
        ensure!(asked == Some(1), "asked {asked:?} times");
        Ok(())
    }

    /// The network, how many, and what goes wrong. Says how it went.
    fn round(&mut self, name: &str, how: &str, rounds: usize, trouble: impl Fn(usize) -> Trouble) -> Result<usize> {
        network(how)?;
        let (mut wrong, mut first, mut took) = (0, Vec::new(), Vec::new());
        for i in 0..rounds {
            let began = Instant::now();
            let (t, voice) = (trouble(i), i % 3 == 0);
            let (question, got) = self.ask(60, 10, voice, t, how)?;
            if let Err(e) = self.whole(&question, &got, voice) {
                wrong += 1;
                println!("  WRONG, {name} {i} {t:?}: {e:#}");
            }
            first.push(got.first);
            took.push(began.elapsed());
        }
        first.sort();
        took.sort();
        println!("{name}: {} of {rounds} whole; first words after {:?} ({:?} at worst), all of it {:?} ({:?})", rounds - wrong, first[rounds / 2], first[rounds - 1], took[rounds / 2], took[rounds - 1]);
        println!("  {}", holds());
        Ok(wrong)
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let relay = args.first().context("stress RELAY-PROGRAM [ROUNDS]")?;
    let rounds: usize = args.get(1).map_or(Ok(30), |n| n.parse())?;
    // (Nobody's real network has just `lo`.)
    ensure!(std::fs::read_to_string("/proc/net/dev")?.matches(':').count() == 1, "in a network of its own: unshare -rn");
    for args in ["link set lo up", "link add d0 type dummy", "addr add 10.9.0.1/24 dev d0", "link set d0 up", "route add default via 10.9.0.2"] {
        ensure!(Command::new("ip").args(args.split(' ')).status()?.success(), "ip {args}");
    }
    let mut relay = Command::new(relay).arg("--dev").stderr(std::process::Stdio::null()).stdout(std::process::Stdio::null()).spawn()?;
    std::thread::sleep(ms(1000));
    let result = all(rounds);
    let _ = relay.kill();
    let wrong = result?;
    ensure!(wrong == 0, "{wrong} went wrong");
    Ok(())
}

fn all(rounds: usize) -> Result<usize> {
    let runtime = tokio::runtime::Runtime::new()?;
    let _in = runtime.enter();
    let dir = std::env::temp_dir().join(format!("fsc-stress-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let agent = Arc::new(Agent::default());
    let computer = Computer::start(dir.join("phones.json"), "desk".into(), || "today".into(), Some(fsc_phone::relay("http://127.0.0.1:3340")?), Arc::new(Desk(agent.clone())))?;
    let _ = agent.computer.set(computer.clone());
    let code = computer.pair()?;
    let (tx, events) = mpsc::channel();
    let phone = Phone::new(dir.display().to_string(), "phone".into(), Arc::new(Tell(tx)));
    phone.connect(code.to_string(), "en-US".into());
    let mut r = Rig { agent: agent.clone(), phone: phone.clone(), events, code: code.to_string(), n: 0 };
    let mut wrong = 0;

    wrong += r.round("good network", GOOD, rounds, |_| Trouble::None)?;
    wrong += r.round("mobile network", MOBILE, rounds, |_| Trouble::None)?;
    wrong += r.round("bad network", "delay 150ms 60ms loss 10%", rounds, |_| Trouble::None)?;
    wrong += r.round("gone for 0.5 to 8 s", MOBILE, rounds, |i| Trouble::Gone([500, 2000, 5000, 8000][i % 4]))?;
    wrong += r.round("another network", MOBILE, rounds, |_| Trouble::Changed)?;
    wrong += r.round("closed and opened", MOBILE, rounds, |_| Trouble::Closed)?;

    // Opened and closed all day.
    network(GOOD)?;
    let had = holds();
    for _ in 0..100 {
        r.phone.disconnect();
        std::thread::sleep(ms(50));
        r.phone.connect(r.code.clone(), "en-US".into());
        let (question, got) = r.ask(3, 0, false, Trouble::None, GOOD)?;
        r.whole(&question, &got, false)?;
    }
    std::thread::sleep(ms(40_000));
    println!("opened 100 times: from {had} to {}", holds());

    // Longer than it waits: it says so, and has it once the network is back.
    network(GOOD)?;
    let (question, got) = r.ask(60, 10, false, Trouble::Gone(50_000), GOOD)?;
    let again = r.phone.ask(question.clone(), None, false, false, true, Some(got.id));
    let rest = r.hear(again, Trouble::None, GOOD)?;
    let fine = got.lost == Some(Why::Unreachable) && r.whole(&question, &rest, false).is_ok();
    println!("gone for 50 s: {:?}, then asked again: {}", got.lost, if fine { "whole, and asked once" } else { "WRONG" });
    wrong += usize::from(!fine);

    // A book of an answer, as fast as it goes.
    let began = Instant::now();
    let (question, got) = r.ask(20_000, 0, true, Trouble::None, GOOD)?;
    let how = r.whole(&question, &got, true);
    println!("{} letters and {} s of sound at once: {how:?} in {:?}; {}", got.text.chars().count(), got.sound / 50, began.elapsed(), holds());
    wrong += usize::from(how.is_err());

    // Questions that are stopped at once, one after the other.
    let had = agent.stopped.load(Ordering::Relaxed);
    for _ in 0..200 {
        r.n += 1;
        r.phone.ask(format!("{} 60 10", r.n), None, false, false, true, None);
        std::thread::sleep(ms(20));
        r.phone.stop();
    }
    let (question, got) = r.ask(60, 10, false, Trouble::None, GOOD)?;
    let how = r.whole(&question, &got, false);
    println!("after 200 stopped ones ({} heard of): {how:?}", agent.stopped.load(Ordering::Relaxed) - had);
    wrong += usize::from(how.is_err());

    // Strangers who call, and say nothing.
    let mut strangers = Vec::new();
    for _ in 0..60 {
        let address = code.address();
        strangers.push(runtime.spawn(async move {
            let e = iroh::Endpoint::builder(iroh::endpoint::presets::Minimal).relay_mode(iroh::RelayMode::custom(address.relay_urls().cloned())).bind().await.ok()?;
            let c = e.connect(address, fsc_phone::ALPN).await.ok()?;
            let _held = c.open_bi().await.ok()?;
            tokio::time::sleep(ms(20_000)).await;
            Some(())
        }));
    }
    std::thread::sleep(ms(1500));
    r.phone.disconnect();
    std::thread::sleep(ms(200));
    let began = Instant::now();
    let (question, got) = r.ask(60, 10, false, Trouble::None, GOOD)?;
    let how = r.whole(&question, &got, false);
    println!("with 60 silent strangers calling: {how:?} in {:?}", began.elapsed());
    wrong += usize::from(how.is_err());
    strangers.iter().for_each(|s| s.abort());
    drop(strangers);

    // At rest, both ends: the phone's is to add nothing.
    std::thread::sleep(ms(5000));
    let from = sent();
    std::thread::sleep(ms(60_000));
    let connected = sent() - from;
    r.phone.disconnect();
    std::thread::sleep(ms(5000));
    let from = sent();
    std::thread::sleep(ms(60_000));
    println!("a minute of nothing: {} KB connected, {} KB after the app is closed; {}", connected / 1000, (sent() - from) / 1000, holds());

    std::fs::remove_dir_all(&dir)?;
    Ok(wrong)
}
