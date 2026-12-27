//! A pretend phone: `cargo run --example ask -- CODE-FILE QUESTION [VOICE]`.
//! With one of the computer's voices, the sound goes to `answer.pcm` (48 kHz).
//! `ALLOW=1` allows what it's asked, else it refuses. `EARLY=500`: asks early,
//! and says 500 ms later that this was it. `TYPED=1`: not spoken.
//! `KEY=folder`: stays the same phone.

use fsc_phone::phone::{Event, Listener, Phone};
use std::sync::{Arc, mpsc};

struct Tell(mpsc::Sender<Event>);

impl Listener for Tell {
    fn heard(&self, event: Event) {
        let _ = self.0.send(event);
    }
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [file, question, voice @ ..] = &args[..] else { anyhow::bail!("ask CODE-FILE QUESTION [VOICE]") };
    let kept = std::env::var_os("KEY");
    let dir = kept.as_ref().map_or_else(|| std::env::temp_dir().join(format!("fsc-ask-{}", std::process::id())), Into::into);
    std::fs::create_dir_all(&dir)?;
    let (tx, rx) = mpsc::channel();
    let phone = Phone::new(dir.display().to_string(), "pretend phone".into(), Arc::new(Tell(tx)));
    phone.connect(std::fs::read_to_string(file)?);
    let early = std::env::var("EARLY").ok().and_then(|ms| ms.parse().ok());
    let id = phone.ask(question.clone(), voice.first().cloned(), early.is_some(), std::env::var_os("TYPED").is_some(), std::env::var_os("LOCKED").is_none());
    if let Some(ms) = early {
        std::thread::sleep(std::time::Duration::from_millis(ms));
        phone.stands(id);
    }
    let began = std::time::Instant::now();
    let mut all = Vec::new();
    for event in rx {
        let at = began.elapsed().as_millis();
        if let Event::Sound { pcm, .. } = &event {
            println!("{at:5} ms  sound, {} ms of it", pcm.len() / 96);
            all.extend(pcm);
            continue;
        }
        println!("{at:5} ms  {event:?}");
        if let Event::Permission { ask, .. } = &event {
            phone.answer(ask.clone(), std::env::var_os("ALLOW").is_some());
        }
        if matches!(event, Event::Done { .. } | Event::Lost { .. }) {
            break;
        }
    }
    if !all.is_empty() {
        std::fs::write("answer.pcm", all)?;
    }
    // Time for the last word to arrive.
    std::thread::sleep(std::time::Duration::from_millis(500));
    if kept.is_none() {
        std::fs::remove_dir_all(&dir)?;
    }
    Ok(())
}
