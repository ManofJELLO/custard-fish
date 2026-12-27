//! A pretend phone: `cargo run --example ask -- CODE-FILE QUESTION [VOICE]`.
//! With one of the computer's voices, the sound goes to `answer.pcm` (48 kHz).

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
    let dir = std::env::temp_dir().join(format!("fsc-ask-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let (tx, rx) = mpsc::channel();
    let phone = Phone::new(dir.display().to_string(), "pretend phone".into(), Arc::new(Tell(tx)));
    phone.connect(std::fs::read_to_string(file)?);
    phone.ask(question.clone(), voice.first().cloned());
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
        if matches!(event, Event::Done { .. } | Event::Lost { .. }) {
            break;
        }
    }
    if !all.is_empty() {
        std::fs::write("answer.pcm", all)?;
    }
    std::fs::remove_dir_all(&dir)?;
    Ok(())
}
