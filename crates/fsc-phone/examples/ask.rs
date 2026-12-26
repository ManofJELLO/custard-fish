//! A pretend phone: `cargo run --example ask -- CODE-FILE QUESTION`.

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
    let [file, question] = &args[..] else { anyhow::bail!("ask CODE-FILE QUESTION") };
    let dir = std::env::temp_dir().join(format!("fsc-ask-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let (tx, rx) = mpsc::channel();
    let phone = Phone::new(dir.display().to_string(), "pretend phone".into(), Arc::new(Tell(tx)));
    phone.connect(std::fs::read_to_string(file)?);
    phone.ask(question.clone());
    let began = std::time::Instant::now();
    for event in rx {
        println!("{:5} ms  {event:?}", began.elapsed().as_millis());
        if matches!(event, Event::Done { .. } | Event::Lost { .. }) {
            break;
        }
    }
    std::fs::remove_dir_all(&dir)?;
    Ok(())
}
