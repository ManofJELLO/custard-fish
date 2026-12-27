//! Whether they've stopped talking, by how loud it is. The recognizer says so
//! only most of a second later.

use std::sync::Mutex;

/// 20 ms at 16 kHz.
const FRAME: usize = 320;

/// Goes by the loudest and the quietest so far, as rooms and voices differ.
/// With a television on it may never be quiet.
#[derive(uniffi::Object, Default)]
pub struct Quiet(Mutex<Levels>);

#[derive(Default)]
struct Levels {
    rest: Vec<i16>,
    loudest: f32,
    quietest: Option<f32>,
    frames: u64,
}

#[uniffi::export]
impl Quiet {
    #[uniffi::constructor]
    pub fn new() -> Self {
        Self::default()
    }

    /// The next bit of sound: 16 kHz, mono, 16 bits.
    pub fn hear(&self, pcm: Vec<u8>) {
        let mut l = self.0.lock().unwrap_or_else(|e| e.into_inner());
        l.rest.extend(pcm.as_chunks().0.iter().map(|b| i16::from_le_bytes(*b)));
        let rest = std::mem::take(&mut l.rest);
        let (frames, more) = rest.as_chunks::<FRAME>();
        l.rest = more.to_vec();
        for f in frames {
            let level = (f.iter().map(|&s| f32::from(s).powi(2)).sum::<f32>() / FRAME as f32).sqrt();
            // (A door that slammed is forgotten in some seconds.)
            l.loudest = (l.loudest * 0.997).max(level);
            l.quietest = Some(l.quietest.unwrap_or(level).min(level));
            // Halfway between the two, as the ear has it.
            let floor = l.quietest.unwrap_or(0.0).max(l.loudest * 0.003);
            let quiet = level < (floor * l.loudest).sqrt();
            l.frames = if quiet { l.frames + 1 } else { 0 };
        }
    }

    /// For how long it's been quiet, in milliseconds.
    pub fn lasted(&self) -> u64 {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).frames * 20
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `ms` of a hum this loud.
    fn hum(loud: f32, ms: usize) -> Vec<u8> {
        (0..ms * 16).flat_map(|i| (((i as f32 * 0.1).sin() * loud) as i16).to_le_bytes()).collect()
    }

    #[test]
    fn quiet_after_speech_whatever_the_room() {
        for (voice, room) in [(8000.0, 0.0), (8000.0, 600.0), (900.0, 60.0)] {
            let q = Quiet::new();
            q.hear(hum(room, 200));
            q.hear(hum(voice, 1000));
            assert_eq!(q.lasted(), 0, "{voice} {room}");
            // In uneven bits, as they come.
            for some in hum(room, 400).chunks(700) {
                q.hear(some.to_vec());
            }
            assert!((380..=400).contains(&q.lasted()), "{voice} {room}: {}", q.lasted());
            q.hear(hum(voice, 100));
            assert_eq!(q.lasted(), 0, "{voice} {room}");
        }
    }

    #[test]
    fn a_steady_noise_isnt_the_end() {
        let q = Quiet::new();
        q.hear(hum(3000.0, 3000));
        assert_eq!(q.lasted(), 0);
    }
}
