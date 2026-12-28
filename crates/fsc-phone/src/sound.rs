//! The computer's voice on its way to the phone, and the user's on its way to
//! the computer: Opus, 4 and 3 KB a second, in packets of 20 ms.

use anyhow::{Result, anyhow};
use opusic_c::{Application, Bitrate, Channels, Decoder, Encoder, SampleRate, Signal};

/// What the phone plays: 16 bits, mono.
pub const RATE: u32 = 48000;
/// What the phone hears, and a recognizer wants: mono.
pub const SPOKEN: u32 = 16000;

pub struct Packer {
    encoder: Encoder,
    rate: Resampler,
    /// Samples in one.
    packet: usize,
    rest: Vec<f32>,
}

fn wrong(e: opusic_c::ErrorCode) -> anyhow::Error {
    anyhow!("Opus: {e:?}")
}

impl Packer {
    /// `rate`: of the sound that comes in.
    pub fn new(rate: u32) -> Result<Self> {
        let encoder = Encoder::new(Channels::Mono, SampleRate::Hz48000, Application::Audio).map_err(wrong)?;
        Self::with(encoder, 32000, Resampler::new(rate, RATE), RATE)
    }

    /// For the user's voice, at `SPOKEN`.
    pub fn spoken() -> Result<Self> {
        let encoder = Encoder::new(Channels::Mono, SampleRate::Hz16000, Application::Voip).map_err(wrong)?;
        Self::with(encoder, 24000, Resampler::new(SPOKEN, SPOKEN), SPOKEN)
    }

    fn with(mut encoder: Encoder, bits: u32, rate: Resampler, out: u32) -> Result<Self> {
        encoder.set_bitrate(Bitrate::Value(bits)).map_err(wrong)?;
        encoder.set_signal(Signal::Voice).map_err(wrong)?;
        Ok(Self { encoder, rate, packet: out as usize / 50, rest: Vec::new() })
    }

    /// The packets that are full with this.
    pub fn push(&mut self, pcm: &[f32]) -> Result<Vec<Vec<u8>>> {
        self.rate.push(pcm, &mut self.rest);
        let full = self.rest.len() / self.packet * self.packet;
        let packets = self.rest[..full].chunks_exact(self.packet).map(|c| pack(&mut self.encoder, c)).collect();
        self.rest.drain(..full);
        packets
    }

    /// The rest.
    pub fn finish(&mut self) -> Result<Vec<Vec<u8>>> {
        let more = vec![0.0; self.packet + 2 * Resampler::REACH];
        self.push(&more)
    }
}

fn pack(encoder: &mut Encoder, pcm: &[f32]) -> Result<Vec<u8>> {
    let mut packet = vec![0; 1500];
    let n = encoder.encode_float_to_slice(pcm, &mut packet).map_err(wrong)?;
    packet.truncate(n);
    Ok(packet)
}

pub struct Unpacker(Decoder);

impl Unpacker {
    pub fn new() -> Result<Self> {
        Ok(Self(Decoder::new(Channels::Mono, SampleRate::Hz48000).map_err(wrong)?))
    }

    /// Adds the packet's sound to `out`, as Android's `AudioTrack` takes it.
    pub fn unpack(&mut self, packet: &[u8], out: &mut Vec<u8>) -> Result<()> {
        // The longest packet there is: 120 ms.
        let mut pcm = [0f32; LONGEST];
        let n = self.0.decode_float_to_slice(packet, &mut pcm, false).map_err(wrong)?;
        out.extend(pcm[..n].iter().flat_map(|s| ((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes()));
        Ok(())
    }
}

/// `Packer::spoken`'s way back.
pub struct Spoken(Decoder);

impl Spoken {
    pub fn new() -> Result<Self> {
        Ok(Self(Decoder::new(Channels::Mono, SampleRate::Hz16000).map_err(wrong)?))
    }

    pub fn unpack(&mut self, packet: &[u8], out: &mut Vec<f32>) -> Result<()> {
        let mut pcm = [0f32; LONGEST];
        let n = self.0.decode_float_to_slice(packet, &mut pcm, false).map_err(wrong)?;
        out.extend(&pcm[..n]);
        Ok(())
    }
}

/// What a packet can hold: 120 ms at 48 kHz.
const LONGEST: usize = RATE as usize / 50 * 6;

/// Windowed sinc: a linear one is heard with a good voice.
struct Resampler {
    /// Input samples to one of the output's: `down / up`.
    up: usize,
    down: usize,
    /// Where the next one is in `kept`: at `at + part / up`.
    at: usize,
    part: usize,
    /// What the samples around it count for, for each `part`. Worked out once:
    /// for each sample anew, a sentence waited 0.2 s for it.
    weights: Vec<[f32; 2 * Self::REACH]>,
    kept: Vec<f32>,
}

impl Resampler {
    /// Samples it looks at on either side.
    const REACH: usize = 16;

    fn new(from: u32, to: u32) -> Self {
        use std::f64::consts::PI;
        let (mut a, mut b) = (from as usize, to as usize);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        let (up, down) = (to as usize / a, from as usize / a);
        let cut = (up as f64 / down as f64).min(1.0);
        let weight = |part: usize, i: usize| {
            let x = i as f64 + 1.0 - Self::REACH as f64 - part as f64 / up as f64;
            let sinc = if x == 0.0 { 1.0 } else { (PI * x * cut).sin() / (PI * x * cut) };
            (sinc * cut * (PI * x / (2.0 * Self::REACH as f64)).cos().powi(2)) as f32
        };
        let weights = (0..up).map(|part| std::array::from_fn(|i| weight(part, i))).collect();
        Self { up, down, at: Self::REACH, part: 0, weights, kept: vec![0.0; Self::REACH] }
    }

    fn push(&mut self, input: &[f32], out: &mut Vec<f32>) {
        if self.up == self.down {
            out.extend(input);
            return;
        }
        self.kept.extend(input);
        while self.at + Self::REACH < self.kept.len() {
            let first = self.at + 1 - Self::REACH;
            out.push(self.kept[first..].iter().zip(&self.weights[self.part]).map(|(s, w)| s * w).sum());
            self.part += self.down;
            self.at += self.part / self.up;
            self.part %= self.up;
        }
        let done = self.at.saturating_sub(Self::REACH).min(self.kept.len());
        self.kept.drain(..done);
        self.at -= done;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_voice_arrives() {
        let tone: Vec<f32> = (0..32000).map(|i| (i as f32 * 300.0 * std::f32::consts::TAU / 16000.0).sin() * 0.5).collect();
        let mut packer = Packer::spoken().unwrap();
        let mut packets: Vec<_> = tone.chunks(777).flat_map(|c| packer.push(c).unwrap()).collect();
        packets.extend(packer.finish().unwrap());
        assert!((100..=102).contains(&packets.len()));
        assert!(packets.iter().map(Vec::len).sum::<usize>() < 8000);
        let (mut back, mut pcm) = (Spoken::new().unwrap(), Vec::new());
        packets.iter().for_each(|p| back.unpack(p, &mut pcm).unwrap());
        let middle = &pcm[8000..24000];
        let loud = (middle.iter().map(|s| s * s).sum::<f32>() / middle.len() as f32).sqrt();
        assert!((loud - 0.3535).abs() < 0.03, "{loud}");
        assert!(back.unpack(&[0xff; 40], &mut pcm).is_err(), "no sound at all");
    }

    /// A tone, handed over in uneven parts, comes out as long, as loud and as
    /// high as it went in, and small.
    #[test]
    fn a_tone_arrives() {
        for rate in [22050, 44100, 48000] {
            let tone: Vec<f32> = (0..rate * 2).map(|i| (i as f32 * 440.0 * std::f32::consts::TAU / rate as f32).sin() * 0.5).collect();
            let mut packer = Packer::new(rate).unwrap();
            let mut packets = Vec::new();
            for part in tone.chunks(1234) {
                packets.extend(packer.push(part).unwrap());
            }
            packets.extend(packer.finish().unwrap());
            let bytes: usize = packets.iter().map(Vec::len).sum();
            assert!(bytes < 12000, "{rate}: {bytes}");
            let mut unpacker = Unpacker::new().unwrap();
            let mut out = Vec::new();
            packets.iter().for_each(|p| unpacker.unpack(p, &mut out).unwrap());
            let pcm: Vec<f32> = out.as_chunks::<2>().0.iter().map(|b| i16::from_le_bytes(*b) as f32 / 32767.0).collect();
            assert!((95000..99000).contains(&pcm.len()), "{rate}: {}", pcm.len());
            let middle = &pcm[24000..72000];
            let loud = (middle.iter().map(|s| s * s).sum::<f32>() / middle.len() as f32).sqrt();
            assert!((loud - 0.3535).abs() < 0.03, "{rate}: {loud}");
            let ups = middle.windows(2).filter(|w| w[0] < 0.0 && w[1] >= 0.0).count();
            assert!((438..=442).contains(&ups), "{rate}: {ups}");
        }
    }
}
