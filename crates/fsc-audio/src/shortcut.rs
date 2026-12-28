//! What was taught to the model that shapes the speech, put into it as it's
//! loaded, so it gets there in 4 runs instead of 16.
//!
//! Its makers have it take 8 steps from noise to speech, and look twice at
//! each: once knowing the text and the voice and once not, to go further in
//! the direction those two differ in. A copy of it was taught to land where
//! 32 such steps do, in 4 and with one look at each (distillation,
//! 2026-12-27; docs/DEVELOPING.md has how). The file on disk stays its
//! makers' own: what the copy learnt is kept as small matrices whose product
//! is added to each weight.
//!
//! Such a file is little-endian: "FSC1", the number of steps, where each
//! begins and the last ends (f32), the number of weights, and for each its
//! name (its length first), rows, columns and rank (0: every number of it is
//! there), then rows × rank and rank × columns numbers (f16).

use crate::quick::{self, Model};
use anyhow::{Context, Result, bail};

pub struct Shortcut<'a> {
    /// Where each step begins, from 0 (noise), and the last ends, 1 (speech).
    pub at: Vec<f32>,
    weights: Vec<Weight<'a>>,
}

struct Weight<'a> {
    name: &'a str,
    rows: usize,
    columns: usize,
    rank: usize,
    /// Two bytes a number.
    numbers: &'a [u8],
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        let (now, rest) = self.0.split_at_checked(n).context("what the voice was taught ends early")?;
        self.0 = rest;
        Ok(now)
    }

    fn number(&mut self) -> Result<usize> {
        Ok(u32::from_le_bytes(self.bytes(4)?.try_into()?) as usize)
    }
}

impl<'a> Shortcut<'a> {
    pub fn read(file: &'a [u8]) -> Result<Self> {
        let mut r = Reader(file);
        if r.bytes(4)? != b"FSC1" {
            bail!("not what a voice was taught");
        }
        let steps = r.number()?;
        let at: Vec<f32> = r.bytes((steps + 1) * 4)?.as_chunks().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        let mut weights = Vec::new();
        for _ in 0..r.number()? {
            let len = r.number()?;
            let name = std::str::from_utf8(r.bytes(len)?)?;
            let (rows, columns, rank) = (r.number()?, r.number()?, r.number()?);
            let count = if rank == 0 { rows * columns } else { rank * (rows + columns) };
            weights.push(Weight { name, rows, columns, rank, numbers: r.bytes(count * 2)? });
        }
        Ok(Self { at, weights })
    }

    /// The model with all of it added, and without its second look.
    pub fn put_into(&self, model: Vec<u8>) -> Result<Vec<u8>> {
        let mut model = without_second_look(model)?;
        let places = Model::read(&model)?.places()?;
        let mut jobs = Vec::new();
        for w in &self.weights {
            let place = places.get(w.name).with_context(|| format!("the model has no {}", w.name))?;
            if place.len() != w.rows * w.columns * 4 {
                bail!("{} is of another size", w.name);
            }
            jobs.push((place.clone(), w));
        }
        jobs.sort_by_key(|(place, _)| place.start);
        // Each weight to one of the threads, the next to the one with least to do.
        type Job<'a> = (&'a mut [u8], &'a Weight<'a>);
        let mut hands: Vec<(usize, Vec<Job>)> = (0..crate::cpu::speech_threads()).map(|_| (0, Vec::new())).collect();
        let (mut rest, mut from) = (&mut model[..], 0);
        for (place, w) in jobs {
            let (_, after) = rest.split_at_mut(place.start - from);
            let (raw, after) = after.split_at_mut(place.len());
            (rest, from) = (after, place.end);
            let hand = hands.iter_mut().min_by_key(|(work, _)| *work).context("no thread")?;
            hand.0 += w.rows * w.columns * w.rank.max(1);
            hand.1.push((raw, w));
        }
        std::thread::scope(|s| {
            for (_, jobs) in hands {
                s.spawn(move || jobs.into_iter().for_each(|(raw, w)| w.add_to(raw)));
            }
        });
        Ok(model)
    }
}

impl Weight<'_> {
    fn add_to(&self, raw: &mut [u8]) {
        let numbers: Vec<f32> = self.numbers.as_chunks().0.iter().map(|b| small_float(u16::from_le_bytes(*b))).collect();
        let (left, right) = numbers.split_at(self.rows * self.rank);
        let mut row = vec![0f32; self.columns];
        for (r, raw) in raw.chunks_exact_mut(self.columns * 4).enumerate() {
            row.iter_mut().zip(raw.as_chunks().0).for_each(|(n, b)| *n = f32::from_le_bytes(*b));
            if self.rank == 0 {
                row.iter_mut().zip(&right[r * self.columns..]).for_each(|(n, d)| *n += d);
            }
            for k in 0..self.rank {
                let much = left[r * self.rank + k];
                row.iter_mut().zip(&right[k * self.columns..]).for_each(|(n, d)| *n += much * d);
            }
            raw.as_chunks_mut().0.iter_mut().zip(&row).for_each(|(b, n)| *b = n.to_le_bytes());
        }
    }
}

/// A 16-bit float. None of ours is infinite.
fn small_float(bits: u16) -> f32 {
    let (sign, exponent, rest) = ((bits as u32 >> 15) << 31, (bits as u32 >> 10) & 31, bits as u32 & 1023);
    if exponent == 0 {
        let n = rest as f32 / (1 << 24) as f32;
        return if sign == 0 { n } else { -n };
    }
    f32::from_bits(sign | (exponent + 112) << 23 | rest << 13)
}

/// The model without the half that doesn't know the text and the voice.
fn without_second_look(mut model: Vec<u8>) -> Result<Vec<u8>> {
    // How many times each thing it's given is repeated, and how much the two
    // looks count: 4 × one - 3 × the other.
    const TIMES: &str = "onnx::Tile_1065";
    const FIRST: &str = "/Constant_3_output_0";
    // What puts the halves together, and takes one from the other.
    const JOINS: [&str; 4] =
        ["/vector_estimator/Concat_5_output_0", "/vector_estimator/Concat_6_output_0", "/vector_estimator/Concat_7_output_0", "/Sub_output_0"];
    let places = Model::read(&model)?.places()?;
    let place = |name: &str| places.get(name).cloned().with_context(|| format!("the model has no {name}"));
    let (times, first) = (place(TIMES)?, place(FIRST)?);
    if model[times.clone()] != [2i64, 1, 1].map(i64::to_le_bytes).concat()[..] || model[first.clone()] != 4f32.to_le_bytes()[..] {
        bail!("the model doesn't look twice in the way it did");
    }
    model[times].copy_from_slice(&[1i64; 3].map(i64::to_le_bytes).concat());
    model[first].copy_from_slice(&1f32.to_le_bytes());
    quick::passing_on_the_first(&model, &JOINS)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_floats() {
        for (bits, n) in [(0x3c00, 1.0), (0xc000, -2.0), (0x3555, 0.333_251_95), (0, 0.0), (0x0001, 5.960_464_5e-8), (0x83ff, -6.097_555e-5), (0x0400, 6.103_515_6e-5)] {
            assert_eq!(small_float(bits), n, "{bits:x}");
        }
    }

    #[test]
    fn what_was_learnt_is_added() {
        let numbers = |n: &[u16]| n.iter().flat_map(|b| b.to_le_bytes()).collect::<Vec<u8>>();
        let raw = |n: &[f32]| n.iter().flat_map(|b| b.to_le_bytes()).collect::<Vec<u8>>();
        // [1, -2] × [1, 1, 2], and the same number by number.
        for (rank, n) in [(1, numbers(&[0x3c00, 0xc000, 0x3c00, 0x3c00, 0x4000])), (0, numbers(&[0x3c00, 0x3c00, 0x4000, 0xc000, 0xc000, 0xc400]))] {
            let mut weight = raw(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
            Weight { name: "w", rows: 2, columns: 3, rank, numbers: &n }.add_to(&mut weight);
            assert_eq!(weight, raw(&[1.0, 2.0, 4.0, 1.0, 2.0, 1.0]), "{rank}");
        }
    }

    #[test]
    fn a_broken_file() {
        for broken in [&b""[..], b"FSC1", b"FSC2\x04\0\0\0", b"FSC1\x01\0\0\0\0\0\0\0\0\0\x80\x3f\xff\0\0\0"] {
            assert!(Shortcut::read(broken).is_err());
        }
        let none = Shortcut::read(b"FSC1\x01\0\0\0\0\0\0\0\0\0\x80\x3f\0\0\0\0").unwrap();
        assert_eq!(none.at, [0.0, 1.0]);
        assert!(none.put_into(b"not a model".to_vec()).is_err());
    }
}
