//! Supertonic's models, changed as they're loaded so they use every core.
//!
//! Four fifths of its work is convolutions one sample wide. ONNX Runtime
//! shares those out by voice in the batch, and there are two (with and
//! without what guides it), so it never used more than two cores. A
//! convolution that narrow is a matrix product, and those it shares out
//! evenly: 1.6 times as fast on 4 cores and over twice on 8, with the same
//! sound (2026-12-26). The file on disk stays its makers' own.
//!
//! An ONNX file is a protobuf message. Only what's needed of it is read here,
//! and all the rest is copied as it is.

use anyhow::{Context, Result, bail};
use std::collections::HashMap;
use std::ops::Range;

// The numbers of the fields (onnx.proto).
const MODEL_GRAPH: u64 = 7;
const GRAPH_NODE: u64 = 1;
const GRAPH_WEIGHTS: u64 = 5;
const NODE_INPUT: u64 = 1;
const NODE_OUTPUT: u64 = 2;
const NODE_OP: u64 = 4;
const NODE_ATTRIBUTE: u64 = 5;
const ATTRIBUTE_NAME: u64 = 1;
const ATTRIBUTE_INT: u64 = 3;
const ATTRIBUTE_INTS: u64 = 8;
const ATTRIBUTE_TYPE: u64 = 20;
const TENSOR_DIMS: u64 = 1;
const TENSOR_TYPE: u64 = 2;
const TENSOR_NAME: u64 = 8;
const TENSOR_RAW: u64 = 9;

/// One field: its number, all of it, and what's in it. A plain number is in
/// `value`.
struct Field {
    number: u64,
    whole: Range<usize>,
    inside: Range<usize>,
    value: u64,
}

fn number(buf: &[u8], at: &mut usize) -> Result<u64> {
    let mut n = 0u64;
    for shift in (0..64).step_by(7) {
        let b = *buf.get(*at).context("the model file ends early")?;
        *at += 1;
        n |= ((b & 0x7f) as u64) << shift;
        if b & 0x80 == 0 {
            return Ok(n);
        }
    }
    bail!("not a model file")
}

fn fields(buf: &[u8], within: Range<usize>) -> Result<Vec<Field>> {
    let (mut at, mut out) = (within.start, Vec::new());
    while at < within.end {
        let start = at;
        let tag = number(buf, &mut at)?;
        let mut value = 0;
        let inside = match tag & 7 {
            0 => {
                let from = at;
                value = number(buf, &mut at)?;
                from..at
            }
            1 => at..at + 8,
            2 => {
                let len = number(buf, &mut at)? as usize;
                at..at.checked_add(len).context("not a model file")?
            }
            5 => at..at + 4,
            _ => bail!("not a model file"),
        };
        if inside.end > within.end {
            bail!("the model file ends early");
        }
        at = inside.end;
        out.push(Field { number: tag >> 3, whole: start..at, inside, value });
    }
    Ok(out)
}

/// A list of numbers, written one by one or all in one field.
fn numbers(buf: &[u8], fields: &[Field], which: u64) -> Result<Vec<u64>> {
    let mut out = Vec::new();
    for f in fields.iter().filter(|f| f.number == which) {
        let mut at = f.inside.start;
        while at < f.inside.end {
            out.push(number(buf, &mut at)?);
        }
    }
    Ok(out)
}

fn put_number(out: &mut Vec<u8>, mut n: u64) {
    while n >= 0x80 {
        out.push(n as u8 | 0x80);
        n >>= 7;
    }
    out.push(n as u8);
}

fn put_value(out: &mut Vec<u8>, field: u64, n: u64) {
    put_number(out, field << 3);
    put_number(out, n);
}

fn put_bytes(out: &mut Vec<u8>, field: u64, bytes: &[u8]) {
    put_number(out, field << 3 | 2);
    put_number(out, bytes.len() as u64);
    out.extend_from_slice(bytes);
}

fn node(op: &str, inputs: &[&str], output: &str, attributes: &[Vec<u8>]) -> Vec<u8> {
    let (mut n, mut out) = (Vec::new(), Vec::new());
    inputs.iter().for_each(|i| put_bytes(&mut n, NODE_INPUT, i.as_bytes()));
    put_bytes(&mut n, NODE_OUTPUT, output.as_bytes());
    put_bytes(&mut n, NODE_OP, op.as_bytes());
    attributes.iter().for_each(|a| put_bytes(&mut n, NODE_ATTRIBUTE, a));
    put_bytes(&mut out, GRAPH_NODE, &n);
    out
}

/// Swaps the last two of three dimensions.
fn swap(input: &str, output: &str) -> Vec<u8> {
    const INTS: u64 = 7;
    let mut perm = Vec::new();
    put_bytes(&mut perm, ATTRIBUTE_NAME, b"perm");
    [0, 2, 1].into_iter().for_each(|d| put_value(&mut perm, ATTRIBUTE_INTS, d));
    put_value(&mut perm, ATTRIBUTE_TYPE, INTS);
    node("Transpose", &[input], output, &[perm])
}

/// What the new graph is made of.
enum Piece {
    Same(Range<usize>),
    New(Vec<u8>),
    /// Weights with rows and columns swapped, after what comes before them.
    Turned { head: Vec<u8>, raw: Range<usize>, rows: usize, columns: usize },
}

impl Piece {
    fn len(&self) -> usize {
        match self {
            Self::Same(r) => r.len(),
            Self::New(b) => b.len(),
            Self::Turned { head, raw, .. } => head.len() + raw.len(),
        }
    }
}

struct Weights {
    dims: Vec<u64>,
    raw: Range<usize>,
}

/// A model's file, as far as it's needed here.
pub struct Model<'a> {
    file: &'a [u8],
    top: Vec<Field>,
    /// What the graph is made of.
    parts: Vec<Field>,
}

impl<'a> Model<'a> {
    pub fn read(file: &'a [u8]) -> Result<Self> {
        let top = fields(file, 0..file.len())?;
        let graph = top.iter().find(|f| f.number == MODEL_GRAPH).context("a model file with no model")?;
        let parts = fields(file, graph.inside.clone())?;
        Ok(Self { file, top, parts })
    }

    /// Where in the file each weight's numbers are.
    pub fn places(&self) -> Result<HashMap<String, Range<usize>>> {
        let mut places = HashMap::new();
        for part in self.parts.iter().filter(|p| p.number == GRAPH_WEIGHTS) {
            let f = fields(self.file, part.inside.clone())?;
            let find = |n| f.iter().find(|f| f.number == n).map(|f| f.inside.clone());
            if let (Some(name), Some(raw)) = (find(TENSOR_NAME), find(TENSOR_RAW)) {
                places.insert(std::str::from_utf8(&self.file[name])?.to_string(), raw);
            }
        }
        Ok(places)
    }
}

/// The model with what makes each of `outputs` only passing on the first
/// thing it's given.
pub fn passing_on_the_first(file: &[u8], outputs: &[&str]) -> Result<Vec<u8>> {
    let Model { top, parts, .. } = Model::read(file)?;
    let (mut pieces, mut found) = (Vec::with_capacity(parts.len()), 0);
    for part in &parts {
        let mut piece = Piece::Same(part.whole.clone());
        if part.number == GRAPH_NODE {
            let f = fields(file, part.inside.clone())?;
            let first = |n: u64| f.iter().find(|f| f.number == n).map(|f| std::str::from_utf8(&file[f.inside.clone()])).transpose();
            if let (Some(input), Some(output)) = (first(NODE_INPUT)?, first(NODE_OUTPUT)?)
                && outputs.contains(&output)
            {
                piece = Piece::New(node("Identity", &[input], output, &[]));
                found += 1;
            }
        }
        pieces.push(piece);
    }
    if found != outputs.len() {
        bail!("the model isn't the one this was made for");
    }
    Ok(together(file, &top, &pieces))
}

/// The model with each convolution one sample wide as a matrix product.
pub fn for_every_core(model: &[u8]) -> Result<Vec<u8>> {
    let text = |r: &Range<usize>| std::str::from_utf8(&model[r.clone()]).context("not a model file");
    let Model { top, parts, .. } = Model::read(model)?;

    let mut weights = HashMap::new();
    for part in parts.iter().filter(|p| p.number == GRAPH_WEIGHTS) {
        const FLOAT: u64 = 1;
        let f = fields(model, part.inside.clone())?;
        let is_float = f.iter().any(|f| f.number == TENSOR_TYPE && f.value == FLOAT);
        let find = |n| f.iter().find(|f| f.number == n).map(|f| f.inside.clone());
        if let (true, Some(name), Some(raw)) = (is_float, find(TENSOR_NAME), find(TENSOR_RAW)) {
            weights.insert(text(&name)?, Weights { dims: numbers(model, &f, TENSOR_DIMS)?, raw });
        }
    }
    // Weights that two of them share would be turned for one and not the other.
    let mut uses: HashMap<&str, usize> = HashMap::new();
    for part in parts.iter().filter(|p| p.number == GRAPH_NODE) {
        for f in fields(model, part.inside.clone())?.iter().filter(|f| f.number == NODE_INPUT) {
            *uses.entry(text(&f.inside)?).or_default() += 1;
        }
    }

    let (mut pieces, mut turned) = (Vec::new(), Vec::new());
    for part in &parts {
        if part.number != GRAPH_NODE {
            pieces.push(Piece::Same(part.whole.clone()));
            continue;
        }
        let f = fields(model, part.inside.clone())?;
        let all = |n: u64| f.iter().filter(move |f| f.number == n);
        let inputs = all(NODE_INPUT).map(|f| text(&f.inside)).collect::<Result<Vec<_>>>()?;
        let narrow = all(NODE_OP).any(|f| &model[f.inside.clone()] == b"Conv")
            && inputs.get(1).is_some_and(|w| uses[w] == 1 && weights.get(w).is_some_and(|w| w.dims.len() == 3 && w.dims[2] == 1))
            && !shares_out_channels(model, &f)?;
        let (true, Some(output)) = (narrow, all(NODE_OUTPUT).next()) else {
            pieces.push(Piece::Same(part.whole.clone()));
            continue;
        };
        let output = text(&output.inside)?;
        let named = |what: &str| format!("{output}/quick/{what}");
        let mut last = named("product");
        let mut new = swap(inputs[0], &named("in"));
        new.extend(node("MatMul", &[&named("in"), inputs[1]], &last, &[]));
        if let Some(bias) = inputs.get(2).filter(|b| !b.is_empty()) {
            new.extend(node("Add", &[&last, bias], &named("sum"), &[]));
            last = named("sum");
        }
        new.extend(swap(&last, output));
        pieces.push(Piece::New(new));
        turned.push(inputs[1]);
    }
    for (piece, _) in pieces.iter_mut().zip(&parts).filter(|(_, part)| part.number == GRAPH_WEIGHTS) {
        let Piece::Same(whole) = &*piece else { continue };
        let inside = fields(model, whole.clone())?.remove(0).inside;
        let f = fields(model, inside)?;
        let Some(name) = f.iter().find(|f| f.number == TENSOR_NAME).map(|f| text(&f.inside)).transpose()? else { continue };
        if !turned.contains(&name) {
            continue;
        }
        let Weights { dims, raw } = &weights[name];
        let (rows, columns) = (dims[0] as usize, dims[1] as usize);
        if raw.len() != rows * columns * 4 {
            bail!("{name} isn't the size it says");
        }
        let mut tensor = Vec::new();
        put_value(&mut tensor, TENSOR_DIMS, dims[1]);
        put_value(&mut tensor, TENSOR_DIMS, dims[0]);
        put_value(&mut tensor, TENSOR_TYPE, 1);
        put_bytes(&mut tensor, TENSOR_NAME, name.as_bytes());
        put_number(&mut tensor, TENSOR_RAW << 3 | 2);
        put_number(&mut tensor, raw.len() as u64);
        let mut head = Vec::new();
        put_number(&mut head, GRAPH_WEIGHTS << 3 | 2);
        put_number(&mut head, (tensor.len() + raw.len()) as u64);
        head.extend(tensor);
        *piece = Piece::Turned { head, raw: raw.clone(), rows, columns };
    }
    Ok(together(model, &top, &pieces))
}

/// The file again, with `pieces` for its graph.
fn together(model: &[u8], top: &[Field], pieces: &[Piece]) -> Vec<u8> {
    let mut out = Vec::with_capacity(model.len() + model.len() / 64 + 4096);
    for f in top {
        if f.number != MODEL_GRAPH {
            out.extend_from_slice(&model[f.whole.clone()]);
            continue;
        }
        put_number(&mut out, MODEL_GRAPH << 3 | 2);
        put_number(&mut out, pieces.iter().map(Piece::len).sum::<usize>() as u64);
        for piece in pieces {
            match piece {
                Piece::Same(r) => out.extend_from_slice(&model[r.clone()]),
                Piece::New(b) => out.extend_from_slice(b),
                Piece::Turned { head, raw, rows, columns } => {
                    out.extend_from_slice(head);
                    let (old, start) = (&model[raw.clone()], out.len());
                    out.resize(start + raw.len(), 0);
                    let new = &mut out[start..];
                    // In blocks: one row at a time reads all over the memory.
                    const BLOCK: usize = 32;
                    for r0 in (0..*rows).step_by(BLOCK) {
                        for c in 0..*columns {
                            for r in r0..(r0 + BLOCK).min(*rows) {
                                let (from, to) = ((r * columns + c) * 4, (c * rows + r) * 4);
                                new[to..to + 4].copy_from_slice(&old[from..from + 4]);
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

/// A convolution that works on its channels in groups, or that isn't as plain
/// as a matrix product some other way.
fn shares_out_channels(model: &[u8], node: &[Field]) -> Result<bool> {
    for attribute in node.iter().filter(|f| f.number == NODE_ATTRIBUTE) {
        let f = fields(model, attribute.inside.clone())?;
        let Some(name) = f.iter().find(|f| f.number == ATTRIBUTE_NAME) else { return Ok(true) };
        let int = f.iter().find(|f| f.number == ATTRIBUTE_INT).map_or(0, |f| f.value);
        let ints = numbers(model, &f, ATTRIBUTE_INTS)?;
        let plain = match &model[name.inside.clone()] {
            b"group" => int == 1,
            b"kernel_shape" | b"strides" | b"dilations" => ints.iter().all(|n| *n == 1),
            b"pads" => ints.iter().all(|n| *n == 0),
            _ => false,
        };
        if !plain {
            return Ok(true);
        }
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ort::session::Session;
    use ort::value::Tensor;

    /// `x` (1 × 2 × any) through one convolution, with 3 channels out.
    fn small_model(group: u64) -> Vec<u8> {
        let tensor = |name: &str, dims: &[u64], data: &[f32]| {
            let (mut t, mut out) = (Vec::new(), Vec::new());
            dims.iter().for_each(|d| put_value(&mut t, TENSOR_DIMS, *d));
            put_value(&mut t, TENSOR_TYPE, 1);
            put_bytes(&mut t, TENSOR_NAME, name.as_bytes());
            put_bytes(&mut t, TENSOR_RAW, &data.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<_>>());
            put_bytes(&mut out, GRAPH_WEIGHTS, &t);
            out
        };
        // ValueInfoProto: name, and a TypeProto of floats with no shape.
        let value = |field: u64, name: &str| {
            let (mut kind, mut ty, mut v, mut out) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            put_value(&mut kind, 1, 1);
            put_bytes(&mut ty, 1, &kind);
            put_bytes(&mut v, 1, name.as_bytes());
            put_bytes(&mut v, 2, &ty);
            put_bytes(&mut out, field, &v);
            out
        };
        let mut attribute = Vec::new();
        put_bytes(&mut attribute, ATTRIBUTE_NAME, b"group");
        put_value(&mut attribute, ATTRIBUTE_INT, group);
        put_value(&mut attribute, ATTRIBUTE_TYPE, 2);
        let channels = if group == 1 { 3 } else { 2 };
        let mut graph = node("Conv", &["x", "w", "b"], "y", &[attribute]);
        put_bytes(&mut graph, 2, b"small");
        graph.extend(tensor("w", &[channels, 2 / group, 1], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0][..(channels * 2 / group) as usize]));
        graph.extend(tensor("b", &[channels], &[0.5, -0.5, 0.25][..channels as usize]));
        graph.extend(value(11, "x"));
        graph.extend(value(12, "y"));
        let (mut model, mut opset) = (Vec::new(), Vec::new());
        put_value(&mut model, 1, 8);
        put_value(&mut opset, 2, 17);
        put_bytes(&mut model, 8, &opset);
        put_bytes(&mut model, MODEL_GRAPH, &graph);
        model
    }

    fn run(model: &[u8]) -> Vec<f32> {
        let mut s = Session::builder(crate::tests::test_env()).unwrap().commit_from_memory(model).unwrap();
        let x = Tensor::from_array(([1usize, 2, 3], vec![1.0f32, 2.0, 3.0, -1.0, 0.5, 4.0])).unwrap();
        s.run(ort::inputs!["x" => x]).unwrap()[0].try_extract_tensor::<f32>().unwrap().1.to_vec()
    }

    #[test]
    fn it_works_out_the_same() {
        let model = small_model(1);
        let quick = for_every_core(&model).unwrap();
        assert!(quick.windows(6).any(|w| w == b"MatMul") && !quick.windows(4).any(|w| w == b"Conv"));
        assert_eq!(run(&quick), run(&model));
    }

    #[test]
    fn what_isnt_plain_stays() {
        let model = small_model(2);
        assert_eq!(for_every_core(&model).unwrap(), model);
        assert!(for_every_core(b"not a model").is_err());
        assert!(for_every_core(&small_model(1)[..60]).is_err());
    }
}
