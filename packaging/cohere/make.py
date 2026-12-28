#!/usr/bin/env python3
"""Make the files Cohere is downloaded as (crates/fsc-audio/src/cohere.rs):

    python3 -m venv /tmp/v && /tmp/v/bin/pip install onnx numpy
    /tmp/v/bin/python packaging/cohere/make.py WORK    # 500 MB to download, 304 MB made

They go to WORK/cohere-nano, and their SHA-256 to packaging/cohere/sha256.txt,
for packaging/release/model_hashes.py.

The model is Cohere's Transcribe 2 Nano (Apache 2.0), from billytesterman's
export to ONNX, whose matrix products are in 4 bits already. (Its numbers were
compared with Cohere's own on 2026-12-28: the same but for the rounding.)
What's changed here:

- The encoder's 1x1 convolutions are written as the matrix products they are,
  in 4 bits, and the table of tokens is in 8. Letters heard wrong in 11 sets of
  recordings in 6 languages: 4.5%, as before, from 304 MB, not 497.
- What writes the words is split in two, so that what it needs of the sound is
  worked out once, not handed on from each step to the next.
"""

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.utils import Extractor

EXPORT = "https://huggingface.co/billytesterman/cohere-transcribe-2.0-nano-ONNX/resolve/0eba965166f24d2c607570603ec8fcfca696bab3"
FILES = {
    "onnx/encoder_model_q4.onnx": "cfb6e2fb77634f5f2aea15d3d4c3f0d5816d513288294dab29a770662d471e1b",
    "onnx/encoder_model_q4.onnx_data": "0335bf102afd8a04d40880d181d7875c500b2c4754306713ffa5cb552deb33b6",
    "onnx/decoder_model_merged_q4.onnx": "7812752ef5e00fe1ac9a7c92ed62723a473ba3524f39cdb305215af76d2d1e0c",
    "onnx/decoder_model_merged_q4.onnx_data": "e612070b318fae81152a505d2543e8c9cbe3c84067ae011dd8ebdb45bfc0f4ac",
    "tokenizer.json": "e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5",
}
BLOCK = 32
LAYERS = 4


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(work):
    for file, want in FILES.items():
        path = work / file.rsplit("/", 1)[-1]
        if not path.exists():
            print("fetching", file, flush=True)
            urllib.request.urlretrieve(f"{EXPORT}/{file}", path)
        if (got := sha256(path)) != want:
            sys.exit(f"{path} has SHA-256 {got}, not {want}")


def in_blocks(w, bits):
    """A table for MatMulNBits (rows are what comes out): in blocks of 32
    numbers with a scale and a zero each."""
    top = 2**bits - 1
    rows, columns = w.shape
    w = np.pad(w, ((0, 0), (0, -columns % BLOCK))).reshape(rows, -1, BLOCK)
    low, high = np.minimum(w.min(2), 0), np.maximum(w.max(2), 0)
    scale = np.maximum((high - low) / top, 1e-12).astype("float32")
    zero = np.clip(np.rint(-low / scale), 0, top).astype("uint8")
    small = np.clip(np.rint(w / scale[..., None]) + zero[..., None], 0, top).astype("uint8")
    if bits == 4:
        small = small[..., ::2] | small[..., 1::2] << 4
        zero = np.pad(zero, ((0, 0), (0, zero.shape[1] % 2)))
        zero = zero[:, ::2] | zero[:, 1::2] << 4
    return small, scale, zero


def convolutions(graph, bits):
    """1x1 convolutions as matrix products in so many bits."""
    tables = {t.name: t for t in graph.initializer}
    nodes, done = [], []
    for n in graph.node:
        w = tables.get(n.input[1]) if n.op_type == "Conv" else None
        if w is None or len(w.dims) != 3 or w.dims[2] != 1 or w.dims[1] == 1:
            nodes.append(n)
            continue
        name, out = n.input[1], n.output[0]
        parts = in_blocks(numpy_helper.to_array(w)[:, :, 0], bits)
        graph.initializer.extend(numpy_helper.from_array(a, name + end) for a, end in zip(parts, (".q", ".s", ".z")))
        nodes += [
            helper.make_node("Transpose", [n.input[0]], [out + ".in"], perm=[0, 2, 1]),
            helper.make_node("MatMulNBits", [out + ".in", name + ".q", name + ".s", name + ".z"], [out + ".m"], domain="com.microsoft",
                             K=w.dims[1], N=w.dims[0], bits=bits, block_size=BLOCK, accuracy_level=4),
            helper.make_node("Add", [out + ".m", n.input[2]], [out + ".b"]),
            helper.make_node("Transpose", [out + ".b"], [out], perm=[0, 2, 1]),
        ]
        done.append(name)
    kept = [t for t in graph.initializer if t.name not in done]
    del graph.node[:], graph.initializer[:]
    graph.node.extend(nodes)
    graph.initializer.extend(kept)
    return len(done)


def looked_up(graph, name):
    """The table `name`, which rows are taken from, in 8 bits with a scale for each."""
    tables = {t.name: t for t in graph.initializer}
    w = numpy_helper.to_array(tables[name])
    scale = np.maximum(np.abs(w).max(1, keepdims=True) / 127, 1e-12).astype("float32")
    small = np.rint(w / scale).astype("int8")
    nodes = []
    for n in graph.node:
        if n.op_type == "Gather" and n.input[0] == name:
            ids, out = n.input[1], n.output[0]
            nodes += [
                helper.make_node("Gather", [name + ".q", ids], [out + ".q"]),
                helper.make_node("Gather", [name + ".s", ids], [out + ".s"]),
                helper.make_node("Cast", [out + ".q"], [out + ".f"], to=TensorProto.FLOAT),
                helper.make_node("Mul", [out + ".f", out + ".s"], [out]),
            ]
        else:
            assert name not in n.input
            nodes.append(n)
    kept = [t for t in graph.initializer if t.name != name]
    del graph.node[:], graph.initializer[:]
    graph.node.extend(nodes)
    graph.initializer.extend(kept + [numpy_helper.from_array(small, name + ".q"), numpy_helper.from_array(scale, name + ".s")])


def split(writer):
    """Into what gets the encoder's sound ready for each layer, and what
    writes the next word with that."""
    graph = writer.graph
    ready = [f"{kind}_{layer}" for layer in range(LAYERS) for kind in ("sound_keys", "sound_values")]
    before = [f"{kind}_{layer}" for layer in range(LAYERS) for kind in ("past_keys", "past_values")]
    after = [f"{kind}_{layer}" for layer in range(LAYERS) for kind in ("keys", "values")]
    names = {"/Slice_output_0": "encoder_hidden_states", "encoder_hidden_states": "encoder_hidden_states"}
    drop = []
    for i in range(2 * LAYERS):
        of = f"{i // 2}", ("key", "value")[i % 2]
        names[f"past_key_values.{of[0]}.decoder.{of[1]}"] = before[i]
        names[f"present.{of[0]}.decoder.{of[1]}"] = after[i]
        # Nothing's there before the first step, so what's joined to that is all.
        out = f"present.{of[0]}.encoder.{of[1]}"
        (join,) = [n for n in graph.node if out in n.output]
        assert join.op_type == "Concat" and join.input[0] == f"past_key_values.{of[0]}.encoder.{of[1]}" and len(join.input) == 2
        drop.append(out)
        names[out] = names[join.input[1]] = ready[i]
    nodes = [n for n in graph.node if n.output[0] not in drop and n.output[0] != "/Slice_output_0"]
    for n in nodes:
        for side in n.input, n.output:
            for i, name in enumerate(side):
                side[i] = names.get(name, name)
    heads = {v.name: v for v in [*graph.input, *graph.output]}

    def value(name, dims):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, dims)

    heard = heads["encoder_hidden_states"]
    ids = helper.make_tensor_value_info("input_ids", TensorProto.INT64, [1, "written"])
    values = {n: value(n, [1, 8, "heard", 128]) for n in ready}
    values |= {n: value(n, [1, 4, "before", 128]) for n in before} | {n: value(n, [1, 4, "after", 128]) for n in after}
    values["logits"] = value("logits", [1, "written", 16384])
    del graph.node[:], graph.input[:], graph.output[:], graph.value_info[:]
    graph.node.extend(nodes)
    graph.input.extend([ids, heard, *(values[n] for n in before)])
    graph.output.extend([values["logits"], *(values[n] for n in after)])
    graph.value_info.extend(values[n] for n in ready)
    parts = Extractor(writer)
    first = parts.extract_model(["encoder_hidden_states"], ready)
    for n in first.graph.node:
        # Only asked how many clips there are at once.
        if "input_ids" in n.input:
            assert n.op_type == "Shape"
            n.input[0] = "encoder_hidden_states"
    return first, parts.extract_model(["input_ids", *ready, *before], ["logits", *after])


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    work = Path(sys.argv[1])
    out = work / "cohere-nano"
    out.mkdir(parents=True, exist_ok=True)
    fetch(work)

    encoder = onnx.load(work / "encoder_model_q4.onnx")
    print(convolutions(encoder.graph, 4), "convolutions made smaller")
    onnx.save(encoder, out / "encoder.onnx")

    writer = onnx.load(work / "decoder_model_merged_q4.onnx")
    looked_up(writer.graph, "embed.weight")
    ready, write = split(writer)
    onnx.checker.check_model(ready)
    onnx.checker.check_model(write)
    onnx.save(ready, out / "ready.onnx")
    onnx.save(write, out / "write.onnx")

    model = json.loads((work / "tokenizer.json").read_text())["model"]
    pieces = [p for p, _ in sorted(model["vocab"].items(), key=lambda p: p[1])]
    assert list(range(len(pieces))) == sorted(model["vocab"].values())
    merges = [p.split(" ") if isinstance(p, str) else p for p in model["merges"]]
    tokens = json.dumps({"pieces": pieces, "merges": merges}, ensure_ascii=False, separators=(",", ":"))
    (out / "tokens.json").write_text(tokens, encoding="utf-8")

    sums = [f"{sha256(p)}  {p.name}\n" for p in sorted(out.iterdir())]
    (Path(__file__).parent / "sha256.txt").write_text("".join(sums))
    print("".join(sums), end="")


if __name__ == "__main__":
    main()
