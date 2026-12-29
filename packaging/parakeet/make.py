#!/usr/bin/env python3
"""Make the files Parakeet is downloaded as (crates/fsc-audio/src/parakeet.rs):

    python3 -m venv /tmp/v && /tmp/v/bin/pip install onnx numpy
    /tmp/v/bin/python packaging/parakeet/make.py WORK    # 2.5 GB to download, 1.4 GB made

They go to WORK/parakeet-ultra, and their SHA-256 to packaging/parakeet/sha256.txt,
for packaging/release/model_hashes.py.

The model is Moondream's Parakeet Ultra, a further training of NVIDIA's
parakeet-tdt-0.6b-v3 (both CC BY 4.0), from Olicorne's export to ONNX. What's
changed here:

- The encoder's tables are stored in 8 bits, each column with its own scale.
  Unsigned: with signed ones ONNX Runtime's sums overflow on processors
  without VNNI (Intel before 2019, AMD before Zen 4), and it hears nonsense.
  Letters heard wrong in 24 languages: 3.1%, as with the export's own 8 bits,
  in half the time.
- Its 1x1 convolutions are written as the matrix products they are, so that
  goes for them too.
- The encoder is made a second time for graphics cards, which ONNX Runtime
  gives no such sums: also in 8 bits, with a scale for every 32 numbers. It
  hears as well as the other. (In 4 bits it would be 310 MB smaller, but gets
  11.4% of the words wrong, not 10.8%.)
- What writes the words is split in two, so that what it expects next is
  worked out once for each word, not at each step.

One table is read at a time: it takes 1.5 GB of memory, not 8.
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

EXPORT = "https://huggingface.co/Olicorne/parakeet-tdt-0.6b-v3-ultra-onnx/resolve/1024c48eabd5238be40858ec784ddd2c67ab0a5a/fp32"
MOONDREAM = "https://huggingface.co/moondream/parakeet-ultra/resolve/73175eb7aeb0d82f1e2a6b53b3aabc10a90bcd0b"
FILES = {
    "encoder-model.onnx": (EXPORT, "af8d232c654c696eb07a3cf9fa164a9649209b759409e6ec9913f8155d255a23"),
    "encoder-model.onnx.data.000": (EXPORT, "2762ecdbc59be479843dca0140e49300fd6e98ec994e19d0a7003308f0b3282d"),
    "encoder-model.onnx.data.001": (EXPORT, "d26ce092d3291e893f79794cb06306f6d18390dee332330d68fc4b096b4762f3"),
    "decoder_joint-model.onnx": (EXPORT, "7fa05c5183dfc89dbb0f34d4b2e7935f877762f2438bbcc79729f4e2d00eb041"),
    "decoder_joint-model.onnx.data": (EXPORT, "5d6873a9bf49b704270a3e3dcc6c71090e1edd3248c6499b5d3cadd9f23dbcec"),
    "tokenizer.json": (MOONDREAM, "bd321b096832a3f270bd3b2a88823957920f1a5c5ada71114a26ea729d0cbe91"),
}
# What's between the two halves of the writer.
EXPECTS = "heard_words"


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(work):
    for name, (base, want) in FILES.items():
        path = work / name
        if not path.exists():
            print("fetching", name, flush=True)
            urllib.request.urlretrieve(f"{base}/{name}", path)
        if (got := sha256(path)) != want:
            sys.exit(f"{path} has SHA-256 {got}, not {want}")


def table(tensor, folder):
    """A table's numbers, left on disk where they're in a file beside it."""
    at = {e.key: e.value for e in tensor.external_data}
    if not at:
        return numpy_helper.to_array(tensor)
    kind = helper.tensor_dtype_to_np_dtype(tensor.data_type)
    return np.memmap(folder / at["location"], kind, "r", int(at.get("offset", 0)), tuple(tensor.dims))


def in_blocks(w):
    """A table for MatMulNBits: turned, and in blocks of 32 numbers with a
    scale and a zero each."""
    w = np.asarray(w).T.astype("float32")
    rows, columns = w.shape
    w = np.pad(w, ((0, 0), (0, -columns % 32))).reshape(rows, -1, 32)
    low, high = np.minimum(w.min(2), 0), np.maximum(w.max(2), 0)
    scale = np.maximum((high - low) / 255, 1e-12).astype("float32")
    zero = np.clip(np.rint(-low / scale), 0, 255).astype("uint8")
    small = np.clip(np.rint(w / scale[..., None]) + zero[..., None], 0, 255).astype("uint8")
    return small, scale.reshape(-1), zero.reshape(-1)


def compress(graph, folder, graphics=False):
    """The fixed tables of matrix products in 8 bits, the rest put in whole."""
    tables = {t.name: t for t in graph.initializer}
    nodes, new, done, counted = [], [], set(), set()

    def product_on_graphics(x, name, numbers, out):
        w = numbers()
        if name not in done:
            new.extend(numpy_helper.from_array(a, name + end) for a, end in zip(in_blocks(w), (".q", ".s", ".z")))
            done.add(name)
        nodes.append(helper.make_node("MatMulNBits", [x, name + ".q", name + ".s", name + ".z"], [out], domain="com.microsoft",
                                      K=w.shape[0], N=w.shape[1], bits=8, block_size=32))

    def product_on_cpu(x, name, numbers, out):
        if name not in done:
            w = np.asarray(numbers())
            low, high = np.minimum(w.min(0), 0), np.maximum(w.max(0), 0)
            scale = np.maximum((high - low) / 255, 1e-12).astype("float32")
            zero = np.clip(np.rint(-low / scale), 0, 255).astype("uint8")
            small = np.clip(np.rint(w / scale) + zero, 0, 255).astype("uint8")
            new.extend(numpy_helper.from_array(a, name + end) for a, end in ((small, ".q"), (scale, ".s"), (zero, ".z")))
            done.add(name)
        if x not in counted:
            nodes.append(helper.make_node("DynamicQuantizeLinear", [x], [x + ".q", x + ".s", x + ".z"]))
            counted.add(x)
        nodes.extend([
            helper.make_node("MatMulInteger", [x + ".q", name + ".q", x + ".z", name + ".z"], [out + ".i"]),
            helper.make_node("Cast", [out + ".i"], [out + ".f"], to=TensorProto.FLOAT),
            helper.make_node("Mul", [x + ".s", name + ".s"], [out + ".s"]),
            helper.make_node("Mul", [out + ".f", out + ".s"], [out]),
        ])

    product = product_on_graphics if graphics else product_on_cpu
    for n in graph.node:
        w = tables.get(n.input[1]) if len(n.input) > 1 else None
        if n.op_type == "MatMul" and w is not None and len(w.dims) == 2:
            product(n.input[0], n.input[1], lambda: table(w, folder), n.output[0])
        elif n.op_type == "Conv" and w is not None and len(w.dims) == 3 and w.dims[2] == 1 and w.dims[1] > 1:
            x, out = n.input[1] + ".in", n.output[0]
            nodes.append(helper.make_node("Transpose", [n.input[0]], [x], perm=[0, 2, 1]))
            product(x, n.input[1], lambda: table(w, folder)[:, :, 0].T, out + ".m")
            last = out + ".m"
            if len(n.input) > 2:
                nodes.append(helper.make_node("Add", [last, n.input[2]], [out + ".b"]))
                last = out + ".b"
            nodes.append(helper.make_node("Transpose", [last], [out], perm=[0, 2, 1]))
        else:
            nodes.append(n)
    kept = [numpy_helper.from_array(np.array(table(t, folder)), t.name) for t in graph.initializer if t.name not in done]
    del graph.node[:], graph.initializer[:]
    graph.node.extend(nodes)
    graph.initializer.extend(kept + new)
    return len(done)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    work = Path(sys.argv[1])
    out = work / "parakeet-ultra"
    out.mkdir(parents=True, exist_ok=True)
    fetch(work)

    for name, graphics in ("encoder.onnx", False), ("encoder-gpu.onnx", True):
        encoder = onnx.load(work / "encoder-model.onnx", load_external_data=False)
        print(name, compress(encoder.graph, work, graphics), "tables made smaller")
        if graphics:
            encoder.opset_import.append(helper.make_opsetid("com.microsoft", 1))
        onnx.save(encoder, out / name)
        del encoder

    writer = onnx.load(work / "decoder_joint-model.onnx")
    for n in writer.graph.node:
        for names in (n.input, n.output):
            for i, name in enumerate(names):
                if name == "/joint/pred/Add_output_0":
                    names[i] = EXPECTS
    del writer.graph.value_info[:]
    writer.graph.value_info.append(helper.make_tensor_value_info(EXPECTS, TensorProto.FLOAT, ["b", "u", 640]))
    parts = Extractor(writer)
    memory = ["input_states_1", "input_states_2"], ["output_states_1", "output_states_2"]
    onnx.save(parts.extract_model(["targets", *memory[0]], [EXPECTS, *memory[1]]), out / "predict.onnx")
    join = parts.extract_model(["encoder_outputs", EXPECTS], ["outputs"])
    compress(join.graph, work)
    onnx.save(join, out / "join.onnx")

    model = json.loads((work / "tokenizer.json").read_text())["model"]
    pieces = [p for p, _ in sorted(model["vocab"].items(), key=lambda p: p[1])]
    assert list(range(len(pieces))) == sorted(model["vocab"].values())
    merges = [p.split(" ") if isinstance(p, str) else p for p in model["merges"]]
    tokens = json.dumps({"pieces": pieces, "merges": merges}, ensure_ascii=False, separators=(",", ":"))
    (out / "tokens.json").write_text(tokens, encoding="utf-8")

    sums = [f"{sha256(p)}  {p.name}\n" for p in sorted(out.iterdir())]
    (Path(__file__).parent / "sha256.txt").write_text("".join(sums))
    print("".join(sums), end="")


main()
