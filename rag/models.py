"""The two local models, run with ONNX Runtime. Download them with: python -m rag.models"""
import hashlib
import json
import math
import struct
import urllib.request
from pathlib import Path

import numpy as np

FOLDER = Path(__file__).parent.parent / "models"
QUESTION_INSTRUCTION = "Represent this sentence for searching relevant passages: "
MAX_TOKENS = 512        # the most bge-small can read at once

BGE = ("bge-small-en-v1.5", "BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a")
ETTIN = ("ettin-reranker-17m-v1", "cross-encoder/ettin-reranker-17m-v1", "9e4aa35321a6dd1a43ca313f500c4b4f7cfb5cc6")
# model, path on Hugging Face, saved as, SHA-256
FILES = [
    (BGE, "onnx/model.onnx", "model.onnx", "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35"),
    (BGE, "tokenizer.json", "tokenizer.json", "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"),
    (ETTIN, "onnx/model.onnx", "model.onnx", "2a375ccea150a4df925a47884b510eeb4bd6227ca6fffdbbc62ca2284bfe6211"),
    (ETTIN, "tokenizer.json", "tokenizer.json", "28c5e078e4c52aa37cf0e6de1a212878f3dbd58dd1c70466298efe0b6b86db35"),
    (ETTIN, "2_Dense/model.safetensors", "2_Dense.safetensors", "85e9596d9250a871deb159fb5db6979e910b4cf181d05c806733c49bc43d47c8"),
    (ETTIN, "3_LayerNorm/model.safetensors", "3_LayerNorm.safetensors", "de99fa351fb4badb74b56e85fa70b5bbd3fcf4d0e74de79eb749dba1e9e28b4a"),
    (ETTIN, "4_Dense/model.safetensors", "4_Dense.safetensors", "654827171b89c76d19d663162243f38d63d1ba812ac1ec9c1b36512f1a8e9ce8"),
]


def missing_files():
    return [f for f in FILES if not (FOLDER / f[0][0] / f[2]).exists()]


def download():
    for (name, repo, version), path, saved_as, expected in missing_files():
        print(f"Downloading {name}/{saved_as}")
        with urllib.request.urlopen(f"https://huggingface.co/{repo}/resolve/{version}/{path}") as page:
            data = page.read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"{name}/{saved_as} is not the expected file")
        (FOLDER / name).mkdir(parents=True, exist_ok=True)
        (FOLDER / name / saved_as).write_bytes(data)


class Model:
    """An ONNX model and its tokenizer."""

    def __init__(self, name, pad_token):
        import onnxruntime
        from tokenizers import Padding, Tokenizer

        if missing_files():
            raise FileNotFoundError("Models are missing. Run: python -m rag.models")
        self.folder = FOLDER / name
        self.tokenizer = Tokenizer.from_file(str(self.folder / "tokenizer.json")).compile()
        self.padding = Padding(pad_id=self.tokenizer.token_to_id(pad_token), pad_token=pad_token)
        self.session = onnxruntime.InferenceSession(str(self.folder / "model.onnx"), providers=["CPUExecutionProvider"])
        self.inputs = [i.name for i in self.session.get_inputs()]

    def first_token(self, items, max_tokens):
        """The model's output for the first token, which stands for the whole text (CLS pooling)."""
        from tokenizers import Truncation

        encoded = self.tokenizer.encode_batch(items, padding=self.padding, truncation=Truncation(max_tokens))
        values = {
            "input_ids": [e.ids for e in encoded],
            "attention_mask": [e.attention_mask for e in encoded],
            "token_type_ids": [e.type_ids for e in encoded],
        }
        return self.session.run(None, {n: np.array(values[n], dtype=np.int64) for n in self.inputs})[0][:, 0]


class Embedder(Model):
    def __init__(self):
        super().__init__(BGE[0], "[PAD]")

    def count_tokens(self, text):
        return len(self.tokenizer.encode(text))

    def passages(self, texts, batch=16):
        """One vector of length 1 per text, in the order given."""
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))     # similar lengths together is faster
        vectors = np.zeros((len(texts), 384), dtype=np.float32)
        for start in range(0, len(order), batch):
            chosen = order[start:start + batch]
            vectors[chosen] = self.first_token([texts[i] for i in chosen], MAX_TOKENS)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def question(self, text):
        return self.passages([QUESTION_INSTRUCTION + text])[0]


def split_long(before, body, count_tokens, overlap=50):
    """Split a text that is too long for the model into overlapping pieces, each starting with `before`."""
    whole = f"{before} {body}".strip()
    if count_tokens(whole) <= MAX_TOKENS:
        return [whole]
    parts, start, pieces = body.split(), 0, []
    while True:
        end = len(parts)
        while count_tokens(piece := f"{before} {' '.join(parts[start:end])}".strip()) > MAX_TOKENS:
            end -= max(1, (end - start) // 10)
            if end - start <= overlap:
                raise ValueError("The parent text leaves no room for the paragraph")
        pieces.append(piece)
        if end == len(parts):
            return pieces
        start = end - overlap


def read_weights(path):
    """Read the numbers in a small .safetensors file."""
    data = path.read_bytes()
    size = struct.unpack("<Q", data[:8])[0]
    layout = json.loads(data[8:8 + size])
    weights = {}
    for name, info in layout.items():
        if name != "__metadata__":
            start, end = info["data_offsets"]
            values = np.frombuffer(data[8 + size + start:8 + size + end], dtype="<f4")
            weights[name.split(".")[-1]] = values.reshape(info["shape"])
    return weights


class Reranker(Model):
    """Scores a question and a paragraph together. The official ONNX file stops before the
    model's last three small layers, so those are applied here from the official weights."""

    def __init__(self):
        super().__init__(ETTIN[0], "[PAD]")
        self.dense, self.norm, self.last = (
            read_weights(self.folder / f"{name}.safetensors") for name in ("2_Dense", "3_LayerNorm", "4_Dense"))

    def scores(self, question, passages):
        x = self.first_token([(question, p) for p in passages], 1024) @ self.dense["weight"].T
        x = x * 0.5 * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))                        # GELU
        x = (x - x.mean(1, keepdims=True)) / np.sqrt(x.var(1, keepdims=True) + 1e-5)        # layer norm
        x = x * self.norm["weight"] + self.norm["bias"]
        return (x @ self.last["weight"].T + self.last["bias"]).ravel()


if __name__ == "__main__":
    download()
    print("Both models are ready.")
