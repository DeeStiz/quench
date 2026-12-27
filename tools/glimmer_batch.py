"""Independent last-position multiple choice scores from dense BF16, using Apple MLX CPU."""
import json
import numpy as np
import mlx.core as mx

from muse_glimmer_reference import ShardReader, layer, rms_norm


def groups(items, rows):
    start = 0
    count = 0
    for j, item in enumerate(items):
        n = len(item["ids"])
        if not 0 < n <= rows:
            raise ValueError("sequence outside batch limits")
        if count + n > rows:
            yield items[start:j]
            start = j
            count = 0
        count += n
    if count:
        yield items[start:]


class Batch:
    """Block diagonal attention. Every question starts at position zero."""

    def __init__(self, items, win):
        self.ids = np.concatenate([np.asarray(q["ids"], np.int32) for q in items])
        lengths = np.array([len(q["ids"]) for q in items], np.int32)
        starts = np.repeat(lengths.cumsum() - lengths, lengths)
        idx = np.arange(len(self.ids))
        self.pos = mx.array((idx - starts).astype(np.int32))
        self.end = mx.array((lengths.cumsum() - 1).astype(np.int32))
        allow = (idx[:, None] >= idx) & (idx >= starts[:, None])
        self.full = mx.array(np.where(allow, 0., -1e9).astype(np.float32))
        self.local = mx.array(np.where(allow & (idx > idx[:, None] - win), 0., -1e9).astype(np.float32))
        self.x = None

    def embed(self, reader, tc):
        w = reader.matrix(reader.text + "embed_tokens", tc["hidden_size"], mx.float32, self.ids)
        self.x = rms_norm(w, None, tc["rms_norm_eps"])
        mx.eval(self.x)


class LayerWeights:
    """Read a layer once. Release all of its tensors after the last batch."""

    def __init__(self, reader):
        self.text = reader.text
        self.reader = reader
        self.saved = {}

    def get(self, name):
        if name not in self.saved:
            self.saved[name] = self.reader.get(name)
        return self.saved[name]

    def matrix(self, name, width, dtype):
        if name not in self.saved:
            self.saved[name] = self.reader.matrix(name, width, dtype)
        return self.saved[name]


def advance(batches, reader, tc, i):
    weights = LayerWeights(reader)
    sliding = tc["layer_types"][i] == "sliding_attention"
    for batch in batches:
        mask = batch.local if sliding else batch.full
        batch.x = layer(weights, tc, i, batch.x, batch.pos, mask)


def choices(batches, reader, tc, labels):
    norm = reader.get(reader.text + "norm.weight")
    x = mx.concatenate([b.x[b.end] for b in batches])
    last = rms_norm(x, norm, tc["rms_norm_eps"])
    w = reader.matrix(reader.head, tc["hidden_size"], mx.float32, np.array(labels))
    cap = tc["final_logit_softcapping"]
    scores = (last @ w.T) * tc["output_multiplier"]
    values = np.array(mx.tanh(scores / cap) * cap)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite teacher scores")
    return values


def cpu_scores(model, data):
    mx.set_default_device(mx.cpu)
    mx.set_cache_limit(96 << 20)
    reader = ShardReader(model)
    tc = json.loads((model / "config.json").read_bytes())["text_config"]
    batches = [Batch(group, tc["sliding_window"]) for group in groups(data["items"], 576)]
    for b in batches:
        b.embed(reader, tc)
    for i in range(tc["num_hidden_layers"]):
        advance(batches, reader, tc, i)
    return choices(batches, reader, tc, data["labels"]).tolist()
