"""Native Qwen4 Lightning draft head and batch-one greedy verification."""

import numpy as np

from native_stages import VERIFY_ROWS


def mtp_extents(checkpoint):
    from native_stages import Weights

    weights = Weights(checkpoint)
    ranges = {}
    for name, shard in weights.index.items():
        if name.startswith("mtp."):
            a = weights.tensor(name)
            ranges[name] = {"shard": shard, "offset": a.offset, "bytes": a.nbytes}
    if not ranges:
        raise ValueError("checkpoint has no embedded MTP head")
    return ranges


def _fc(device, bindings, name, source, rows):
    """The installed head uses affine Q8, group size 64 for both FCs."""
    width = 2048
    padded = (rows + 31) // 32 * 32
    output = device.alloc(padded * width * 2)
    params = [bindings[f"mtp.{name}.{suffix}"] for suffix in ("weight", "scales", "biases")]
    if (device.sizes[params[0]] != width * width or
            any(device.sizes[h] != width * (width // 64) * 2 for h in params[1:])):
        raise ValueError(f"unsupported MTP Q8 layout for {name}")
    if rows == 1:
        device.op("affine_vector", [source, *params, output, device.dummy, device.dummy],
                  [width, width, 8, 64, 0], (width, 1, 1))
    elif rows <= 5:
        device.op("affine_short_batch", [source, *params, output],
                  [width, width, 8, 64, rows], (width // 4, (rows + 3) // 4, 1))
    else:
        device.op("affine_short_nax", [source, *params, output],
                  [width, width, 8, 64, rows], (width // 32, (rows + 15) // 16, 1), 256)
    return output


def fuse_inputs(device, bindings, embedding, hidden, rows):
    """Encode the installed head's two centered norms, Q8 projections and BF16 sum."""
    if not 1 <= rows <= 8:
        raise ValueError("MTP verification supports one to eight token rows")
    padded = (rows + 31) // 32 * 32
    inputs = []
    for name, width, source in (("embedding", 2048, embedding), ("hidden", 8192, hidden)):
        norm = bindings[f"mtp.pre_fc_norm_{name}.weight"]
        if device.sizes[norm] != width * 2 or device.sizes[source] < rows * width * 2:
            raise ValueError(f"invalid MTP {name} extent")
        normalized = device.alloc(padded * width * 2)
        device.op("mtp_input_norm", [source, norm, normalized], [width], (rows, 1, 1), 256)
        inputs.append(_fc(device, bindings, "fc_" + name, normalized, rows * (width // 2048)))
    out = device.alloc(padded * 8192 * 2)
    device.flat("mtp_add_embedding", [*inputs, out], rows * 8192, rows)
    return out


class NativeMTP:
    def __init__(self, device, engine, vocabulary, checkpoint, capacity, *, full_history=False,
                 draft_vocab_limit=None):
        from native_stages import AttentionCache

        self.device, self.engine, self.vocabulary = device, engine, vocabulary
        self.bindings = device.bind_mtp(checkpoint)
        self.capacity = capacity
        self.full_history = full_history
        self.draft_vocab_limit = vocabulary.size if draft_vocab_limit is None else draft_vocab_limit
        if not 1 <= self.draft_vocab_limit <= vocabulary.size:
            raise ValueError("invalid draft vocabulary limit")
        index_norm = self.bindings["mtp.layers.0.self_attn.indexer.k_layernorm.weight"]
        self.cache = AttentionCache(device, capacity, index_norm)
        self.offset = 0

    def rewind(self, offset):
        # Each append overwrites reverted KV rows and rebuilds completed index blocks.
        if not 0 <= offset <= self.offset:
            raise ValueError("invalid MTP rewind")
        self.offset = offset

    def prime(self, residuals, following_ids):
        """Retain prompt history for the known, shifted prompt tokens."""
        if len(following_ids):
            self.advance(residuals, following_ids, predict=False)

    def advance(self, hidden, token_ids, *, predict=True):
        """Append confirmed or speculative pairs, optionally returning the last draft."""
        rows = len(token_ids)
        hidden = np.asarray(hidden)
        if (not 1 <= rows <= 8 or self.offset + rows > self.capacity or
                hidden.dtype != np.uint16 or hidden.size != rows * 8192):
            raise ValueError("MTP needs one BF16 four-stream residual for each token")
        d = self.device
        with d.scratch_scope():
            x = d.upload(np.ascontiguousarray(hidden.reshape(rows, 8192)))
            emb = self.vocabulary.embed(token_ids, streams=1)
            fused = fuse_inputs(d, self.bindings, emb, x, rows)
            if not predict and not self.full_history:
                # This head has one sparse attention layer. Only its K/V and
                # index history survive a fold; all following outputs are transient.
                hc = self.engine._stage("mtp.layers.0.attn_hyper_connection",
                                        "attn_hyper_connection", fused, rows, self.offset)
                positions = d.upload(np.arange(self.offset, self.offset + rows, dtype=np.int32))
                self.engine._stage("mtp.layers.0.self_attn", "self_attn",
                                   hc.outputs["output.0"][0], rows, self.offset,
                                   attention_cache=self.cache, position_handle=positions, cache_only=True)
            else:
                streams, branch, inject = self.engine.encode_layer(
                    "mtp.layers.0", fused, token_ids, self.offset, attention_cache=self.cache)
            if predict:
                mixed, residual = self.engine.encode_mixer(
                    "mtp.hyper_connection_mixer", streams, rows, write=(branch, inject))
                logits = self.vocabulary.project(mixed, rows, size=self.draft_vocab_limit, plan_rows=1)
                token = self.vocabulary.greedy(logits, size=self.draft_vocab_limit)
            d.flush()
            tail = d.view(residual, (rows, 8192), "uint16")[-1].copy() if predict else None
        self.offset += rows
        return (token, tail) if predict else None


class NativeTarget:
    """Batch verification through the same native trunk and vocabulary as greedy decode."""

    def __init__(self, engine, vocabulary):
        self.engine = engine
        self.vocabulary = vocabulary

    @property
    def position(self):
        return self.engine.position

    def checkpoint(self):
        return self.engine.checkpoint()

    def restore(self, checkpoint):
        self.engine.restore(checkpoint)

    def verify(self, ids):
        rows = len(ids)
        self.engine.d.verify_rows = rows <= VERIFY_ROWS
        self.engine.d.capture_verify_states = 1 < rows <= VERIFY_ROWS
        try:
            self.engine.forward(ids, self.vocabulary.embed(ids),
                                on_encoded=lambda mixed: self.vocabulary.encode_greedy_rows(mixed, rows))
        finally:
            self.engine.d.verify_rows = False
            self.engine.d.capture_verify_states = False
        residuals = self.engine.d.read(self.engine.last_residual, (rows, 8192), np.uint16)
        return list(zip(self.vocabulary.read_greedy_rows(rows), residuals, strict=True))

    def restore_prefix(self, checkpoint, ids, count):
        self.engine.restore_prefix(checkpoint, ids, count)


def speculative_greedy(target, head, first_token, first_hidden, max_tokens, depth=3,
                       *, batch_verify=False):
    """Return fixed-budget tokens and acceptance counts, leaving the last token pending.

    target.verify(ids) appends the IDs and returns one (greedy ID, base residual)
    per row. Its checkpoint must restore recurrent, PLE and indexed KV state.
    Ordinary verification uses exactly the single-row native decode path. The
    experimental batch path needs target checkpoint/restore on a rejected guess.
    Confirmed head entries always use the corresponding verified base residual.
    """
    if not 1 <= depth <= 7 or max_tokens < 0:
        raise ValueError("invalid MTP generation budget or draft depth")
    tokens = [int(first_token)] if max_tokens else []
    hidden = first_hidden
    proposed = accepted = verifications = replays = target_calls = 0
    while len(tokens) < max_tokens:
        remaining = max_tokens - len(tokens)
        if batch_verify:
            # Mirror qd_verify_span before drafting, including the pending row.
            for end in (1023, 1024, 2051, 8192, 32768, 65536):
                if target.position < end:
                    remaining = min(remaining, end - target.position)
                    break
        guesses = []
        pending = tokens[-1]
        head_start = head.offset
        draft_token, draft_hidden = pending, hidden
        for _ in range(min(depth, remaining - 1)):
            draft_token, draft_hidden = head.advance(draft_hidden, [draft_token])
            guesses.append(int(draft_token))
        inputs = [pending, *guesses]
        if batch_verify:
            snapshot = target.checkpoint() if guesses else None
            verified = target.verify(inputs)
            target_calls += 1
            if len(verified) != len(inputs):
                raise ValueError("target verification returned a different row count")
            keep = next((i for i, g in enumerate(guesses) if verified[i][0] != g), len(guesses))
            if keep < len(guesses):
                if hasattr(target, "restore_prefix") and len(inputs) <= VERIFY_ROWS:
                    target.restore_prefix(snapshot, inputs, keep + 1)
                    verified = verified[:keep + 1]
                else:
                    target.restore(snapshot)
                    verified = target.verify(inputs[:keep + 1])
                    target_calls += 1
                    if (len(verified) != keep + 1 or
                            any(verified[i][0] != guesses[i] for i in range(keep))):
                        raise RuntimeError("replayed target disagrees with an accepted draft")
                    replays += 1
        else:
            # A rejected token never reaches the trunk's KV, recurrent or PLE history.
            verified = []
            keep = 0
            for i, token in enumerate(inputs):
                (row,) = target.verify([token])
                verified.append(row)
                target_calls += 1
                if i == len(guesses) or row[0] != guesses[i]:
                    break
                keep += 1
        verifications += 1
        proposed += len(guesses)
        accepted += keep
        if guesses:
            # The first draft append used the actual trunk residual. Later
            # ones used the chained draft hidden and must be folded again.
            head.rewind(head_start + 1)
            if keep:
                head.advance(np.stack([v[1] for v in verified[:keep]]), guesses[:keep], predict=False)
        else:
            head.advance(hidden, [pending], predict=False)
        tokens.extend(guesses[:keep])
        token, hidden = verified[-1]
        tokens.append(int(token))
    return tokens, {"verifier": "experimental_batch" if batch_verify else "single_row",
                    "proposed": proposed, "accepted": accepted, "target_calls": target_calls,
                    "verification_blocks": verifications, "replayed_prefixes": replays}
