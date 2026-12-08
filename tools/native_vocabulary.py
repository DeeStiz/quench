"""Token embedding and greedy Q6 vocabulary projection for the installed Qwen4."""
import numpy as np


class NativeVocabulary:
    size = 248320
    hidden_size = 2048
    # pinned MLX projects the Q6 head with its tiled matmul from 17 rows; the
    # last row's logits then follow that kernel's order, not the vector form.
    tiled_rows = 17
    # Below that it uses affine_qmv_wide from 2 rows and affine_qmv_nax from
    # 6, whose orders vocab_project_q6_wide and _nax follow for one row.
    nax_rows = 6

    def __init__(self, device, handles):
        self.d = device
        self.embedding, self.head = (
            [handles[f"{prefix}.{suffix}"] for suffix in ("weight", "scales", "biases")]
            for prefix in ("language_model.model.embed_tokens", "language_model.lm_head")
        )
        for tensors, width in ((self.embedding, 2048), (self.head, 1536)):
            expected = [self.size * width, self.size * 32 * 2, self.size * 32 * 2]
            if [device.sizes[h] for h in tensors] != expected:
                raise ValueError("unexpected Qwen4 vocabulary tensor sizes")
        self.blocks = (self.size + 255) // 256
        alloc = getattr(device, "persistent_alloc", device.alloc)
        self.scores = alloc(self.size * 2)
        self.winners = alloc(self.blocks * 4)
        self.token = alloc(4)
        self.row_tokens = []
        self.batch_scores = {}
        self.tiled = None
        self.embedding_buffers = {}

    def embed(self, token_ids, streams=4):
        if streams not in (1, 4) or not len(token_ids):
            raise ValueError("expected tokens and one or four embedding streams")
        if any(not 0 <= ident < self.size for ident in token_ids):
            raise ValueError("token ID outside the vocabulary")
        d = self.d
        padded = (len(token_ids) + 31) // 32 * 32
        key = padded, streams
        if key not in self.embedding_buffers:
            alloc = getattr(d, "persistent_alloc", d.alloc)
            self.embedding_buffers[key] = alloc(padded * 4), alloc(padded * streams * self.hidden_size * 2)
        ids, output = self.embedding_buffers[key]
        d.view(ids, (len(token_ids),), "uint32")[:] = np.asarray(token_ids, dtype=np.uint32)
        d.flat("vocab_embed_q8", [ids, *self.embedding, output],
               len(token_ids) * self.hidden_size, len(token_ids), streams)
        return output

    def project(self, hidden, rows, row=-1, size=None, plan_rows=None):
        """Logits of one row, in the order pinned MLX projects a chunk of
        plan_rows (default rows); verify rows pass 1, its row-exact order."""
        if row < 0:
            row += rows
        if not 0 <= row < rows:
            raise ValueError("logit row outside the hidden state")
        plan = rows if plan_rows is None else plan_rows
        size = self.size if size is None else size
        if not 1 <= size <= self.size:
            raise ValueError("invalid vocabulary projection size")
        if plan >= self.tiled_rows:
            return self._project_tiled(hidden, row)
        if plan >= self.nax_rows and size % 32 == 0:
            self.d.op("vocab_project_q6_nax", [hidden, *self.head, self.scores],
                      [row, size], (size // 32, 1, 1), 256)
            return self.scores
        if plan >= 2:
            self.d.op("vocab_project_q6_wide", [hidden, *self.head, self.scores],
                      [row, size], ((size + 7) // 8, 1, 1), 64)
            return self.scores
        self.d.op("vocab_project_q6", [hidden, *self.head, self.scores],
                  [row, size], ((size + 7) // 8, 1, 1), 64)
        return self.scores

    def _project_tiled(self, hidden, row):
        """One row through the staged Q6 tile; logits start at the returned buffer."""
        d = self.d
        if self.tiled is None:
            alloc = getattr(d, "persistent_alloc", d.alloc)
            # The first SIMD group of a 64-row tile reads and writes 16 rows.
            self.tiled = alloc(64 * self.hidden_size * 2), alloc(16 * self.size * 2)
            d.view(self.tiled[0], (64 * self.hidden_size,), np.uint16)[:] = 0
        source, logits = self.tiled
        d.flat("copy_bf16_from", [hidden, source], self.hidden_size, self.hidden_size,
               row * self.hidden_size)
        d.op("affine_staged_q6", [source, *self.head, logits, d.dummy, d.dummy],
             [self.hidden_size, self.size, 1, 64, 0, 1], (self.size // 64, 1, 1), 128)
        return logits

    def greedy(self, logits, size=None):
        d = self.d
        size = self.size if size is None else size
        if not 1 <= size <= self.size:
            raise ValueError("invalid vocabulary projection size")
        blocks = (size + 255) // 256
        d.op("vocab_argmax", [logits, d.dummy, self.winners], [size, blocks, 0], (blocks, 1, 1), 256)
        d.op("vocab_argmax", [logits, self.winners, self.token], [blocks, 1, 1], (1, 1, 1), 256)
        d.flush()
        token = int(d.view(self.token, (1,), "uint32")[0])
        if token >= size:
            raise FloatingPointError("nonfinite vocabulary logits")
        return token

    def encode_greedy_rows(self, hidden, rows):
        """Append row projections and argmax; the caller must submit before reading."""
        d = self.d
        alloc = getattr(d, "persistent_alloc", d.alloc)
        while len(self.row_tokens) < rows:
            self.row_tokens.append(alloc(4))
        if rows in (3, 4):
            if rows not in self.batch_scores:
                self.batch_scores[rows] = alloc(rows * self.size * 2)
            d.op("vocab_project_q6_three" if rows == 3 else "vocab_project_q6_four",
                 [hidden, *self.head, self.batch_scores[rows]],
                 [self.size], ((self.size + 7) // 8, 1, 1), 64)
        for row in range(rows):
            logits = self.batch_scores[rows] if rows in (3, 4) else self.project(hidden, rows, row, plan_rows=1)
            offset = row * self.size if rows in (3, 4) else 0
            d.op("vocab_argmax", [logits, d.dummy, self.winners],
                 [self.size, self.blocks, 0, offset], (self.blocks, 1, 1), 256)
            d.op("vocab_argmax", [logits, self.winners, self.row_tokens[row]],
                 [self.blocks, 1, 1, offset], (1, 1, 1), 256)

    def read_greedy_rows(self, rows):
        """Read the results after the encoded GPU work has completed."""
        d = self.d
        tokens = [int(d.view(handle, (1,), "uint32")[0]) for handle in self.row_tokens[:rows]]
        if any(token >= self.size for token in tokens):
            raise FloatingPointError("nonfinite vocabulary logits")
        return tokens

    def greedy_rows(self, hidden, rows):
        self.encode_greedy_rows(hidden, rows)
        self.d.flush()
        return self.read_greedy_rows(rows)
