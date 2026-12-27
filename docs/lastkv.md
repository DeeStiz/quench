# LastKV 8B fixed-token experiment

The [256K base checkpoint](https://huggingface.co/ZefanCai/LastKV-LLM-8B-Base/tree/735c923431bfc6da880ea4fddc0049675d020e85) runs through a test executable. It has no registered chat family, conversation parking, prefix reuse or speculative decoding. The [measurements](experiments.md#native-lastkv-8b) cover completion only.

## What the runner keeps

The shared decoder applies Llama 3 rotary embedding before learned Q/K normalization. Every layer keeps two chunks of 1,024 rows in a ring. Rows in the current chunk come from that layer. For the preceding chunk the sigmoid of each head's learned alpha blends that layer with the final layer. Earlier chunks use only the final layer. The learned value scale applies to the final layer's contribution in both cases.

The ring costs 256 MiB across 32 layers. Shared history adds 4 KiB per reserved position. A temporary K/V pair lets each layer reuse the existing attention kernels and adds another 4 KiB per position. Capacity rounds up to a whole chunk. At 262,144 positions these buffers together reserve 2.25 GiB. Rebuilding the temporary pair for each layer still reads and writes the entire history on every step.

## Reproduce

Use the [reference implementation](https://github.com/Zefan-Cai/LastKV/tree/cbc0bf67448540050bbf48fada0d87b25bc0ad9c/llm) as the local package `lastkv.llm`. Use Python 3.15 with torch 2.16.0, transformers 4.57.6, huggingface-hub 0.36.2 and safetensors 0.8.0. Set `BF16` to the pinned checkpoint folder and `Q4` to a new folder. The converter rounds each group's scale and minimum to BF16, packs eight codes per word, and retains the vectors in BF16. Both runs use the original tokenizer.

```sh
make build/lastkv_cli build/stages.metallib
python3.15 tools/lastkv_q4.py "$BF16" "$Q4"
python3.15 tests/lastkv_eval.py "$BF16" "$Q4" --dry-run
```

Pause consumers and drain the server as in the [benchmark guide](benchmarks.md) before the exclusive run. Check health before resuming.

```sh
quench-build benchmark --consumers-paused -- python3.15 tests/lastkv_eval.py "$BF16" "$Q4"
```

The test records prompt hashes, all ten greedy IDs, first-step logit differences against MPS SDPA on short inputs, and exact six-digit retrieval. It alternates the order of fresh native processes. The short BF16 comparison fails on a changed ID or a maximum logit difference over 0.5, the drift seen between reference splits. Q4 and long retrieval results require separate inspection. Each run overwrites its reference arrays under `build/`.

Pass `--memory` to the evaluation script to measure both formats at 65,536, 131,072 and 262,144 reserved positions with the same 1,024-token input. The runner reports Metal's current allocation after prefill and the operating system's peak RSS separately. These overlap and should not be added. The optional `--largest` with `--memory` also attempts the longest Q4 prompt. The default budget is 540 seconds. Keep all runs inside an approved exclusive window.
