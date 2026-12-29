# Sabi-Noema 1.5 on Quench

Use the [published Sabi checkpoint](https://huggingface.co/sabicap/sabi-noema-1.5/tree/5124b31c9d04218c82623a0bd963a4db5e16ef99) and keep its `loopres_adapter/` directory. An engine that only runs the Qwen decoder once skips the learned second pass. The MLX affine encoding describes how to read the weights. Quench supplies the LoopRes execution schedule.

## Prepare the text checkpoint

Use a Python 3.15 environment with MLX (the same environment as `make qwen35-ops-test`). The CPU packer downloads one BF16 shard at a time, checks source sizes and LFS hashes, quantizes the text matrices and reads back every output tensor. It aligns the safetensors headers to eight bytes for direct mapping and skips the vision encoder. Allow about 23 GiB for the output, one BF16 shard and temporary alignment space.

```sh
model="$HOME/models/Sabi-Noema-1.5-MLX-4bit"
py="${PY:-python3.15}"
build-local "Sabi MLX CPU conversion" "$py" tools/sabi_pack.py "$model"
make all build/stages.metallib
build/quench check "$model" --capacity 65536
make sabi-test SABI_MODEL="$model"
```

The converter uses 4-bit affine groups of 64 with BF16 scales and biases. It converts depthwise convolutions to MLX layout and adds one to the decoder's offset norms. The 23 trained router tensors are copied unchanged. Their safetensors header specifies BF16. The kernels accumulate in FP32 and round the mixed residual to BF16.

## Run and verify

Register the directory with a LoopRes-capable server using
`--alt-model Sabi-Noema-1.5-MLX-4bit --capacity Sabi-Noema-1.5-MLX-4bit=65536`.
Use the same ID for chat. The [Qwen3.5 text chat](server-api.md#qwen35-text-chat) defaults for the Qwen3.8 template apply: the model thinks, with the effort `xhigh`, unless a request [says otherwise](server-api.md#thinking-options). [Copied drafts](copy-drafts.md#hybrid-recurrent-adapters) are enabled by default in the server with BF16 KV; images and DFlash2 are not supported, and tool accuracy is unverified (though the Qwen3.8 renderer accepts XML tools).

The host test checks the manifest, negative cases, template IDs, dispatch parameters and planner. With [exclusive GPU approval and consumers paused](../AGENTS.md), run
`quench-build gpu --consumers-paused -- make sabi-gpu-test`.
The test compares all nine Metal routing sites with NumPy on one and three rows, compares four steps of full logits across two prefill schedules on the row kernels, checks that the [matrix-unit route](server-api.md#qwen35-prefill-route) gives the same IDs, and checks a temporary chat server. These tests do not establish full-model agreement with the publisher's BF16 implementation.

## Execution

[The reference](https://huggingface.co/sabicap/sabi-noema-1.5/blob/5124b31c9d04218c82623a0bd963a4db5e16ef99/vllm-loopres/vllm_loopres/model.py) visits layers 0–15, 16–47 twice, then 48–63. Quench shares the 64 sets of layer weights and allocates independent state for 72 recurrent visits and 24 attention visits. At 65,536 positions, BF16 KV takes 6 GiB. The router keeps up to 17 hidden rows per token in the current chunk only.

The first saved row is the prelude. Each group of four middle layers adds another row. Before each second-pass group and once before the final 16 layers, the router combines a learned query with a rank-128 projection of the latest normalized row. Eight heads attend over the saved rows. Absolute key embeddings and relative pass biases use different indices. The exit route uses all 17 sources.

The loader accepts the published depth-two schedule. It rejects invalid sidecars and conflicting ACE loops. The packer marks the checkpoint with `quench_loopres` so deleting the sidecar also fails at open. Keep that marker when repacking.
