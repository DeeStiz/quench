# Native engine

The inference path is moving from the Python runner into C, Objective-C (only to bridge Apple frameworks) and Metal. Python remains for tests and tooling, such as parity checks and benchmark drivers. The work proceeds in four steps, each verified against the Python runner before it replaces anything:

1. **Decode graph builder (done).** Build the one-row decode token graph in C.
2. **Decode loop (done).** Read PLE rows, patch and replay the encoded graph, submit and take the argmax in C.
3. **MTP loop.** Draft and verify in C.
4. **Prefill and request entry point.** Load the checkpoint, prefill and serve a request in C.

## Decode graph builder

`src/decode_build.c` records the dispatches for one decode token as a plain `qd_op` array: embedding, the 40 layers including PLE, the final mixer, vocabulary projection and argmax. `qd_submit` plans the barriers with `src/decode_graph.c`, encodes the ops and runs them as one submission. Kernel choice and parameters follow the layer types and the bound tensor sizes. Bits and group size are read from each affine family and checked against the layouts the decode kernels require.

The builder covers the short-context regime: one row, fused experts and dense attention while the position plus one is below 1,024. It refuses positions outside that range. It emits the block-index update on every fourth token when the cache capacity exceeds 2,048. Scratch comes from a size-keyed arena reset at each layer, the same allocation order as `ForwardDevice.scratch_scope`, so buffer aliasing and the barrier plan match the Python runner.

Weights are bound by checkpoint tensor name (a column slice as `<name>[512:640]`) and state by role, such as `state.layers.0.conv.1`. Until step 4, the test binds the builder to the Python runner's buffers.

## Decode loop

`src/decode_loop.c` runs greedy one-row decode steps over a prepared model. Each step:

1. Hashes the token's 16 PLE n-gram rows and starts reading them on a background queue.
2. Rebuilds the `qd_op` list, which takes about 0.02 ms.
3. Selects a saved encoding of the graph. There is one variant per recurrent bank, with or without the block-index update.
4. Checks that the kernels, buffers and threadgroups still match the saved variant, and patches only the parameters that changed.
5. Waits for the rows after encoding, then commits and reads the argmax.

Each variant is encoded once. A failed row read, a failed submission or nonfinite logits end the session. After a failed read the command buffer is ended without a commit; that path has no test yet, so the decoder does not continue past it.

`qd_decoder_run` takes all of these steps in one call. `tools/native_generate.py` hands decode to it after prefill when no MTP head, boundary capture, profiling or control flag is set. It returns to the Python runner at position 1,023 and reports `native_decode_steps` and `native_host_ms_per_token`. `--python-decode` keeps the Python steps as the control. `tools/capture_decode_graph.py` passes it so captures still record decode ops, and the `quench-base` arm of `tools/bench_fixed_tokens.py` now measures the native loop. Binding adds about 3 ms to request setup. `tools/native_decode.py` binds the loop to the runner's buffers and PLE tables once per request until step 4.

On December 8, 2026, five alternating fresh-process pairs per prompt used the coding and reasoning prompts from the MTP measurements, 64 tokens, chunk 8 and the oMLX prefill schedule:

| Prompt | Native loop | Python decode | Pairs won |
| --- | --- | --- | --- |
| Coding | 110.8 tok/s | 104.5 tok/s | 5 of 5 |
| Reasoning | 110.3 tok/s | 105.1 tok/s | 5 of 5 |

These are medians. All 20 runs emitted the expected IDs, with nominal thermal state and no swap-outs. Median GPU time per token was 8.35–8.4 ms on both paths, and process CPU per token fell from about 1.8 ms to 1.2–1.4 ms. An earlier set of pairs, which called the C step once per token from Python, measured 110.2 against 101.5 and 108.7 against 101.6 tok/s.

Host time per native step averaged:

| Phase | Time per step |
| --- | --- |
| Encoding 1,288 dispatches | 0.24 ms |
| Commit to GPU start | 0.11 ms |
| GPU end to wake | 0.10 ms |
| One-time variant encoding, spread over the run | about 0.1 ms |
| Waiting for PLE rows after encoding | 0 |

Reading the rows before encoding, as the first version did, cost 0.33 ms per token and gave no gain over Python decode. The PLE rows were in the page cache in these runs; a cold prompt was not measured.

On the 1,015-ID prompt with 16 tokens, the loop decoded through position 1,022 and handed the remaining steps to the Python runner. All 16 IDs matched a `--python-decode` run.

## Checks

`tests/native_graph_test.py` compares the C kernel signature table with the Metal sources and the C barrier planner with the Python planner (part of `make forward-test`). Pass a graph captured with `tools/capture_decode_graph.py` to replay its decode submissions too.

`tests/native_decode_test.py` needs the checkpoint:

```sh
"$PY" tests/native_decode_test.py "$MODEL" IDS_FILE --tokens 32 [--capacity 2048]
```

After a Python prefill, it compares every Python decode token with the C graph for the same position and bank:

- Kernel, parameters, threadgroups and width must be identical.
- Bound buffers must be identical, and scratch buffers must correspond one to one across all tokens.
- The barrier plans must be identical.

It then restores the post-prefill state and decodes the same tokens three times. The first pass submits the C graph token by token. The second uses the native loop one step at a time. The third uses `qd_decoder_run` in one call. Each pass requires identical IDs and persistent state, and identical full-vocabulary logits: for every token in the first two passes, for the final token in the third.

On December 8, 2026 the test passed in these configurations, all using the coding and reasoning prompts from the MTP measurements:

| Prompt | Tokens | Capacity | Graph | State buffers compared |
| --- | --- | --- | --- | --- |
| Coding | 32 | 8,192 | Block index; 8 index-update tokens | 193 |
| Reasoning | 16 | 8,192 | Block index; 4 index-update tokens | 193 |
| Coding | 16 | 2,048 | No block index | 163 |
| Reasoning | 8 | 600 | No block index | 163 |
| Coding, repeated to 1,015 IDs | 8 | 8,192 | Block index; positions 1,015–1,022 | 193 |

Each run covered both recurrent banks. The same check with the coding prompt ending in EOS (ID 248044) put EOS in the first decode step's PLE history and passed. The builder refused position 1,023, a position equal to a 600-token capacity, and bank 2. Moving the scratch allocation for one hyper-connection buffer makes the structural check fail at the first aliased op.

The execution check reads back the IDs, logits and final persistent state, not each layer's residual. Those intermediate values follow from identical ops on identical buffers. The test disables the Python runner's per-op cache. Captured with the cache enabled, the 64 decode submissions of a 64-token coding run had the same kernels, buffers and barrier plans.

## Owed by step 4

- Python's binding checks that byte-aligned weights reach only kernel slots with byte readers (`ForwardDevice._byte_reader_slots`). The C builder relies on that check until it binds the checkpoint itself.
- `qd_submit` encodes ops from index 0 and assumes the device has no pending ops.
