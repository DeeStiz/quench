# Qwen4 dimensions

The Qwen4 adapter runs one architecture shape. [`src/qwen4_config.c`](../src/qwen4_config.c) checks a checkpoint's `config.json` before Metal opens, and `build/quench check` runs the same function, so the engine and the planner give the same verdict. This page records, for every setting that check looks at, where the value is used and what would have to change before another value could run.

Two settings are read from `config.json` at run time: the number of layers (2 to 48) and the order of `linear_attention` and `full_attention` layers. Every other size is a compile-time constant in [`src/qwen4_config.h`](../src/qwen4_config.h), because the Metal kernels are written for it. A checkpoint that declares another value is refused with the field, its value and the reason:

```
unsupported Qwen4 configuration: num_experts 512: the router and expert-offset kernels are written for 256 experts
unsupported Qwen4 configuration: num_hidden_layers 64: the graph builder's binding table and the parking tables hold at most 48 layers
```

No second Qwen4-shaped checkpoint exists, so only the released shape (40 layers, three linear then one attention) has run on a GPU. Other layer counts are covered by the CPU tests [below](#tests); validate a new checkpoint against a reference before relying on it ([benchmark acceptance](benchmarks.md)).

## Classes

- **A, read from the config.** The C code sizes its tables from the value and no kernel depends on it.
- **B, fixed in kernels.** The C code could carry the value, but one or more kernels write it as a literal: a row width, a loop bound, a thread-group shape.
- **C, structural.** Another value changes the graph: a different number of dispatches, another kernel set or another cache layout.
- **D, arithmetic.** Not a size: an activation, an epsilon, a rotary base.

Kernel names are the `OP` and `FLAT` dispatches (`src/decode_build_internal.h`) across [`src/decode_build.c`](../src/decode_build.c), `src/decode_build_layers.c` and `src/decode_build_draft.c`. None of the Metal sources uses function constants or shared named sizes: each kernel body writes its numbers out, and the builder's thread-group arguments repeat them.

## Layers

| Setting | Released | Class | Where it is used |
| --- | --- | --- | --- |
| `num_hidden_layers` | 40 | A | `qd_model.layers` and the per-layer arrays `kinds`, `layer_start` and `layer` in the builder (64 entries); the loops in `qd_prepare`, `build_trunk`, `emit_restore`, `emit_flush_delta` and `qd_prefill_layer`; the rolling-state and cache tables in `src/engine.c` (`find_parts`, the state loop in `setup`), sized by `Q4_MAX_LAYERS` in `src/qwen4_park.h`; the planner's per-kind counts. No kernel sees a layer count: each dispatch gets one layer's buffers. Must equal the length of `layer_types` when declared. |
| `layer_types` | (L, L, L, A) x 10 | A | `build_trunk` picks `delta_block` or `attention_block` per layer; `resolve_layer` binds each kind's tensors and state; parking walks the attention layers for caches and the linear layers for state. One shortcut depends on the layout: a prefill chunk built only for its caches (`cache_tail`) stops after the last layer's cache append when that layer is attention, and runs the whole layer and the head when it is linear (correct, a little slower). At least one layer of each kind is required: parking and the planner are written for a model with both recurrent state and attention caches. |
| `ple_layer_ids` | `[2]` | C | One PLE block, before layer 1. The builder takes any `ple_layer`, but the tables are read from `language_model.model.layers.1.ple.ple_embedding.*` by name ([`src/qwen4_ple.c`](../src/qwen4_ple.c)), the decode loop keeps one PLE window, and a second block would add a second lookup per token. |

### Layer-count limits

The validator accepts 2 to 48 layers (`Q4_MIN_LAYERS`, `Q4_MAX_LAYERS`). The upper bound is the tightest of these, measured by [`tests/qwen4_graph_test.c`](../tests/qwen4_graph_test.c) on synthetic checkpoints:

| Limit | Where | Use at 40 layers | Use at 48 | Runs out near |
| --- | --- | --- | --- | --- |
| Binding table, 4,095 names (`TABLE / 2`) | `qd_bind` | 2,696 weights, plus state and I/O roles | 3,214 weights, plus roles | about 53 layers: a layer adds 65 weights and 8 or 9 roles |
| Per-layer arrays, 64 | `MAX_LAYERS` in the builder | 40 | 48 | 64 |
| DFlash2 tap mask, 64 bits | `src/dflash_check.c` | taps up to 39 | taps up to 39 | 64 |
| Op buffer, 12,288 ops (`QD_MAX_OPS`) | the decode loop | 1,676 affine, 2,108 trellis (with DFlash2, the larger form) | 2,006 affine, 2,524 trellis | not at 48: near position 1,048,576 the largest model needs [about 8,500](experiments.md#december-28-2026-contexts-of-1048576-positions), because long prompts score attention blocks in up to 64 bands a layer |
| Parking tables | `Q4_STATE_PARTS`, `Q4_CACHE_PARTS` | sized by `Q4_MAX_LAYERS` | | follows the constant |

To go past 48, raise `TABLE` (a power of two; the hash is by name, so lookups do not change), then `Q4_MAX_LAYERS`, and rerun the graph test, which fails if the largest model no longer fits. The trace harness `tests/trace_graph.c` records 40 layer boundaries and refuses any other count.

Graph scratch does not grow with the layer count. Scratch is a size-keyed arena reset at each layer (`scope`), so its size is the largest single layer's need: 948,977,664 bytes over the same sequence of graphs for 36, 40, 44 and 48 synthetic affine layers (1,335,607,296 for trellis words at both 40 and 48), and no more for other orders of layer kinds. The planner's scratch fit therefore holds for every accepted layout; its state and KV terms count the layers of each kind.

The DFlash2 draft captures the trunk's residual at the entry of five layers named in its own `config.json` (20, 24, 28, 32 and 36 for the released draft, from `target_layer_ids` 19 to 35). A tap past the trunk's last layer would never be written, so the engine and the planner refuse a draft whose taps the trunk does not have: the released draft needs a trunk of 37 layers or more. The draft check itself still limits taps to layer 39 (the released 40-layer trunk).

## Sizes fixed in kernels

| Setting | Released | Class | C code | Kernels and the constant |
| --- | --- | --- | --- | --- |
| `hidden_size` | 2048 | B | `HIDDEN` in the builder: tensor shapes in `resolve_*`, I/O roles, thread groups such as `HIDDEN / 4` | `2048` as a row width or loop bound in `hc_norm`, `hc_combine`, `hc_window_*`, `residual_write`, `moe_one_*`, `moe_routed_*`, `moe_shared_*`, `moe_scatter` (stages.metal), `hc_window_norm`, `hc_window_mix` (hc_short.metal), `hc_up_combine` (staged.metal), `ple_dequantize`, `ple_norm`, `ple_gate` (ple.metal), `mtp_add_embedding`, `vocab_embed_q8`, `vocab_project_q6*`, `tq_combine` and the `delta_scan*` kernels; `sum / 2048.f` in every hyper-connection norm |
| `hc_count` | 4 | C | `STREAMS = 4 * HIDDEN`; `rows * 4` thread groups in `hyper_rows`; `block_inject_weight` has 4 rows; residual rows of 8192 values in the decode loop and parking (`Q4_STREAMS`) | `8192` and per-stream loops of 4 in the `hc_*` kernels above, `ple_conv`, `ple_save_conv`, `ple_norm`, `mtp_add_embedding`. Another stream count needs another mixing kernel set |
| `hc_lowrank` | 256 | B | `LOW`; the mixing projections are resolved as 8192 to 256 and back | `x[row * 256 + ...]` and `j * 256` in `hc_window_up8_mix` and `hc_window_up8_mix_fast`; `hc_window_down8_inject` takes group 64 (256 / 4) as the injection row |
| `num_attention_heads` | 16 | C | `q_proj` has 2 x 16 x 256 columns (queries, then as many output-gate columns); 16 thread groups per row in `attention_block` and `sparse_attention` | `16` heads and `4096` values per row in `attention_dense_vector*`, `attention_gate`, `attention_partial`, `attention_selected*`, `attention_picked_gqa*`, `attention_masked_*`, `attention_bf16_*`, `attention_short_split*` (sparse.metal, dense_attention.metal) |
| `num_key_value_heads` | 2 | C | KV caches of `2 * capacity` rows; 2 thread groups per row for grouped-query kernels; parking copies 2 heads per position | 8 query heads per KV head in the same kernels; `attention_append` writes 2 heads |
| `head_dim` | 256 | C | Per cached head row via `qd_kv_k_row_bytes`/`qd_kv_v_row_bytes` (`src/kv_cache.h`): 512 BF16 bytes, 160 NVFP4, 272 Q8, or asymmetric 272 K / 160 V for K8V4; `q_norm` and `k_norm` of 256 | `256` and `512` in every attention kernel; partial results of 258 floats (256 values, a peak and a sum) in `attention_partial` and `attention_gate`; the quantized row layouts in `attention_append_q4`, `attention_append_q8` and `attention_append_k8v4` |
| `linear_conv_kernel_dim` | 4 | C | `conv1d` is 8192 x 4; 3 prior rows of state (`Q4_DELTA_CONV_STATE`) in the builder, parking and the planner | loops of 4 taps and 3 prior rows in `causal_conv`, `causal_conv_qk`, `causal_conv_checkpoints` (delta.metal) |
| `linear_num_key_heads`, `linear_key_head_dim` | 16, 128 | B | `in_proj_qkv` has 2 x 16 x 128 + 32 x 128 = 8192 columns | `2048` key columns and `128` in `delta_qk` and the `delta_scan*` kernels |
| `linear_num_value_heads`, `linear_value_head_dim` | 32, 128 | B | `in_proj_z` and `out_proj` are 4096 wide, the gates and `A_log` 32, the norm 128; a 32 x 128 x 128 FP32 recurrent state per bank (`Q4_DELTA_RECURRENT_STATE`); scan grids of 128 x 32 groups | `32`, `128`, `4096` in `delta_gates`, `delta_scan`, `delta_scan_deferred`, `delta_scan_prefill*`, `delta_norm_gate*`; `sum / 128.f` in the DeltaNet norm |
| `indexer_budget` | 2048 | C | Selected attention starts at 2,052 keys; a block bank exists when `capacity / 4 > 512` | `select_blocks`, `select_blocks_512`, `select_blocks_wide` write 512 picks per row; `attention_mask_blocks`, `attention_selected*`, `attention_picked_gqa*` read 512 |
| `indexer_compress_ratio` | 4 | C | One bank row per 4 positions in the builder, parking (`per = 4`) and the planner | `pool_index` averages 4 positions (`v * .25f`); block arithmetic of 4 in the selection kernels |
| `indexer_n_heads`, `indexer_kv_heads`, `indexer_head_dim` | 4, 1, 128 | C | `index_qk_proj` has 4 x 128 query columns then 128 key columns; dense attention binds columns 512:640 as their own view | `index_scores_reduced_32x128` multiplies rows of 128 and sums 4 heads; `pool_index` uses rows of 128; `normalize_rope` is called with width 128 for the bank |
| `num_experts` | 256 | B | The router weight is 256 x 2048; expert stacks of 256; `256 / 2` router groups; `clear_counts` over 256 | `clear_counts`, `expert_offsets16_parallel`, `expert_offsets32_parallel`, `tq_expert_offsets` (256 counters in expert order), the `moe_router_*` kernels |
| `num_experts_per_tok` | 8 | C | `rows * 8` routed rows; 8 or 9 groups per row for the routed and shared experts | `route` and `route_rows` keep 8 picks per row (`v[8]`, `row * 8 + lane` in `route_selected`); `ids[row * 8 + ...]` in `moe_routed_glu`, `moe_routed_down_combine`, `moe_one_*`, `pack_tokens`, `moe_scatter`, `tq_slots`, `tq_combine` |
| `moe_intermediate_size` | 512 | B | Expert projections 2048 to 512 and back (1024 for the fused trellis gate and up projection); `512 / 4` groups | `expert * 512` and loops to 512 in `moe_routed_glu`, `moe_routed_down_combine`, `moe_one_glu`, `moe_one_down`, `tq_glu` |
| `shared_expert_intermediate_size` | 512 | B | Shared projections 2048 to 512 and back; `PADDED * 512` scratch | `512` in `moe_shared_glu`, `moe_shared_down` and their row variants, `moe_one_*` (the shared expert is its ninth group) |
| `ple_conv_kernel_size` | 4 | C | `conv1d` is 8192 x 4; 9 prior rows of state (`Q4_PLE_CONV_STATE`) | `ple_conv` runs 4 taps dilated by 3 (`row + 3 * tap - 9`); the dilation has no config field. `ple_save_conv` keeps a ring of 9 rows |
| `ple_embed_dim`, `ngram_size`, `heads_per_ngram` | 2048, 3, 8 | C | 16 packed heads of 80 bytes (64 code, 8 scale, 8 bias) per token: 8 hash token pairs and 8 hash triples (`src/decode_loop.c`, `src/qwen4_ple.c`) | `ple_dequantize` unpacks 16 heads of 128 values |
| `vocab_size` | 248320 | B | `VOCAB` in the builder, the decode loop's logits and sampling buffers, parked logits, the planner; the head and embedding are resolved as 248320 rows | The vocabulary kernels take the row count as a parameter; the buffers and the 256-row argmax blocks are sized in C |

The values not listed in the released `config.json` at all are fixed the same way: the MTP head is one attention layer of the trunk's shape, the DFlash2 draft's own shape is checked in `src/dflash_check.c`, and the affine and trellis layouts are read from the tensor sizes and checked in `resolve_affine` and `resolve_trellis`.

## Arithmetic

| Setting | Released | Class | Where it is fixed |
| --- | --- | --- | --- |
| `attention_bias` | false | D | No bias tensor is bound or read by the attention projections |
| `hidden_act` | silu | D | `swiglu` and the fused expert kernels compute `gate * gate_probability(gate) * up` |
| `output_gate_type` | sigmoid | D | `attention_gate` and the fused attention kernels multiply by `gate_probability` of the gate columns; the DeltaNet output gate does the same |
| `rms_norm_eps` | 1e-6 | D | `+ 1e-6f` in `hc_norm`, `hc_window_norm`, `ple_norm`, `normalize_rope`, the DeltaNet norms and the MTP head norm |
| `partial_rotary_factor` | 0.25 | D | `normalize_rope` rotates the first 64 values of a head as 32 pairs (`j < 64`, `j ^ 32`) |
| `rope_theta` | 1e7 | D | `precise::pow(10000000.f, frequency / 32.f)` in `normalize_rope` |
| `rope_parameters`, `rope_scaling` | default | D | Only the plain rotary embedding exists; a declared type, factor, base or rotary share must match the three rows above |

## What freeing a fixed size takes

A class B value can become a kernel parameter or a specialization only by editing kernels on the benchmarked path. Each such change needs the metallib rebuilt, an A/B of output IDs against the released checkpoints on every draft mode, and a timing comparison ([benchmark acceptance](benchmarks.md)); the row widths also set the thread-group shapes the kernels were tuned for. A class C value needs new kernels or a different graph. Neither was attempted here: with one checkpoint shape there is nothing to validate a second size against.

When a value does become free, move it from the size table in `src/qwen4_config.c` into `qwen4_config`, read it where the constant is used today, and add its accepted and refused cases to the tests.

## Tests

- `make qwen4-dims-test` ([`tests/qwen4_dims_test.c`](../tests/qwen4_dims_test.c), also part of `make portable-test`): the released shape and other layer counts and orders are accepted; each fixed size and arithmetic setting is refused when it changes, with the field named.
- `make qwen4-graph-test` ([`tests/qwen4_graph_test.c`](../tests/qwen4_graph_test.c)): the graph builder on synthetic checkpoints of 2 to 48 layers against a counting stand-in for the stage device. Every graph shape the decode loop builds must build; each op must belong to a configured layer; ops and bindings must grow by a fixed amount per layer; scratch must not grow; the largest model must fit the binding table and the op buffer. `build/qwen4_graph_test --dump` prints one line per graph with a hash of its ops, for comparing two builds without a GPU.
- `make model-plan-test`: `quench check` on synthetic Qwen4 checkpoints gives per-kind state and KV for other layer counts, the same scratch, and the validator's refusals.
- `make qwen4-config-test` runs the same refusals through `quench-generate` (it needs the built generator and metallib).
