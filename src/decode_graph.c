#include "decode_graph.h"
#include "ggml_types.h"

#include <stdlib.h>
#include <string.h>

#define BIT(s) (1u << (s))
#define SPAN(a, b) ((1u << ((b) + 1)) - (1u << (a)))

// Byte-reader slots follow ForwardDevice._byte_reader_slots.
// Writable slots follow the `device` (not `device const`) parameters of each
// kernel in src/*.metal. tests/native_graph_test.py checks this table against
// the Python MSL parser.
static const qd_signature signatures[] = {
#define X(TYPE, NAME)                                                          \
  {"moe_routed_glu_" #NAME, 9, BIT(8), SPAN(1, 6)},                             \
  {"moe_routed_down_combine_" #NAME, 8, BIT(7), SPAN(1, 3)},                    \
  {"moe_routed_down_parallel_" #NAME, 8, BIT(7), SPAN(1, 3)},                   \
  {"affine_staged_" #NAME, 7, BIT(4), SPAN(1, 3)},                              \
  {"affine_staged_" #NAME "_glu_dual32", 11, BIT(4), SPAN(1, 3) | SPAN(7, 9)},          \
  {"affine_staged_" #NAME "_glu_dual32_softcap", 11, BIT(4), SPAN(1, 3) | SPAN(7, 9)},
    QD_GGML_TYPES(X)
#undef X
    {"exl3_input", 3, BIT(2), 0},
    {"exl3_product", 3, BIT(2), 0},
    {"exl3_product_r2", 3, BIT(2), 0},
    {"exl3_product_r3", 3, BIT(2), 0},
    {"exl3_product_r4", 3, BIT(2), 0},
    {"exl3_product_r5", 3, BIT(2), 0},
    {"exl3_product_r6", 3, BIT(2), 0},
    {"exl3_product_r7", 3, BIT(2), 0},
    {"exl3_product_r8", 3, BIT(2), 0},
    {"exl3_product_nax", 3, BIT(2), 0},
    {"exl3_output", 3, BIT(2), 0},
    {"decoder_f16_embed", 3, BIT(2), 0},
    {"decoder_f16_linear", 3, BIT(2), 0},
    {"decoder_f16_linear_nax", 3, BIT(2), 0},
    {"exl3_expert_input", 4, BIT(3), 0},
    {"exl3_expert_product", 5, BIT(4), 0},
    {"exl3_expert_output", 4, BIT(3), 0},
    {"exl3_expert_input_grouped", 6, BIT(5), 0},
    {"exl3_expert_product_grouped", 6, BIT(5), 0},
    {"exl3_expert_output_grouped", 5, BIT(4), 0},
    {"exl3_expert_combine_grouped", 4, BIT(3), 0},
    {"exl3_q4_combine_grouped", 6, BIT(5), 0},
    {"expert_plan", 5, BIT(1) | BIT(2) | BIT(3) | BIT(4), 0},
    {"exl3_embed_tokens", 4, BIT(3), 0},
    {"exl3_ple", 3, BIT(2), 0},
    {"tq_slots", 5, BIT(4), 0},
    {"tq_batch_16", 7, BIT(6), BIT(1)},
    {"tq_batch_20", 7, BIT(6), BIT(1)},
    {"tq_batch_24", 7, BIT(6), BIT(1)},
    {"tq_batch_28", 7, BIT(6), BIT(1)},
    {"tq_batch_32", 7, BIT(6), BIT(1)},
    {"tq_batch_40", 7, BIT(6), BIT(1)},
    {"tq_batch_48", 7, BIT(6), BIT(1)},
    {"tq_rotate", 4, BIT(3), 0},
    {"tq_finish", 4, BIT(3), 0},
    {"tq_glu", 2, BIT(1), 0},
    {"tq_combine", 5, BIT(4), 0},
    {"tq_product_16", 5, BIT(4), BIT(1)},
    {"tq_product_20", 5, BIT(4), BIT(1)},
    {"tq_product_24", 5, BIT(4), BIT(1)},
    {"tq_product_28", 5, BIT(4), BIT(1)},
    {"tq_product_32", 5, BIT(4), BIT(1)},
    {"tq_product_40", 5, BIT(4), BIT(1)},
    {"tq_product_48", 5, BIT(4), BIT(1)},
    {"affine_vector", 7, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_vector_rows_q4_r1", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_vector_rows_q4_r2", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_vector_rows_q4_r4", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_vector_rows_q4_r8", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_vector_rows_q8_r1", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_vector_rows_q8_r2", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_vector_rows_q8_r4", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_short_batch", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_short_nax", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"attention_append", 8, BIT(4) | BIT(5) | BIT(6) | BIT(7), 0},
    {"attention_dense_vector", 5, BIT(4), 0},
    {"causal_conv", 5, BIT(3) | BIT(4), 0},
    {"delta_gates", 5, BIT(4), 0},
    {"delta_norm_gate", 4, BIT(3), 0},
    {"delta_qk", 1, BIT(0), 0},
    {"delta_scan", 5, BIT(3) | BIT(4), 0},
    {"hc_window_down8_grouped", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"hc_window_down8_low", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"hc_window_down8_low_r2", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"hc_window_down8_low_r3", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"hc_window_down8_low_r4", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"hc_window_down8_low_r5", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"hc_window_down8_low_r6", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"hc_window_down8_low_r7", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"hc_window_down8_low_r8", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"hc_window_inject", 2, BIT(1), 0},
    {"hc_window_inject8_wide", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"hc_window_low", 2, BIT(1), 0},
    {"hc_window_merge_norm", 6, BIT(4) | BIT(5), 0},
    {"hc_window_mix", 3, BIT(2), 0},
    {"hc_window_norm", 3, BIT(2), 0},
    {"hc_window_up8", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"hc_window_up8_mix", 6, BIT(5), BIT(1) | BIT(2) | BIT(3)},
    {"hc_window_up8_mix_r2", 6, BIT(5), BIT(1) | BIT(2) | BIT(3)},
    {"hc_window_up8_mix_r3", 6, BIT(5), BIT(1) | BIT(2) | BIT(3)},
    {"hc_window_up8_mix_r4", 6, BIT(5), BIT(1) | BIT(2) | BIT(3)},
    {"hc_window_up8_mix_r5", 6, BIT(5), BIT(1) | BIT(2) | BIT(3)},
    {"hc_window_up8_mix_r6", 6, BIT(5), BIT(1) | BIT(2) | BIT(3)},
    {"hc_window_up8_mix_r7", 6, BIT(5), BIT(1) | BIT(2) | BIT(3)},
    {"hc_window_up8_mix_r8", 6, BIT(5), BIT(1) | BIT(2) | BIT(3)},
    {"moe_one_combine", 4, BIT(3), 0},
    {"moe_one_down", 9, BIT(8), SPAN(1, 6)},
    {"moe_one_glu", 15, BIT(14), SPAN(1, 12)},
    {"moe_router_vector", 3, BIT(2), 0},
    {"normalize_rope", 4, BIT(3), 0},
    {"ple_conv", 6, BIT(5), 0},
    {"ple_dequantize", 3, BIT(2), 0},
    {"ple_gate", 4, BIT(3), 0},
    {"ple_norm", 3, BIT(2), 0},
    {"ple_rows_bf16", 2, BIT(1), 0},
    {"ple_rows_q8_0", 2, BIT(1), 0},
    {"ple_save_conv", 2, BIT(1), 0},
    {"pool_index", 4, BIT(2) | BIT(3), 0},
    {"pool_normalize_bank", 4, BIT(3), 0},
    {"residual_write", 4, BIT(3), 0},
    {"route_rows", 3, BIT(1) | BIT(2), 0},
    {"vocab_argmax", 3, BIT(2), 0},
    {"vocab_embed_q8", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"vocab_project_q6", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"mtp_add_embedding", 3, BIT(2), 0},
    {"mtp_input_norm", 3, BIT(2), 0},
    {"affine_vector_three", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_vector_three_q4_r2", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_vector_three_q8_r2", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_vector_four_q4_r2", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_vector_four_q8_r2", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_split_q8", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_vector_n_2_q4_r2", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_vector_n_2_q8_r2", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_vector_n_5_q4_r2", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_vector_n_5_q8_r2", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_vector_n_6_q4_r2", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_vector_n_6_q8_r2", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_vector_n_7_q4_r2", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_vector_n_7_q8_r2", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_vector_n_8_q4_r2", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_vector_n_8_q8_r2", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_vector_four", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_vector_n_5", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_vector_n_6", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_vector_n_7", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_vector_n_8", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"causal_conv_checkpoints", 6, BIT(3) | BIT(4) | BIT(5), 0},
    {"delta_scan_checkpoints", 6, BIT(3) | BIT(4) | BIT(5), 0},
    {"delta_scan_deferred", 7, BIT(4) | BIT(5) | BIT(6), 0},
    {"forward_copy_bf16", 2, BIT(1), 0},
    {"vocab_project_q6_three", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"vocab_project_q6_four", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"vocab_project_q6_n_5", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"vocab_project_q6_n_6", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"vocab_project_q6_n_7", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"vocab_project_q6_n_8", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"vocab_project_q6_nax", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"vocab_project_q6_wide", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    // Prefill chunks above eight rows.
    {"hc_norm", 3, BIT(2), 0},
    {"hc_low", 2, BIT(1), 0},
    {"hc_combine", 3, BIT(2), 0},
    {"hc_merge_norm", 6, BIT(4) | BIT(5), 0},
    {"hc_up_combine", 6, BIT(5), BIT(1) | BIT(2) | BIT(3)},
    {"hc_injection", 2, BIT(1), 0},
    {"hc_prefill_inject_q8", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_staged_q3", 7, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_staged_q4", 7, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_staged_q4_glu_dense32", 11, BIT(4), BIT(1) | BIT(2) | BIT(3) | BIT(7) | BIT(8) | BIT(9)},
    {"affine_staged_q5", 7, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_staged_q6", 7, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_projection", 7, BIT(0) | BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"delta_gate_partials", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine", 4, BIT(3), BIT(0) | BIT(1) | BIT(2)},
    {"projection_wide", 3, BIT(2), 0},
    {"skinny", 3, BIT(2), 0},
    {"projection", 5, BIT(2), 0},
    {"delta_qkv_z", 9, BIT(7) | BIT(8), BIT(1) | BIT(2) | BIT(3) | BIT(4) | BIT(5) | BIT(6)},
    {"delta_scan_prefill", 5, BIT(3) | BIT(4), 0},
    {"affine_staged_q4_glu", 10, BIT(4), BIT(1) | BIT(2) | BIT(3) | BIT(7) | BIT(8) | BIT(9)},
    {"tq_expert_offsets", 5, BIT(1) | BIT(2) | BIT(3) | BIT(4), 0},
    {"expert_offsets16_parallel", 5, BIT(1) | BIT(2) | BIT(3) | BIT(4), 0},
    {"attention_selected", 5, BIT(4), 0},
    {"attention_dense_staged", 4, BIT(3), 0},
    {"checkpoint_select_u16", 2, BIT(1), 0},
    {"checkpoint_select_f32", 2, BIT(1), 0},
    // Prefill: grouped experts, short attention and the 8-row shared down.
    {"clear_counts", 1, BIT(0), 0},
    {"route", 5, BIT(1) | BIT(2) | BIT(3) | BIT(4), 0},
    {"expert_offsets32_parallel", 5, BIT(1) | BIT(2) | BIT(3) | BIT(4), 0},
    {"expert_row_map", 6, BIT(4) | BIT(5), 0},
    {"pack_tokens", 6, BIT(4) | BIT(5), 0},
    {"swiglu", 3, BIT(2), 0},
    {"moe_scatter", 6, BIT(5), 0},
    {"attention_bf16_probs", 3, BIT(2), 0},
    {"attention_bf16_value", 4, BIT(3), 0},
    {"attention_short_split", 4, BIT(3), 0},
    {"attention_short_split_gate", 3, BIT(2), 0},
    {"affine_staged_q8", 7, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"sum_partitions", 2, BIT(1), 0},
    // Dense attention from 1,024 keys.
    {"attention_masked_partition", 5, BIT(4), 0},
    {"attention_masked_gate", 3, BIT(2), 0},
    {"attention_masked_gate4", 3, BIT(2), 0},
    // Selected index blocks from 2,052 keys.
    {"index_scores_reduced_32x128", 3, BIT(0) | BIT(1) | BIT(2), 0},
    {"index_scores_band_32x128", 3, BIT(0) | BIT(1) | BIT(2), 0},
    {"select_blocks", 2, BIT(1), 0},
    {"attention_mask_blocks", 2, BIT(1), 0},
    {"attention_partial", 5, BIT(4), 0},
    {"select_blocks_512", 2, BIT(1), 0},
    {"select_blocks_wide", 2, BIT(1), 0},
    {"attention_picked_partition", 5, BIT(4), 0},
    {"attention_gate", 3, BIT(2), 0},
    // Fast decode/verify HC and MoE kernels.
    {"hc_window_down8_inject_r1", 9, BIT(7) | BIT(8), SPAN(1, 6)},
    {"hc_window_down8_inject_r2", 9, BIT(7) | BIT(8), SPAN(1, 6)},
    {"hc_window_down8_inject_r3", 9, BIT(7) | BIT(8), SPAN(1, 6)},
    {"hc_window_down8_inject_r4", 9, BIT(7) | BIT(8), SPAN(1, 6)},
    {"hc_window_down8_inject_r5", 9, BIT(7) | BIT(8), SPAN(1, 6)},
    {"hc_window_down8_inject_r6", 9, BIT(7) | BIT(8), SPAN(1, 6)},
    {"hc_window_down8_inject_r7", 9, BIT(7) | BIT(8), SPAN(1, 6)},
    {"hc_window_down8_inject_r8", 9, BIT(7) | BIT(8), SPAN(1, 6)},
    {"hc_window_up8_mix_fast_r1", 6, BIT(5), BIT(1) | BIT(2) | BIT(3)},
    {"hc_window_up8_mix_fast_r2", 6, BIT(5), BIT(1) | BIT(2) | BIT(3)},
    {"hc_window_up8_mix_fast_r3", 6, BIT(5), BIT(1) | BIT(2) | BIT(3)},
    {"hc_window_up8_mix_fast_r4", 6, BIT(5), BIT(1) | BIT(2) | BIT(3)},
    {"hc_window_up8_mix_fast_r5", 6, BIT(5), BIT(1) | BIT(2) | BIT(3)},
    {"hc_window_up8_mix_fast_r6", 6, BIT(5), BIT(1) | BIT(2) | BIT(3)},
    {"hc_window_up8_mix_fast_r7", 6, BIT(5), BIT(1) | BIT(2) | BIT(3)},
    {"hc_window_up8_mix_fast_r8", 6, BIT(5), BIT(1) | BIT(2) | BIT(3)},
    {"qt_hc_down", 9, BIT(7) | BIT(8), SPAN(1, 6)},
    {"qt_hc_up", 6, BIT(5), BIT(1) | BIT(2) | BIT(3)},
    {"qt_shared_down", 6, BIT(5), BIT(1) | BIT(2) | BIT(3)},
    {"moe_router_r1", 3, BIT(2), 0},
    {"moe_router_r2", 3, BIT(2), 0},
    {"moe_router_r3", 3, BIT(2), 0},
    {"moe_router_r4", 3, BIT(2), 0},
    {"moe_router_r5", 3, BIT(2), 0},
    {"moe_router_r6", 3, BIT(2), 0},
    {"moe_router_r7", 3, BIT(2), 0},
    {"moe_router_r8", 3, BIT(2), 0},
    {"moe_shared_glu_r1", 8, BIT(7), SPAN(1, 6)},
    {"moe_shared_glu_r2", 8, BIT(7), SPAN(1, 6)},
    {"moe_shared_glu_r3", 8, BIT(7), SPAN(1, 6)},
    {"moe_shared_glu_r4", 8, BIT(7), SPAN(1, 6)},
    {"moe_shared_glu_r5", 8, BIT(7), SPAN(1, 6)},
    {"moe_shared_glu_r6", 8, BIT(7), SPAN(1, 6)},
    {"moe_shared_glu_r7", 8, BIT(7), SPAN(1, 6)},
    {"moe_shared_glu_r8", 8, BIT(7), SPAN(1, 6)},
    {"moe_shared_down_r1", 6, BIT(5), BIT(1) | BIT(2) | BIT(3)},
    {"moe_shared_down_r2", 6, BIT(5), BIT(1) | BIT(2) | BIT(3)},
    {"moe_shared_down_r3", 6, BIT(5), BIT(1) | BIT(2) | BIT(3)},
    {"moe_shared_down_r4", 6, BIT(5), BIT(1) | BIT(2) | BIT(3)},
    {"moe_shared_down_r5", 6, BIT(5), BIT(1) | BIT(2) | BIT(3)},
    {"moe_shared_down_r6", 6, BIT(5), BIT(1) | BIT(2) | BIT(3)},
    {"moe_shared_down_r7", 6, BIT(5), BIT(1) | BIT(2) | BIT(3)},
    {"moe_shared_down_r8", 6, BIT(5), BIT(1) | BIT(2) | BIT(3)},
    {"moe_shared_glu_q4_r1", 8, BIT(7), SPAN(1, 6)},
    {"moe_shared_glu_q4_r2", 8, BIT(7), SPAN(1, 6)},
    {"moe_shared_glu_q4_r3", 8, BIT(7), SPAN(1, 6)},
    {"moe_shared_glu_q4_r4", 8, BIT(7), SPAN(1, 6)},
    {"moe_shared_glu_q4_r5", 8, BIT(7), SPAN(1, 6)},
    {"moe_shared_glu_q4_r6", 8, BIT(7), SPAN(1, 6)},
    {"moe_shared_glu_q4_r7", 8, BIT(7), SPAN(1, 6)},
    {"moe_shared_glu_q4_r8", 8, BIT(7), SPAN(1, 6)},
    {"moe_shared_down_q4_r1", 6, BIT(5), BIT(1) | BIT(2) | BIT(3)},
    {"moe_shared_down_q4_r2", 6, BIT(5), BIT(1) | BIT(2) | BIT(3)},
    {"moe_shared_down_q4_r3", 6, BIT(5), BIT(1) | BIT(2) | BIT(3)},
    {"moe_shared_down_q4_r4", 6, BIT(5), BIT(1) | BIT(2) | BIT(3)},
    {"moe_shared_down_q4_r5", 6, BIT(5), BIT(1) | BIT(2) | BIT(3)},
    {"moe_shared_down_q4_r6", 6, BIT(5), BIT(1) | BIT(2) | BIT(3)},
    {"moe_shared_down_q4_r7", 6, BIT(5), BIT(1) | BIT(2) | BIT(3)},
    {"moe_shared_down_q4_r8", 6, BIT(5), BIT(1) | BIT(2) | BIT(3)},
    {"moe_routed_glu", 9, BIT(8), SPAN(1, 6)},
    {"mtp_correct_residual", 4, BIT(3), 0},
    {"moe_routed_down_parallel", 8, BIT(7), BIT(1) | BIT(2) | BIT(3)},
    {"moe_routed_down_parallel_r3", 8, BIT(7), BIT(1) | BIT(2) | BIT(3)},
    {"moe_routed_down_combine", 8, BIT(7), BIT(1) | BIT(2) | BIT(3)},
    // GPU top-64 and stochastic draft sampling.
    {"vocab_topk_pass1", 5, BIT(2) | BIT(3) | BIT(4), 0},
    {"vocab_topk_pass2", 6, BIT(3) | BIT(4) | BIT(5), 0},
    {"vocab_topk_pass1_16", 5, BIT(2) | BIT(3) | BIT(4), 0},
    {"vocab_topk_pass2_16", 6, BIT(3) | BIT(4) | BIT(5), 0},
    {"vocab_topk_sample", 10, BIT(6) | BIT(7) | BIT(8) | BIT(9), 0},
    {"vocab_argmax_rows_p1", 3, BIT(1) | BIT(2), 0},
    {"vocab_argmax_rows_p2", 3, BIT(2), 0},
    // Step 5B decode micro-fusions.
    {"causal_conv_qk", 6, BIT(3) | BIT(4) | BIT(5), 0},
    {"attention_picked_gqa", 5, BIT(4), 0},
    // Step 6 prefill MPP projections and single-x-pass Q4 GLU.
    {"affine_q8_vec", 4, BIT(3), BIT(0) | BIT(1) | BIT(2)},
    {"projection_16x16", 3, BIT(2), 0},
    {"projection_16x32", 3, BIT(2), 0},
    {"projection_32x64", 3, BIT(2), 0},
    {"projection_128x64", 3, BIT(2), 0},
    {"affine_staged_q3_glu_dual32", 11, BIT(4),
     BIT(1) | BIT(2) | BIT(3) | BIT(7) | BIT(8) | BIT(9)},
    {"affine_staged_q4_glu_dual32", 11, BIT(4),
     BIT(1) | BIT(2) | BIT(3) | BIT(7) | BIT(8) | BIT(9)},
    {"affine_staged_q5_glu_dual32", 11, BIT(4),
     BIT(1) | BIT(2) | BIT(3) | BIT(7) | BIT(8) | BIT(9)},
    {"affine_staged_q6_glu_dual32", 11, BIT(4),
     BIT(1) | BIT(2) | BIT(3) | BIT(7) | BIT(8) | BIT(9)},
    {"affine_staged_q8_glu_dual32", 11, BIT(4),
     BIT(1) | BIT(2) | BIT(3) | BIT(7) | BIT(8) | BIT(9)},
    // Step 7 fused prefill sparse attention.
    {"attention_selected_fast", 6, BIT(5), 0},
    {"vocab_group_sums", 2, BIT(1), 0},
    {"vocab_project_q6_fast_r1", 6, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"vocab_project_q6_fast_r2", 6, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"vocab_project_q6_fast_r3", 6, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"vocab_project_q6_fast_r4", 6, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"vocab_project_q6_fast_r5", 6, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"vocab_project_q6_fast_r6", 6, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"vocab_project_q6_fast_r7", 6, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"vocab_project_q6_fast_r8", 6, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"vocab_project_q6_nax_batch_r5", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"vocab_project_q6_nax_batch_r6", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"vocab_project_q6_nax_batch_r7", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"vocab_project_q6_nax_batch_r8", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_vector_fast_q4_r5", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_vector_fast_q4_r6", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_vector_fast_q4_r7", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_vector_fast_q4_r8", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_vector_fast_q8_r5", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_vector_fast_q8_r6", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_vector_fast_q8_r7", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_vector_fast_q8_r8", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_short_nax_fast_q4", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"affine_short_nax_fast_q8", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    // Step 9 4-lane FP32 DeltaNet prefill scan and vectorized norm_gate.
    {"delta_scan_prefill_4", 5, BIT(3) | BIT(4), 0},
    {"delta_norm_gate_fast", 4, BIT(3), 0},
    // Step 10 Quantized KV cache (NVFP4, Q8_0, and mixed K8+V4).
    {"attention_append_q4", 8, BIT(4) | BIT(5) | BIT(6) | BIT(7), 0},
    {"attention_append_q8", 8, BIT(4) | BIT(5) | BIT(6) | BIT(7), 0},
    {"attention_append_k8v4", 8, BIT(4) | BIT(5) | BIT(6) | BIT(7), 0},
    {"attention_picked_gqa_q4", 5, BIT(4), 0},
    {"attention_picked_gqa_q8", 5, BIT(4), 0},
    {"attention_picked_gqa_k8v4", 5, BIT(4), 0},
    {"attention_dense_vector_q4", 5, BIT(4), 0},
    {"attention_dense_vector_q8", 5, BIT(4), 0},
    {"attention_dense_vector_k8v4", 5, BIT(4), 0},
    {"attention_selected_fast_q4", 6, BIT(5), 0},
    {"attention_selected_fast_q8", 6, BIT(5), 0},
    {"attention_selected_fast_k8v4", 6, BIT(5), 0},
    {"attention_dense_staged_q4", 5, BIT(4), 0},
    {"attention_dense_staged_q8", 5, BIT(4), 0},
    {"attention_dense_staged_k8v4", 5, BIT(4), 0},
    // DFlash2 block-diffusion parallel speculative drafting.
    {"dflash_capture_tap", 2, BIT(1), 0},
    {"dflash_bf16_linear_small", 3, BIT(2), 0},
    {"dflash_bf16_linear_large", 3, BIT(2), 0},
    {"dflash_bf16_glu_small", 4, BIT(3), 0},
    {"dflash_rmsnorm", 3, BIT(2), 0},
    {"dflash_add_rmsnorm", 5, BIT(3) | BIT(4), 0},
    {"dflash_final_norm_pred", 4, BIT(3), 0},
    {"dflash_grouped_conv", 4, BIT(3), 0},
    {"dflash_qk_norm_rope", 6, BIT(4) | BIT(5), 0},
    {"dflash_k_norm_rope_append", 5, BIT(3) | BIT(4), 0},
    {"dflash_attn_sliding", 6, BIT(5), 0},
    // Shared head_dim=128 NAX FlashAttention, GQA split-K decode, and quantized KV append.
    {"kv_append_q4_d128", 4, BIT(2) | BIT(3), 0},
    {"kv_append_q8_d128", 4, BIT(2) | BIT(3), 0},
    {"kv_append_k8v4_d128", 4, BIT(2) | BIT(3), 0},
    {"kv_flash_prefill_d128_bf16", 8, BIT(7), 0},
    {"kv_flash_prefill_d128_q4", 8, BIT(7), 0},
    {"kv_flash_prefill_d128_q8", 8, BIT(7), 0},
    {"kv_flash_prefill_d128_k8v4", 8, BIT(7), 0},
    {"kv_decode_stream_d128_q8", 4, BIT(3), 0},
    {"kv_decode_stream_d128_k8v4", 4, BIT(3), 0},
    {"kv_flash_prefill_d128_gate_bf16", 8, BIT(7), 0},
    {"kv_flash_prefill_d128_gate_q4", 8, BIT(7), 0},
    {"kv_flash_prefill_d128_rel_sink_gate_bf16", 8, BIT(7), 0},
    {"kv_flash_prefill_d128_rel_sink_gate_q4", 8, BIT(7), 0},
    {"kv_decode_gqa_d128_bf16", 7, BIT(6), 0},
    {"kv_decode_gqa_d128_q4", 7, BIT(6), 0},
    {"kv_decode_gqa4_d128_bf16", 7, BIT(6), 0},
    {"kv_decode_gqa4_d128_q4", 7, BIT(6), 0},
    {"kv_decode_gqa3_d128_rel_sink_bf16", 7, BIT(6), 0},
    {"kv_decode_gqa3_d128_rel_sink_q4", 7, BIT(6), 0},
    {"kv_decode_gqa3_d128_rel_sink_gate_bf16", 8, BIT(7), 0},
    {"kv_decode_gqa3_d128_rel_sink_gate_q4", 8, BIT(7), 0},
    {"kv_decode_gqa_d128_bidir_bf16", 7, BIT(6), 0},
    {"kv_decode_gqa_d128_bidir_q4", 7, BIT(6), 0},
    {"kv_decode_gqa3_d128_bidir_bf16", 7, BIT(6), 0},
    {"kv_decode_gqa3_d128_bidir_q4", 7, BIT(6), 0},
    {"kv_decode_gqa3_d128_bidir_direct_bf16", 6, BIT(5), 0},
    {"kv_decode_gqa3_d128_bidir_direct_q4", 6, BIT(5), 0},
    {"kv_decode_multirow_d128_bf16", 7, BIT(6), 0},
    {"kv_decode_multirow_d128_q4", 7, BIT(6), 0},
    {"kv_decode_multirow_d128_rel_sink_bf16", 7, BIT(6), 0},
    {"kv_decode_multirow_d128_rel_sink_q4", 7, BIT(6), 0},
    {"kv_decode_multirow_d128_rel_sink_gate_bf16", 8, BIT(7), 0},
    {"kv_decode_multirow_d128_rel_sink_gate_q4", 8, BIT(7), 0},
    {"kv_decode_multirow_d128_bidir_bf16", 7, BIT(6), 0},
    {"kv_decode_multirow_d128_bidir_q4", 7, BIT(6), 0},
    {"kv_decode_multirow_d128_bidir_direct_bf16", 6, BIT(5), 0},
    {"kv_decode_multirow_d128_bidir_direct_q4", 6, BIT(5), 0},
    {"kv_decode_reduce_d128", 3, BIT(2), 0},
    {"kv_decode_reduce_gate_d128", 3, BIT(2), 0},
    // Shared high-bandwidth quantized decode & small-batch MoE kernels.
    {"quant_affine_q4_r1", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"quant_affine_q4_r2", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"quant_affine_q4_r3", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"quant_affine_q4_r4", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"quant_affine_q4_r5", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"quant_affine_q4_r6", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"quant_affine_q4_r7", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"quant_affine_q4_r8", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"quant_affine_q4_nax", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"quant_moe_nvfp4_glu_r1", 9, BIT(8), BIT(2) | BIT(3) | BIT(5) | BIT(6)},
    {"quant_moe_nvfp4_down_r1", 6, BIT(5), BIT(2) | BIT(3)},
    {"quant_moe_nvfp4_down_combine_r1", 7, BIT(6), BIT(3) | BIT(4)},
    {"quant_moe_nvfp4_glu_grouped_small", 11, BIT(10),
     BIT(4) | BIT(5) | BIT(7) | BIT(8)},
    {"quant_moe_nvfp4_down_grouped_small", 8, BIT(7), BIT(4) | BIT(5)},
    {"quant_moe_mxfp8_glu_r1", 7, BIT(6), BIT(2) | BIT(3) | BIT(4) | BIT(5)},
    {"quant_moe_mxfp8_down_r1", 5, BIT(4), BIT(2) | BIT(3)},
    {"quant_moe_mxfp8_down_combine_r1", 6, BIT(5), BIT(3) | BIT(4)},
    {"quant_moe_mxfp8_glu_grouped_small", 9, BIT(8),
     BIT(4) | BIT(5) | BIT(6) | BIT(7)},
    {"quant_moe_mxfp8_down_grouped_small", 7, BIT(6), BIT(4) | BIT(5)},
    {"quant_bf16_linear_small", 3, BIT(2), 0},
    {"quant_bf16_glu_small", 4, BIT(3), 0},
    {"quant_bf16_linear_nax", 3, BIT(2), 0},
    {"quant_bf16_glu_nax", 4, BIT(3), 0},
    // Reusable DSpark block-diffusion + Markov RNN drafter kernels.
    {"dspark_capture_tap", 2, BIT(1), 0},
    {"dspark_dflare_mix_norm", 3, BIT(2), 0},
    {"dspark_build_block_input", 3, BIT(2), 0},
    {"dspark_add_rmsnorm", 5, BIT(3) | BIT(4), 0},
    {"dspark_final_norm_pred", 4, BIT(3), 0},
    {"dspark_qk_norm_rope", 6, BIT(4) | BIT(5), 0},
    {"dspark_k_norm_rope_append_bf16", 5, BIT(3) | BIT(4), 0},
    {"dspark_k_norm_rope_append_q4", 5, BIT(3) | BIT(4), 0},
    {"dspark_fold_q4_lm_head_q8", 5, BIT(4), BIT(0) | BIT(1) | BIT(2)},
    {"dspark_markov_context", 5, BIT(4), 0},
    {"dspark_markov_rnn_step", 7, BIT(5) | BIT(6), 0},
    {"dspark_markov_vocab_greedy_p1", 5, BIT(4), 0},
    {"dspark_markov_vocab_greedy_p2", 3, BIT(1) | BIT(2), 0},
    {"dspark_markov_vocab_logits", 5, BIT(4), 0},
    {"dspark_sample_topk", 6, BIT(2) | BIT(3) | BIT(4) | BIT(5), 0},
    // Inkling-2-Loop architecture adapter kernels.
    {"ink_embed_q4_norm", 6, BIT(5), BIT(1) | BIT(2) | BIT(3)},
    {"ink_rmsnorm", 3, BIT(2), 0},
    {"ink_softcap", 1, BIT(0), 0},
    {"ink_copy_bf16", 2, BIT(1), 0},
    {"ink_attn_res", 4, BIT(3), 0},
    {"ink_attn_res_norm", 5, BIT(4), 0},
    {"ink_attn_res_norm3", 9, BIT(6) | BIT(7) | BIT(8), 0},
    {"ink_msg_down", 4, BIT(3), 0},
    {"ink_msg_apply_norm", 6, BIT(5), 0},
    {"ink_affine_q4_r1", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"ink_affine_q4_r2", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"ink_affine_q4_r3", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"ink_affine_q4_r4", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"ink_affine_q4_r5", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"ink_affine_q4_r6", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"ink_affine_q4_r7", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"ink_affine_q4_r8", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"ink_sconv_static", 6, BIT(2) | BIT(3) | BIT(5), 0},
    {"ink_sconv_dynamic", 6, BIT(3) | BIT(4) | BIT(5), 0},
    {"ink_sconv_restore", 2, BIT(1), 0},
    {"ink_prepare_heads_append", 8, BIT(0) | BIT(3) | BIT(6) | BIT(7), 0},
    {"ink_prepare_heads_append_q4", 8, BIT(0) | BIT(3) | BIT(6) | BIT(7), 0},
    {"ink_attn_fused", 8, BIT(7), 0},
    {"ink_attn_global_part", 7, BIT(6), 0},
    {"ink_attn_global_reduce", 3, BIT(2), 0},
    {"ink_moe_route_logits", 3, BIT(2), 0},
    {"ink_moe_route_topk", 4, BIT(2) | BIT(3), 0},
    {"ink_moe_nvfp4_glu", 9, BIT(8), BIT(2) | BIT(3) | BIT(5) | BIT(6)},
    {"ink_moe_nvfp4_down_combine", 7, BIT(6), BIT(3) | BIT(4)},
    {"ink_moe_mxfp8_glu", 7, BIT(6), BIT(2) | BIT(3) | BIT(4) | BIT(5)},
    {"ink_moe_mxfp8_down_combine", 6, BIT(5), BIT(3) | BIT(4)},
    {"ink_moe_group_sort", 4, BIT(1) | BIT(2) | BIT(3), 0},
    {"ink_moe_nvfp4_glu_grouped", 10, BIT(9), BIT(3) | BIT(4) | BIT(6) | BIT(7)},
    {"ink_moe_nvfp4_down_grouped", 7, BIT(6), BIT(3) | BIT(4)},
    {"ink_moe_mxfp8_glu_grouped", 8, BIT(7), BIT(3) | BIT(4) | BIT(5) | BIT(6)},
    {"ink_moe_mxfp8_down_grouped", 6, BIT(5), BIT(3) | BIT(4)},
    {"ink_moe_combine_slots", 3, BIT(2), 0},
    {"ink_moe_combine_sconv", 7, BIT(3) | BIT(4) | BIT(6), 0},
    // Nemotron-H architecture adapter kernels (src/nemotron_h.metal).
    {"nh_embed_q4", 5, BIT(4), BIT(1) | BIT(2) | BIT(3)},
    {"nh_embed_q4_norm", 7, BIT(5) | BIT(6), BIT(1) | BIT(2) | BIT(3)},
    {"nh_rmsnorm", 3, BIT(2), 0},
    {"nh_add", 3, BIT(2), 0},
    {"nh_add_norm", 6, BIT(4) | BIT(5), 0},
    {"nh_relu2", 2, BIT(1), 0},
    {"nh_conv", 5, BIT(3) | BIT(4), 0},
    {"nh_ssm", 7, BIT(5) | BIT(6), 0},
    {"nh_gated_norm", 4, BIT(3), 0},
    {"nh_kv_append", 4, BIT(2) | BIT(3), 0},
    {"nh_attn_decode", 4, BIT(3), 0},
    {"nh_moe_route", 5, BIT(3) | BIT(4), 0},
    {"nh_moe_fc1", 6, BIT(5), BIT(2) | BIT(3) | BIT(4)},
    {"nh_moe_fc2", 7, BIT(6), BIT(3) | BIT(4) | BIT(5)},
    {"nh_moe_fc1_q5", 6, BIT(5), 0},
    {"nh_moe_fc2_q5", 7, BIT(6), 0},
    {"nh_moe_fc1_q6", 6, BIT(5), 0},
    {"nh_moe_fc2_q6", 7, BIT(6), 0},
    {"nh_moe_fc1_q8", 6, BIT(5), 0},
    {"nh_moe_fc2_q8", 7, BIT(6), 0},
#define X(TYPE, NAME)                                                          \
  {"nh_moe_fc1_" #NAME, 6, BIT(5), 0}, {"nh_moe_fc2_" #NAME, 7, BIT(6), 0},
    QD_GGML_TYPES(X)
#undef X
    {"nh_moe_plan", 4, BIT(1) | BIT(2) | BIT(3), 0},
    {"nh_moe_pack", 3, BIT(2), 0},
    {"nh_moe_combine", 4, BIT(3), 0},
};

// Tables registered by modules with their own kernels (static storage).
enum { QD_MODULE_TABLES = 48, QD_SIG_HASH_CAP = 2048 };
static struct {
  const qd_signature *table;
  uint32_t count;
} modules[QD_MODULE_TABLES];
static uint32_t module_count;

// Open-addressed FNV-1a lookup table over built-in + module signatures.
static const qd_signature *sig_hash[QD_SIG_HASH_CAP];
static uint32_t sig_hash_gen, sig_reg_gen = 1;

static uint32_t hash_kernel_name(const char *s) {
  uint32_t h = 2166136261u;
  for (; *s; ++s)
    h = (h ^ (uint8_t)*s) * 16777619u;
  return h;
}

static void insert_sig_hash(const qd_signature *sig) {
  uint32_t mask = QD_SIG_HASH_CAP - 1u;
  uint32_t slot = hash_kernel_name(sig->name) & mask;
  for (uint32_t probe = 0; probe < QD_SIG_HASH_CAP; ++probe) {
    const qd_signature *cur = sig_hash[slot];
    if (!cur) {
      sig_hash[slot] = sig;
      return;
    }
    if (!strcmp(cur->name, sig->name))
      return; // preserve first-registered precedence
    slot = (slot + 1u) & mask;
  }
}

static void rebuild_sig_hash(void) {
  memset(sig_hash, 0, sizeof sig_hash);
  for (size_t i = 0; i < sizeof signatures / sizeof *signatures; ++i)
    insert_sig_hash(&signatures[i]);
  for (uint32_t t = 0; t < module_count; ++t)
    for (uint32_t i = 0; i < modules[t].count; ++i)
      insert_sig_hash(&modules[t].table[i]);
  sig_hash_gen = sig_reg_gen;
}

int qd_register_signatures(const qd_signature *table, uint32_t count) {
  if (!table || !count)
    return -1;
  for (uint32_t i = 0; i < module_count; ++i)
    if (modules[i].table == table)
      return 0;
  if (module_count == QD_MODULE_TABLES)
    return -1;
  modules[module_count].table = table;
  modules[module_count++].count = count;
  ++sig_reg_gen;
  return 0;
}

const qd_signature *qd_registered_signature_at(uint32_t i) {
  for (uint32_t t = 0; t < module_count; ++t) {
    if (i < modules[t].count)
      return &modules[t].table[i];
    i -= modules[t].count;
  }
  return NULL;
}

const qd_signature *qd_lookup(const char *kernel) {
  if (!kernel)
    return NULL;
  if (sig_hash_gen != sig_reg_gen)
    rebuild_sig_hash();
  uint32_t mask = QD_SIG_HASH_CAP - 1u;
  uint32_t slot = hash_kernel_name(kernel) & mask;
  for (uint32_t probe = 0; probe < QD_SIG_HASH_CAP; ++probe) {
    const qd_signature *cur = sig_hash[slot];
    if (!cur)
      return NULL;
    if (!strcmp(cur->name, kernel))
      return cur;
    slot = (slot + 1u) & mask;
  }
  // A full index must not hide a successfully registered module.
  for (uint32_t t = 0; t < module_count; ++t)
    for (uint32_t i = 0; i < modules[t].count; ++i)
      if (!strcmp(modules[t].table[i].name, kernel))
        return &modules[t].table[i];
  return NULL;
}

const qd_signature *qd_signature_at(uint32_t i) {
  return i < sizeof signatures / sizeof *signatures ? &signatures[i] : NULL;
}

typedef struct {
  const char *kernel;
  const uint32_t *buffers;
  uint32_t count;
} op_view;

typedef op_view (*op_at)(const void *ctx, uint32_t i);

enum { QD_PLAN_STACK_HANDLES = 4096 };

static int plan_core(const void *ctx, op_at at, uint32_t count, uint32_t limit,
                     uint8_t *plan) {
  // A buffer is in the written (read) set when its stamp equals the epoch;
  // clearing both sets is one increment. Keep typical graphs off the heap.
  uint32_t stack_written[QD_PLAN_STACK_HANDLES];
  uint32_t stack_read[QD_PLAN_STACK_HANDLES];
  uint32_t *written = stack_written;
  uint32_t *read = stack_read;
  int heap = limit > QD_PLAN_STACK_HANDLES;
  if (heap) {
    written = calloc(limit, sizeof *written);
    read = calloc(limit, sizeof *read);
    if (!written || !read) {
      free(written);
      free(read);
      return -1;
    }
  } else if (limit) {
    memset(written, 0, (size_t)limit * sizeof *written);
    memset(read, 0, (size_t)limit * sizeof *read);
  }
  uint32_t epoch = 1;
  int status = 0;
  for (uint32_t i = 0; i < count && !status; ++i) {
    op_view op = at(ctx, i);
    const uint32_t *b = op.buffers;
    uint32_t n = op.count;
    const qd_signature *sig = qd_lookup(op.kernel);
    int unknown = !sig || sig->count != n;
    int keep = 0;
    for (uint32_t s = 0; s < n; ++s) {
      if (b[s] >= limit) {
        status = -1;
        break;
      }
      int writes = unknown || (sig->writes & (1u << s));
      if (written[b[s]] == epoch || (writes && read[b[s]] == epoch))
        keep = 1;
    }
    if (status)
      break;
    keep = i > 0 && (keep || unknown);
    if (keep || unknown)
      ++epoch;
    plan[i] = (uint8_t)keep;
    for (uint32_t s = 0; s < n; ++s) {
      if (unknown || (sig->writes & (1u << s)))
        written[b[s]] = epoch;
      read[b[s]] = epoch;
    }
  }
  if (heap) {
    free(written);
    free(read);
  }
  return status;
}

typedef struct {
  const char *const *kernels;
  const uint32_t *buffers;
  const uint32_t *offsets;
} flat_ops;

static op_view flat_at(const void *ctx, uint32_t i) {
  const flat_ops *f = ctx;
  return (op_view){f->kernels[i], f->buffers + f->offsets[i],
                   f->offsets[i + 1] - f->offsets[i]};
}

int qd_barrier_plan(const char *const *kernels, const uint32_t *buffers,
                    const uint32_t *offsets, uint32_t count, uint32_t limit,
                    uint8_t *plan) {
  flat_ops f = {kernels, buffers, offsets};
  return plan_core(&f, flat_at, count, limit, plan);
}

static op_view record_at(const void *ctx, uint32_t i) {
  const qd_op *op = (const qd_op *)ctx + i;
  return (op_view){op->kernel, op->buffers, op->count};
}

int qd_plan_ops(const qd_op *ops, uint32_t count, uint8_t *plan) {
  uint32_t limit = 0;
  for (uint32_t i = 0; i < count; ++i)
    for (uint32_t s = 0; s < ops[i].count; ++s)
      if (ops[i].buffers[s] >= limit)
        limit = ops[i].buffers[s] + 1;
  return plan_core(ops, record_at, count, limit, plan);
}
