// Qwen4 MTP head, rollback/flush block and DFlash2 graph builders.
#include "decode_build_internal.h"

// FC treats each four-stream row as four 2,048-wide rows.
static uint32_t head_inputs(qd_model *m, uint32_t rows, uint32_t embedded,
                            uint32_t hidden) {
  const uint32_t sources[2] = {embedded, hidden};
  uint32_t fused[2], padded = rows > 8 ? tile_rows(rows) : PADDED;
  for (uint32_t j = 0; j < 2; ++j) {
    uint32_t width = j ? STREAMS : HIDDEN, fc_rows = rows * (width / HIDDEN);
    uint32_t normalized = qd_db_alloc(m, (uint64_t)padded * width * 2);
    OP(m, "mtp_input_norm", B(sources[j], m->head_norm[j], normalized),
       P(width), rows, 1, 1, 256);
    const affine *a = &m->head_fc[j];
    if (m->exl3 || rows > 8) {
      // A large prime: staged tiles over the 2,048-wide rows.
      fused[j] = qd_db_linear_large(m, normalized, a, fc_rows, IN_MLP);
      continue;
    }
    uint32_t out = qd_db_alloc(m, (uint64_t)(fc_rows + 31) / 32 * 32 * HIDDEN * 2);
    if (fc_rows == 1)
      OP(m, "affine_vector", B(normalized, a->w, a->s, a->b, out, m->dummy, m->dummy),
         P(HIDDEN, HIDDEN, a->bits, 64, 0), HIDDEN, 1, 1, 32);
    else if (fc_rows <= 5)
      OP(m, "affine_short_batch", B(normalized, a->w, a->s, a->b, out),
         P(HIDDEN, HIDDEN, a->bits, 64, fc_rows), HIDDEN / 4, (fc_rows + 3) / 4, 1, 32);
    else
      OP(m, !m->fast_decode ? "affine_short_nax" :
            a->bits == 8 ? "affine_short_nax_fast_q8" : "affine_short_nax_fast_q4",
         B(normalized, a->w, a->s, a->b, out),
         P(HIDDEN, HIDDEN, a->bits, 64, fc_rows), HIDDEN / 32, (fc_rows + 15) / 16, 1,
         256);
    fused[j] = out;
  }
  uint32_t out = qd_db_alloc(m, (uint64_t)padded * STREAMS * 2);
  FLAT(m, "mtp_add_embedding", B(fused[0], fused[1], out), rows * STREAMS,
       P(rows));
  return out;
}

// One head advance appended to m->ops: a fold of `rows` confirmed rows, or a
// one-row prediction writing its greedy ID to token_out. Returns the mixer
// residual handle (scratch) for a prediction.
static uint32_t emit_head(qd_model *m, uint32_t offset, uint32_t rows,
                          int predict, uint32_t vocab_limit, uint32_t ids,
                          uint32_t hidden, uint32_t pos, uint32_t token_out,
                          int draft_idx, uint32_t rng_u_bits, int correct_next) {
  // A fold takes up to eight rows (NativeMTP.prime with a prefill chunk),
  // or with qd_build_prime a whole chunk.
  uint32_t most = predict ? 1 : m->max_rows > 8 ? m->max_rows : 8;
  if (!rows || rows > most || !vocab_limit || vocab_limit > VOCAB) {
    qd_db_fail(m, "unsupported draft head rows or vocabulary");
    return 0;
  }
  if (!qd_positions_fit(m->capacity, offset, rows)) {
    qd_db_fail(m, "head offset %u is outside the decode graph", offset);
    return 0;
  }
  qd_db_scope(m);
  uint32_t embedded = rows > 8 ? qd_db_alloc(m, (uint64_t)tile_rows(rows) * HIDDEN * 2)
                               : m->head_embedded;
  qd_db_embed(m, ids, embedded, rows, 1);
  uint32_t fused = head_inputs(m, rows, embedded, hidden);
  const layer *l = &m->draft;
  hyper_out h = qd_db_hyper_rows(m, &l->attn_hyper, fused, NULL, 0, 0, 0, rows);
  const attention *a = &l->attention;
  if (!predict) {
    // Only the K/V and index history of a confirmed token survives a fold.
    uint32_t key, value, raw;
    if (rows > 8) {
      key = qd_db_linear_large(m, h.mixed, &a->k, rows, IN_ATTENTION);
      value = qd_db_linear_large(m, h.mixed, &a->v, rows, IN_ATTENTION);
      raw = qd_db_linear_large(m, h.mixed, &a->index, rows, IN_ATTENTION);
    } else {
      key = qd_db_linear_rows(m, h.mixed, &a->k, 0, rows);
      value = qd_db_linear_rows(m, h.mixed, &a->v, 0, rows);
      raw = qd_db_linear_rows(m, h.mixed, &a->index, 0, rows);
    }
    uint32_t k = qd_db_normalized_rows(m, key, a->k_norm, pos, 256, 2, 512, 256, rows);
    qd_db_append_rows(m, a, k, value, raw, pos, offset, rows, 128);
    return 0;
  }
  uint32_t branch = qd_db_attention_block(m, a, h.mixed, offset, pos, 1);
  const uint32_t attn_write[2] = {branch, h.injection};
  hyper_out mlp = qd_db_hyper_block(m, &l->mlp_hyper, h.residual, attn_write, 0, 0, 0);
  uint32_t out = qd_db_alloc(m, HIDDEN * 2);
  qd_db_moe_block(m, &l->moe, mlp.mixed, out, 1);
  const uint32_t mix_write[2] = {out, mlp.injection};
  hyper_out mixer = qd_db_hyper_block(m, &m->head_mixer, mlp.residual, mix_write, 0, 0, 0);
  if (m->fast_decode || m->exl3)
    qd_db_fast_head(m, mixer.mixed, m->scores, vocab_limit, 0, 1);
  else
    OP(m, "vocab_project_q6",
       B(mixer.mixed, m->head[0], m->head[1], m->head[2], m->scores),
       P(0, vocab_limit), (vocab_limit + 7) / 8, 1, 1, 64);
  if (draft_idx >= 0 && m->sampling_mode && m->fast_decode && m->has_topk) {
    uint32_t dblocks = vocab_limit <= 65536 ? 32u : 64u;
    uint32_t apply_seen = m->sample.presence > 0.f ? 1u : 0u;
    uint32_t pres_bits = apply_seen ? f32_bits(m->sample.presence) : 0u;
    OP(m, "vocab_topk_pass1",
       B(m->scores, m->vocab_seen, m->topk_p1_vals, m->topk_p1_ids,
         m->topk_p1_bad),
       P(vocab_limit, dblocks, pres_bits, apply_seen), dblocks, 1, 1, 256);
    uint32_t prev0 = draft_idx >= 1 ? m->draft_token[0] : m->dummy;
    uint32_t prev1 = draft_idx >= 2 ? m->draft_token[1] : m->dummy;
    OP(m, "vocab_topk_sample",
       B(m->topk_p1_vals, m->topk_p1_ids, m->topk_p1_bad, m->vocab_seen, prev0,
         prev1, token_out, m->draft_dist_ids[draft_idx],
         m->draft_dist_probs[draft_idx], m->draft_dist_n[draft_idx]),
       P(dblocks | ((uint32_t)draft_idx << 16), vocab_limit,
         f32_bits(m->sample.temperature), f32_bits(m->sample.top_p),
         f32_bits(m->sample.min_p), m->sample.top_k, pres_bits, rng_u_bits),
       1, 1, 1, 256);
  } else {
    uint32_t blocks = (vocab_limit + 255) / 256;
    OP(m, "vocab_argmax", B(m->scores, m->dummy, m->winners),
       P(vocab_limit, blocks, 0), blocks, 1, 1, 256);
    OP(m, "vocab_argmax", B(m->scores, m->winners, token_out), P(blocks, 1, 1),
       1, 1, 1, 256);
  }
  // Estimate the next target residual from the change in mixer output.
  // This scratch result feeds only a subsequent draft. Verification and
  // accepted history still use the actual trunk outputs.
  // Unpenalized top-1 has the same target and draft choices as greedy.
  // Correct its next draft too, keeping the sampled verification schedule.
  int greedy = !m->sampling_mode || (m->sample.top_k == 1 && !m->sample.presence);
  if (correct_next && greedy && !m->error[0]) {
    hyper_out target = qd_db_hyper_block(m, &m->mixer, hidden, NULL, 0, 0, 0);
    uint32_t next = qd_db_alloc(m, STREAMS * 2);
    FLAT(m, "mtp_correct_residual", B(hidden, mixer.mixed, target.mixed, next),
         STREAMS, P(STREAMS));
    return next;
  }
  return mixer.residual;
}

int qd_build_head(qd_model *m, uint32_t offset, uint32_t rows, int predict,
                  uint32_t vocab_limit, qd_op *ops, uint32_t max,
                  uint32_t *count, uint32_t *residual) {
  *count = 0;
  m->error[0] = 0;
  if (!m->prepared || !m->has_head)
    return qd_db_fail(m, "no prepared draft head");
  m->ops = ops;
  m->op_max = max;
  m->op_count = 0;
  uint32_t r = emit_head(m, offset, rows, predict, vocab_limit, m->head_ids,
                         m->head_hidden, m->head_positions, m->token, -1, 0, 0);
  if (residual)
    *residual = r;
  m->ops = NULL;
  if (m->error[0])
    return -1;
  *count = m->op_count;
  return 0;
}

int qd_build_prime(qd_model *m, uint32_t offset, uint32_t rows, uint32_t bank,
                   qd_op *ops, uint32_t max, uint32_t *count) {
  *count = 0;
  m->error[0] = 0;
  if (!m->prepared || !m->has_head)
    return qd_db_fail(m, "no prepared draft head");
  if (bank > 1 || rows <= 8)
    return qd_db_fail(m, "a prime folds more than eight rows of bank 0 or 1");
  m->ops = ops;
  m->op_max = max;
  m->op_count = 0;
  emit_head(m, offset, rows, 0, VOCAB, m->head_ids, m->residual[bank],
            m->head_positions, m->token, -1, 0, 0);
  m->ops = NULL;
  if (m->error[0])
    return -1;
  *count = m->op_count;
  return 0;
}

static void emit_restore(qd_model *m, uint32_t position, uint32_t bank,
                         uint32_t count) {
  if (!m->has_batch) {
    qd_db_fail(m, "no prepared batched verifier");
    return;
  }
  if (bank > 1 || !count || count >= QD_VERIFY_ROWS ||
      !qd_positions_fit(m->capacity, position, count)) {
    qd_db_fail(m, "invalid verifier prefix");
    return;
  }
  qd_db_scope(m);
  FLAT(m, "ple_save_conv", B(m->verify_normed, m->ple.conv_state),
       count * STREAMS, P(count, position));
  for (uint32_t i = 0; i < m->layers; ++i) {
    if (m->kinds[i] != QD_LINEAR)
      continue;
    const delta *d = &m->layer[i].delta;
    FLAT(m, "checkpoint_select_u16", B(d->conv_snapshots, d->conv[bank]),
         Q4_DELTA_CONV_STATE, P(Q4_DELTA_CONV_STATE, count - 1));
    if (!m->deferred_delta)
      FLAT(m, "checkpoint_select_f32", B(d->state_snapshots, d->state[bank]),
           Q4_DELTA_RECURRENT_STATE, P(Q4_DELTA_RECURRENT_STATE, count - 1));
  }
  FLAT(m, "checkpoint_select_u16", B(m->residual[bank], m->accepted), STREAMS,
       P(STREAMS, count - 1));
}

static void emit_flush_delta(qd_model *m, uint32_t bank, uint32_t count) {
  if (!m->deferred_delta || bank > 1 || !count || count >= QD_VERIFY_ROWS) {
    qd_db_fail(m, "invalid deferred DeltaNet flush");
    return;
  }
  qd_db_scope(m);
  for (uint32_t i = 0; i < m->layers; ++i) {
    if (m->kinds[i] != QD_LINEAR)
      continue;
    const delta *d = &m->layer[i].delta;
    OP(m, "delta_scan_deferred",
       B(d->verify_conv[1 - bank], d->verify_gb[1 - bank],
         d->verify_conv[bank], d->verify_gb[bank], d->state[bank],
         d->state[1 - bank], m->dummy),
       P(0, count), 128, 32, 1, 32);
  }
}

int qd_build_restore(qd_model *m, uint32_t position, uint32_t bank,
                     uint32_t count, qd_op *ops, uint32_t max,
                     uint32_t *out_count) {
  *out_count = 0;
  m->error[0] = 0;
  if (!m->prepared)
    return qd_db_fail(m, "qd_prepare has not succeeded");
  m->ops = ops;
  m->op_max = max;
  m->op_count = 0;
  emit_restore(m, position, bank, count);
  m->ops = NULL;
  if (m->error[0])
    return -1;
  *out_count = m->op_count;
  return 0;
}

int qd_build_block(qd_model *m, const qd_block *b, qd_op *ops, uint32_t max,
                   uint32_t *count, uint32_t *starts, uint32_t *segments) {
  *count = *segments = 0;
  m->error[0] = 0;
  if (!m->prepared || !m->has_head)
    return qd_db_fail(m, "no prepared draft head");
  if (b->predicts > 3)
    return qd_db_fail(m, "at most three chained drafts");
  m->ops = ops;
  m->op_max = max;
  m->op_count = 0;
  if (b->restore_count) {
    starts[(*segments)++] = m->op_count;
    emit_restore(m, b->restore_position, b->restore_bank, b->restore_count);
  }
  if (b->flush_delta) {
    starts[(*segments)++] = m->op_count;
    emit_flush_delta(m, b->flush_bank, b->flush_delta);
  }
  if (b->fold_rows) {
    starts[(*segments)++] = m->op_count;
    emit_head(m, b->fold_offset, b->fold_rows, 0, VOCAB, m->head_ids,
              m->head_hidden, m->head_positions, m->token, -1, 0, 0);
  }
  for (uint32_t i = 0; i < b->predicts && !m->error[0]; ++i) {
    starts[(*segments)++] = m->op_count;
    uint32_t residual = emit_head(
        m, b->predict_offset + i, 1, 1, b->vocab_limit,
        i ? m->draft_token[i - 1] : m->draft_ids, m->draft_hidden[i],
        m->draft_positions[i], m->draft_token[i], (int)i, b->draft_rng_u[i],
        m->rows_mtp && i + 1 < b->predicts);
    if (i + 1 < b->predicts)
      FLAT(m, "forward_copy_bf16", B(residual, m->draft_hidden[i + 1]), STREAMS,
           P(STREAMS));
  }
  m->ops = NULL;
  if (m->error[0])
    return -1;
  *count = m->op_count;
  return 0;
}

static void emit_dflash_commit(qd_model *m, uint32_t position, uint32_t rows) {
  if (!m->has_dflash) {
    qd_db_fail(m, "no prepared DFlash2 draft model");
    return;
  }
  uint32_t most = m->max_rows > 8 ? m->max_rows : 8;
  if (!rows || rows > most || !qd_positions_fit(m->capacity, position, rows)) {
    qd_db_fail(m, "invalid DFlash2 commit range (%u + %u)", position, rows);
    return;
  }
  qd_db_scope(m);
  if (rows <= 16) {
    uint32_t padded = 16;
    // Fixed grid.y = 1 (and 8 for norms) on 1..8 verify commits so all commit lengths share 1 variant.
    uint32_t gy_lin = rows <= 8 ? 1u : 2u;
    uint32_t gy_norm = rows <= 8 ? 8u : rows;
    uint32_t proj = qd_db_alloc(m, (uint64_t)padded * HIDDEN * 2);
    uint32_t ctx = qd_db_alloc(m, (uint64_t)padded * HIDDEN * 2);
    OP(m, "dflash_bf16_linear_small", B(m->dflash_taps, m->dflash_fc, proj),
       P(5 * HIDDEN, HIDDEN, rows), HIDDEN / 8, gy_lin, 1, 128);
    OP(m, "dflash_rmsnorm", B(proj, m->dflash_hidden_norm, ctx), P(rows),
       1, gy_norm, 1, 256);
    // Per-layer K/V scratch (80 KiB total) so all 10 projections run in parallel.
    uint32_t k_tmp[5], v_tmp[5];
    for (uint32_t l = 0; l < 5; ++l) {
      k_tmp[l] = qd_db_alloc(m, (uint64_t)padded * 256 * 2);
      v_tmp[l] = qd_db_alloc(m, (uint64_t)padded * 256 * 2);
      const dflash_layer *dl = &m->dflash_layer[l];
      OP(m, "dflash_bf16_linear_small", B(ctx, dl->k_proj, k_tmp[l]),
         P(HIDDEN, 256, rows), 256 / 8, gy_lin, 1, 128);
      OP(m, "dflash_bf16_linear_small", B(ctx, dl->v_proj, v_tmp[l]),
         P(HIDDEN, 256, rows), 256 / 8, gy_lin, 1, 128);
    }
    for (uint32_t l = 0; l < 5; ++l) {
      const dflash_layer *dl = &m->dflash_layer[l];
      OP(m, "dflash_k_norm_rope_append",
         B(k_tmp[l], v_tmp[l], dl->k_norm, dl->keys, dl->values),
         P(rows, position, QD_DFLASH_WINDOW), 2, gy_norm, 1, 32);
    }
  } else {
    uint32_t padded = (rows + 63u) / 64u * 64u;
    uint32_t proj = qd_db_alloc(m, (uint64_t)padded * HIDDEN * 2);
    uint32_t ctx = qd_db_alloc(m, (uint64_t)padded * HIDDEN * 2);
    OP(m, "dflash_bf16_linear_large", B(m->dflash_taps, m->dflash_fc, proj),
       P(5 * HIDDEN, HIDDEN, padded), HIDDEN / 64, padded / 64, 1, 128);
    OP(m, "dflash_rmsnorm", B(proj, m->dflash_hidden_norm, ctx), P(rows),
       1, rows, 1, 256);
    uint32_t k_tmp = qd_db_alloc(m, (uint64_t)padded * 256 * 2);
    uint32_t v_tmp = qd_db_alloc(m, (uint64_t)padded * 256 * 2);
    for (uint32_t l = 0; l < 5; ++l) {
      const dflash_layer *dl = &m->dflash_layer[l];
      OP(m, "dflash_bf16_linear_large", B(ctx, dl->k_proj, k_tmp),
         P(HIDDEN, 256, padded), 256 / 64, padded / 64, 1, 128);
      OP(m, "dflash_bf16_linear_large", B(ctx, dl->v_proj, v_tmp),
         P(HIDDEN, 256, padded), 256 / 64, padded / 64, 1, 128);
      OP(m, "dflash_k_norm_rope_append",
         B(k_tmp, v_tmp, dl->k_norm, dl->keys, dl->values),
         P(rows, position, QD_DFLASH_WINDOW), 2, rows, 1, 32);
    }
  }
}

static void emit_dflash_draft(qd_model *m, uint32_t prefix_len, int shortlist) {
  if (!m->has_dflash || !m->has_batch) {
    qd_db_fail(m, "no prepared DFlash2 draft model");
    return;
  }
  // Mask slots past the request end only use block-local K/V. Absolute
  // positions for RoPE need no entries in the target's context buffers.
  if (prefix_len >= m->capacity || prefix_len >= QD_ENGINE_MAX_CAPACITY) {
    qd_db_fail(m, "DFlash2 draft prefix %u is outside the decode graph", prefix_len);
    return;
  }
  qd_db_scope(m);
  uint32_t h_a = qd_db_alloc(m, 16 * HIDDEN * 2);
  uint32_t h_b = qd_db_alloc(m, 16 * HIDDEN * 2);
  uint32_t h_c = qd_db_alloc(m, 16 * HIDDEN * 2);
  uint32_t res_a = qd_db_alloc(m, 16 * HIDDEN * 2);
  uint32_t res_b = qd_db_alloc(m, 16 * HIDDEN * 2);
  uint32_t delta = qd_db_alloc(m, 16 * 512 * 2);
  uint32_t q_raw = qd_db_alloc(m, 16 * HIDDEN * 2);
  uint32_t k_raw = qd_db_alloc(m, 16 * 256 * 2);
  uint32_t v_blk = qd_db_alloc(m, 16 * 256 * 2);
  uint32_t q_rot = qd_db_alloc(m, 16 * HIDDEN * 2);
  uint32_t k_rot = qd_db_alloc(m, 16 * 256 * 2);
  uint32_t attn_out = qd_db_alloc(m, 16 * HIDDEN * 2);
  uint32_t mlp_mid = qd_db_alloc(m, 16 * 6144 * 2);

  qd_db_embed(m, m->dflash_ids, res_a, 8, 1);

  uint32_t cur_res = res_a;
  uint32_t cur_x = 0;
  for (uint32_t l = 0; l < 5; ++l) {
    const dflash_layer *dl = &m->dflash_layer[l];
    if (l == 0) {
      OP(m, "dflash_rmsnorm", B(res_a, dl->input_norm, h_a), P(8), 1, 8, 1, 256);
    } else {
      uint32_t next_res = cur_res == res_a ? res_b : res_a;
      OP(m, "dflash_add_rmsnorm",
         B(cur_x, cur_res, dl->input_norm, h_a, next_res), P(8), 1, 8, 1, 256);
      cur_res = next_res;
    }
    OP(m, "dflash_bf16_linear_small", B(h_a, dl->attn_conv_proj, delta),
       P(HIDDEN, 512, 8), 512 / 8, 1, 1, 128);
    OP(m, "dflash_grouped_conv", B(h_a, delta, dl->attn_conv_base, h_b),
       P(8, 0), 8, 8, 1, 256);
    OP(m, "dflash_bf16_linear_small", B(h_b, dl->q_proj, q_raw),
       P(HIDDEN, HIDDEN, 8), HIDDEN / 8, 1, 1, 128);
    OP(m, "dflash_bf16_linear_small", B(h_b, dl->k_proj, k_raw),
       P(HIDDEN, 256, 8), 256 / 8, 1, 1, 128);
    OP(m, "dflash_bf16_linear_small", B(h_b, dl->v_proj, v_blk),
       P(HIDDEN, 256, 8), 256 / 8, 1, 1, 128);
    OP(m, "dflash_qk_norm_rope",
       B(q_raw, k_raw, dl->q_norm, dl->k_norm, q_rot, k_rot),
       P(8, prefix_len), 18, 8, 1, 32);
    OP(m, "dflash_attn_sliding",
       B(q_rot, k_rot, v_blk, dl->keys, dl->values, attn_out),
       P(prefix_len, QD_DFLASH_WINDOW, 8), 16, 8, 1, 256);
    OP(m, "dflash_bf16_linear_small", B(attn_out, dl->o_proj, h_b),
       P(HIDDEN, HIDDEN, 8), HIDDEN / 8, 1, 1, 128);
    OP(m, "dflash_grouped_conv", B(h_b, delta, dl->attn_conv_base, h_c),
       P(8, 1), 8, 8, 1, 256);
    uint32_t next_res = cur_res == res_a ? res_b : res_a;
    OP(m, "dflash_add_rmsnorm", B(h_c, cur_res, dl->post_norm, h_a, next_res),
       P(8), 1, 8, 1, 256);
    cur_res = next_res;
    OP(m, "dflash_bf16_linear_small", B(h_a, dl->mlp_conv_proj, delta),
       P(HIDDEN, 512, 8), 512 / 8, 1, 1, 128);
    OP(m, "dflash_grouped_conv", B(h_a, delta, dl->mlp_conv_base, h_b),
       P(8, 0), 8, 8, 1, 256);
    OP(m, "dflash_bf16_glu_small", B(h_b, dl->gate_proj, dl->up_proj, mlp_mid),
       P(HIDDEN, 6144, 8), 6144 / 4, 1, 1, 128);
    OP(m, "dflash_bf16_linear_small", B(mlp_mid, dl->down_proj, h_b),
       P(6144, HIDDEN, 8), HIDDEN / 8, 1, 1, 128);
    OP(m, "dflash_grouped_conv", B(h_b, delta, dl->mlp_conv_base, h_c),
       P(8, 1), 8, 8, 1, 256);
    cur_x = h_c;
  }

  OP(m, "dflash_final_norm_pred", B(cur_x, cur_res, m->dflash_norm, h_a),
     P(7), 1, 7, 1, 256);

  uint32_t scores7 = m->batch_scores[7 - 3];
  uint32_t head = VOCAB, scored = VOCAB;
  if (shortlist && m->fast_decode && !m->exl3)
    head = QD_DFLASH_SHORT, scored = QD_DFLASH_SHORT + QD_DFLASH_TAIL;
  if (m->exl3)
    qd_db_fast_head(m, h_a, scores7, VOCAB, 0, 7);
  else if (m->fast_decode)
    OP(m, "vocab_project_q6_nax_batch_r7",
       B(h_a, m->head[0], m->head[1], m->head[2], scores7),
       P(scored, head, VOCAB - scored), (scored + 31) / 32, 1, 1, 256);
  else
    OP(m, "vocab_project_q6_n_7",
       B(h_a, m->head[0], m->head[1], m->head[2], scores7), P(VOCAB),
       (VOCAB + 7) / 8, 1, 1, 64);
  OP(m, "dflash_bf16_linear_small",
     B(h_a, m->dflash_hidden_proj, m->dflash_proj_h),
     P(HIDDEN, 256, 7), 256 / 8, 1, 1, 128);
  OP(m, "vocab_topk_pass1_16",
     B(scores7, m->dummy, m->dflash_topk_p1_vals, m->dflash_topk_p1_ids,
       m->dflash_topk_p1_bad),
     P(scored, 64, 0, 0), 64, 7, 1, 256);
  OP(m, "vocab_topk_pass2_16",
     B(m->dflash_topk_p1_vals, m->dflash_topk_p1_ids, m->dflash_topk_p1_bad,
       m->dflash_topk_vals, m->dflash_topk_ids, m->dflash_topk_meta),
     P(64, 0), 1, 7, 1, 256);
}

int qd_build_dflash_commit(qd_model *m, uint32_t position, uint32_t rows,
                           qd_op *ops, uint32_t max, uint32_t *count) {
  *count = 0;
  m->error[0] = 0;
  if (!m->prepared || !m->has_dflash)
    return qd_db_fail(m, "no prepared DFlash2 draft model");
  m->ops = ops;
  m->op_max = max;
  m->op_count = 0;
  emit_dflash_commit(m, position, rows);
  m->ops = NULL;
  if (m->error[0])
    return -1;
  *count = m->op_count;
  return 0;
}

int qd_build_dflash_block(qd_model *m, const qd_dflash_block *b, qd_op *ops,
                          uint32_t max, uint32_t *count, uint32_t *starts,
                          uint32_t *segments) {
  *count = *segments = 0;
  m->error[0] = 0;
  if (!m->prepared || !m->has_dflash)
    return qd_db_fail(m, "no prepared DFlash2 draft model");
  m->ops = ops;
  m->op_max = max;
  m->op_count = 0;
  if (b->restore_count) {
    starts[(*segments)++] = m->op_count;
    emit_restore(m, b->restore_position, b->restore_bank, b->restore_count);
  }
  if (b->flush_delta) {
    starts[(*segments)++] = m->op_count;
    emit_flush_delta(m, b->flush_bank, b->flush_delta);
  }
  if (b->commit_rows) {
    starts[(*segments)++] = m->op_count;
    emit_dflash_commit(m, b->commit_position, b->commit_rows);
  }
  if (b->do_draft) {
    starts[(*segments)++] = m->op_count;
    emit_dflash_draft(m, b->draft_prefix, b->shortlist);
  }
  m->ops = NULL;
  if (m->error[0])
    return -1;
  *count = m->op_count;
  return 0;
}
