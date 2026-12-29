// quench-server's memory admission. See server_plan.h.
#include "server_plan.h"

#include "provider_policy.h"

#include <stdio.h>
#include <string.h>

#define GiB (1024.0 * 1024.0 * 1024.0)

uint32_t qs_default_capacity(const qs_model *m, const qd_hardware *hw) {
  return qd_plan_default_capacity(m->arch, m->directory, m->dflash_dir, m->kv_nvfp4,
                                  m->no_tune ? NULL : hw);
}

// reopen(): the family's chunk unless given --chunk, the
// policy's draft depth unless DFlash2 replaces it, the slot's KV format.
static qd_plan_options options_for(const qs_model *m, const qd_hardware *hw, uint32_t capacity) {
  return (qd_plan_options){.capacity = capacity,
                           .chunk = m->chunk,
                           .kv_nvfp4 = m->kv_nvfp4,
                           .mtp_depth = m->arch == QD_ARCH_MISTRAL5 && m->nemo_mtp
                                            ? (int)m->nemo_mtp : -1,
                           .dflash_dir = m->dflash_dir && *m->dflash_dir ? m->dflash_dir : NULL,
                           .no_dspark = m->no_dspark,
                           .prefill = m->prefill,
                           .expert_bytes = m->expert_bytes,
                           .nonauto = m->nonauto, .metallib = m->metallib,
                           .hardware = hw};
}

int qs_resolve_capacity(const qs_model *m, const qd_hardware *hw, uint32_t *capacity,
                        char *error, size_t size) {
  int most = m->capacity == QS_CAPACITY_MAX;
  *capacity = m->capacity;
  if (hw && !hw->memory)
    hw = NULL;
  char why[768] = "this machine's memory could not be read";
  qd_plan_context *c = most && !hw ? NULL : qd_plan_open(m->directory, why, sizeof why);
  if (!c) {
    // No plan to check against: only the engine's own ceiling is known.
    uint32_t positions = qd_model_positions(m->directory);
    if (!most && m->capacity <= positions)
      return 0;
    if (most)
      snprintf(error, size, "--capacity max needs a memory plan for %s: %s; give a number instead",
               m->name, why);
    else
      snprintf(error, size, "capacity %u is past the %u positions Quench runs it at",
               m->capacity, positions);
    *capacity = 0;
    return -1;
  }
  int rc = 0;
  qd_plan_options o = options_for(m, hw, 0);
  if (most) {
    qd_memory_plan p;
    if (qd_plan_eval(c, &o, &p, why, sizeof why)) {
      snprintf(error, size, "--capacity max needs a memory plan for %s: %s; give a number instead",
               m->name, why);
      rc = -1;
    } else {
      *capacity = qd_plan_max_capacity(c, &o, hw, QD_FIT_YES);
      if (*capacity < QS_CAPACITY_MIN)
        *capacity = qd_plan_max_capacity(c, &o, hw, QD_FIT_TIGHT);
      if (*capacity < QS_CAPACITY_MIN) {
        snprintf(error, size, "%s does not fit this Mac at any context length; run quench check "
                              "for the figures", m->name);
        rc = -1;
      }
      // Other apps hold memory too. They lower the choice, but not below the
      // default, which opens whatever else is running.
      if (hw->measured) {
        qd_hardware now = *hw;
        qd_hardware_beside(&now, qd_memory_elsewhere());
        uint32_t beside = qd_plan_max_capacity(c, &o, &now, QD_FIT_YES);
        uint32_t usual = qs_default_capacity(m, hw);
        if (beside < usual)
          beside = usual;
        if (beside < *capacity)
          *capacity = beside;
      }
    }
    if (rc)
      *capacity = 0;
  } else if (qd_plan_past_limit(c, m->capacity, why, sizeof why)) {
    uint32_t fits = hw ? qd_plan_max_capacity(c, &o, hw, QD_FIT_TIGHT) : 0;
    *capacity = qd_plan_position_limit(c, NULL);
    if (fits)
      snprintf(error, size, "%s: %s; up to %u positions fit this Mac (--capacity max picks the "
                            "most with room to spare)", m->name, why, fits);
    else
      snprintf(error, size, "%s: %s", m->name, why);
    rc = -1;
  }
  qd_plan_close(c);
  return rc;
}

void qs_plan_model(const qs_model *m, const qd_hardware *hw, qs_model_plan *out) {
  memset(out, 0, sizeof *out);
  snprintf(out->name, sizeof out->name, "%s", m->name ? m->name : "");
  out->explicit_capacity = m->capacity && !m->capacity_default;
  out->capacity = m->capacity ? m->capacity : qs_default_capacity(m, hw);
  if (!hw || !hw->memory) {
    snprintf(out->note, sizeof out->note, "this machine's memory could not be read");
    return;
  }
  if (m->arch == QD_ARCH_UNKNOWN) {
    snprintf(out->note, sizeof out->note, "the model's family is not known yet");
    return;
  }
  qd_plan_context *c = qd_plan_open(m->directory, out->note, sizeof out->note);
  if (!c)
    return;
  qd_plan_options o = options_for(m, hw, out->capacity);
  if (!qd_plan_eval(c, &o, &out->plan, out->note, sizeof out->note)) {
    out->max_fits = qd_plan_max_capacity(c, &o, hw, QD_FIT_YES);
    out->max_tight = qd_plan_max_capacity(c, &o, hw, QD_FIT_TIGHT);
    out->planned = 1;
    out->note[0] = 0;
  }
  qd_plan_close(c);
}

void qs_decide(const qs_model_plan *p, const qd_hardware *hw, uint64_t resident,
               int startup, int allow_overcommit, qs_decision *d) {
  memset(d, 0, sizeof *d);
  d->capacity = p->capacity;
  if (!p->planned)
    return;
  const qd_memory_plan *m = &p->plan;
  uint64_t limit = qd_hardware_gpu_limit(hw);
  d->available = limit > resident ? limit - resident : 0;
  int scratch = m->scratch > qd_plan_scratch_limit();
  int buffer = hw->max_buffer && m->largest_buffer > hw->max_buffer;
  int memory = m->total > d->available;
  if (!scratch && !buffer && !memory) {
    // Tight in the working set's last eighth, counting what else is resident.
    uint64_t roomy = limit - limit / 8;
    d->fit = resident >= roomy || m->total > roomy - resident ? QD_FIT_TIGHT : qd_plan_fit(m, hw);
    return;
  }
  d->fit = QD_FIT_NO;
  d->shortfall = memory ? m->total - d->available : 0;
  size_t n = 0, size = sizeof d->message;
#define ADD(...) n += (size_t)snprintf(d->message + n, n < size ? size - n : 0, __VA_ARGS__)
  if (scratch)
    ADD("%s does not fit: its graph scratch needs %.2f GiB, past the engine's %.0f GiB "
        "limit; a smaller --chunk needs less",
        p->name, (double)m->scratch / GiB, (double)qd_plan_scratch_limit() / GiB);
  else if (memory) {
    ADD("%s does not fit: it needs %.2f GiB of Metal memory at %u positions, %.2f GiB more "
        "than the %.2f GiB free of this Mac's %.2f GiB GPU working set",
        p->name, (double)m->total / GiB, p->capacity, (double)d->shortfall / GiB,
        (double)d->available / GiB, (double)limit / GiB);
    if (resident)
      ADD(" (other lanes hold %.2f GiB)", (double)resident / GiB);
  } else
    ADD("%s does not fit: its largest buffer needs %.2f GiB, past Metal's %.2f GiB limit "
        "for one buffer",
        p->name, (double)m->largest_buffer / GiB, (double)hw->max_buffer / GiB);
  // The capacity search is against the whole working set.
  if (!scratch && !resident) {
    if (p->max_tight && p->max_tight < p->capacity)
      ADD("; up to %u positions fit (--capacity %s=%u)", p->max_tight, p->name, p->max_tight);
    else if (!p->max_tight)
      ADD("; no context length fits");
  }
  if (allow_overcommit) {
    d->action = QS_WARN;
    ADD("; --allow-overcommit lets it load");
  } else if (startup && !p->explicit_capacity) {
    d->action = QS_WARN;
    ADD("; keeping the default %u positions", p->capacity);
  } else {
    d->action = QS_REFUSE;
    ADD("; --allow-overcommit loads it anyway");
  }
#undef ADD
}

uint64_t qs_lane_bytes(const qs_model_plan *p, uint64_t fallback_bytes) {
  return p && p->planned && p->plan.total ? p->plan.total : fallback_bytes;
}

void qs_plan_line(const qs_model_plan *p, const qd_hardware *hw, char *out, size_t size) {
  if (!p->planned) {
    snprintf(out, size, "memory plan for %s: none (%s), %u positions", p->name,
             p->note[0] ? p->note : "not planned", p->capacity);
    return;
  }
  const qd_memory_plan *m = &p->plan;
  int n = snprintf(out, size,
                   "memory plan for %s: %.2f GiB of a %.2f GiB GPU working set (weights "
                   "%.2f, drafts %.2f, state %.2f, KV %.2f, scratch %.2f) at %u positions, "
                   "chunk %u, KV %s, drafts %s: %s",
                   p->name, (double)m->total / GiB, (double)qd_hardware_gpu_limit(hw) / GiB,
                   (double)m->weights / GiB, (double)m->draft_weights / GiB,
                   (double)m->state / GiB, (double)m->kv / GiB, (double)m->scratch / GiB,
                   p->capacity, m->chunk, qd_kv_name(m->kv_nvfp4), m->drafts,
                   qd_fit_name(qd_plan_fit(m, hw)));
  if (n > 0 && (size_t)n < size) {
    if (p->max_tight)
      n += snprintf(out + n, size - (size_t)n, "; up to %u positions fit", p->max_tight);
    else
      n += snprintf(out + n, size - (size_t)n, "; no context length fits");
  }
  if (n > 0 && (size_t)n < size && m->model_positions)
    n += snprintf(out + n, size - (size_t)n, "; the model's own maximum is %u", m->model_positions);
  if (n > 0 && (size_t)n < size && m->experts)
    snprintf(out + n, size - (size_t)n, "; %.2f of %.2f GiB of experts in memory, the rest read "
             "from the SSD", (double)m->experts / GiB, (double)m->expert_all / GiB);
}

json_t *qs_memory_json(const qs_model_plan *p, const qd_hardware *hw) {
  if (!p->planned)
    return NULL;
  json_t *out = json_pack("{s:I,s:I,s:s,s:I,s:I}", "planned_bytes", (json_int_t)p->plan.total,
                   "working_set_bytes", (json_int_t)qd_hardware_gpu_limit(hw), "verdict",
                   qd_fit_name(qd_plan_fit(&p->plan, hw)), "max_capacity_fits",
                   (json_int_t)p->max_fits, "max_capacity_tight", (json_int_t)p->max_tight);
  if (out && p->plan.experts) {
    json_object_set_new(out, "expert_bytes", json_integer((json_int_t)p->plan.experts));
    json_object_set_new(out, "expert_total_bytes", json_integer((json_int_t)p->plan.expert_all));
  }
  return out;
}

json_t *qs_plan_json(const qs_model_plan *p, const qd_hardware *hw, const qs_decision *d) {
  static const char *const actions[] = {"load", "warn", "refuse"};
  json_t *out = json_pack("{s:s,s:b,s:I,s:s,s:s}", "id", p->name, "planned", p->planned,
                          "capacity", (json_int_t)p->capacity, "capacity_source",
                          p->explicit_capacity ? "explicit" : "default", "action",
                          actions[d->action]);
  if (!out)
    return NULL;
  if (d->message[0])
    json_object_set_new(out, "message", json_string(d->message));
  if (!p->planned) {
    json_object_set_new(out, "note", json_string(p->note));
    return out;
  }
  const qd_memory_plan *m = &p->plan;
  const qd_model_family *f = qd_family(m->arch);
  json_t *plan = json_pack(
      "{s:s,s:I,s:s,s:s,s:I,s:I,s:I,s:I,s:I,s:I,s:I,s:I,s:s,s:s,s:I,s:I,s:I,s:I,s:I,s:I}", "family",
      f ? f->name : "", "chunk", (json_int_t)m->chunk, "kv", qd_kv_name(m->kv_nvfp4),
      "drafts", m->drafts, "total", (json_int_t)m->total, "weights", (json_int_t)m->weights,
      "draft_weights", (json_int_t)m->draft_weights, "state", (json_int_t)m->state, "kv_bytes",
      (json_int_t)m->kv, "scratch", (json_int_t)m->scratch, "largest_buffer",
      (json_int_t)m->largest_buffer, "working_set", (json_int_t)qd_hardware_gpu_limit(hw),
      "verdict", qd_fit_name(qd_plan_fit(m, hw)), "fit", qd_fit_name(d->fit), "available",
      (json_int_t)d->available, "shortfall", (json_int_t)d->shortfall, "max_capacity_fits",
      (json_int_t)p->max_fits, "max_capacity_tight", (json_int_t)p->max_tight,
      "engine_max_capacity", (json_int_t)m->max_capacity, "model_max_context",
      (json_int_t)m->model_positions);
  if (plan && m->arch == QD_ARCH_MISTRAL5 && m->mtp_depth)
    json_object_set_new(plan, "mtp_depth", json_integer(m->mtp_depth));
  if (plan && m->media)
    json_object_set_new(plan, "media", json_integer((json_int_t)m->media));
  if (plan && m->experts) {
    json_object_set_new(plan, "experts", json_integer((json_int_t)m->experts));
    json_object_set_new(plan, "expert_total", json_integer((json_int_t)m->expert_all));
  }
  if (plan)
    json_object_update(out, plan);
  json_decref(plan);
  return out;
}
