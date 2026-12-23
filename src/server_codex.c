// Codex's own model catalog, which a provider's model_catalog_url points to.
#include "model_family.h"
#include "server_catalog.h"

#include <string.h>

// What Codex's effort menu says next to each name.
static const char *describe(const char *effort, int is_switch) {
  static const struct { const char *effort, *text;
  } k_text[] = {{"none", "Thinking off"},
                {"low", "Light thinking"},
                {"medium", "Moderate thinking"},
                {"high", "Deep thinking"},
                {"xhigh", "Deeper thinking"},
                {"max", "Deepest thinking"}};
  if (is_switch && strcmp(effort, "none"))
    return "Thinking on";
  for (size_t i = 0; i < sizeof k_text / sizeof *k_text; ++i)
    if (!strcmp(effort, k_text[i].effort))
      return k_text[i].text;
  return effort;
}

json_t *qs_codex_model(const char *id, uint32_t capacity, uint32_t flags,
                       const qc_thinking *thinking) {
  if (!(flags & QD_CAP_CHAT))
    return NULL;
  json_t *own = qc_thinking_quench(thinking), *efforts = json_object_get(own, "efforts");
  int is_switch = qc_thinking_kind_of(thinking) == QC_THINKS_SWITCH;
  json_t *levels = json_array(); // the lowest first, as Codex lists its own
  for (size_t i = json_array_size(efforts); i-- > 0;) {
    const char *effort = json_string_value(json_array_get(efforts, i));
    json_array_append_new(levels, json_pack("{s:s,s:s}", "effort", effort, "description",
                                            describe(effort, is_switch)));
  }
  json_t *input = json_pack("[s]", "text");
  if (flags & QD_CAP_IMAGE)
    json_array_append_new(input, json_string("image"));
  // Everything but the name, context, efforts and input is what Codex assumes
  // for a model it doesn't know, so its instructions and tools stay the same.
  // Codex rejects the whole catalog if a field without a default is missing.
  json_t *row = json_pack(
      "{s:s,s:s,s:n,s:o,s:O,s:s,s:s,s:b,s:i,s:b,s:{s:s,s:i},s:[],s:i,s:i,s:o,s:s}", "slug", id,
      "display_name", id, "description", "supported_reasoning_levels", levels,
      "default_reasoning_level", json_object_get(own, "default"), "shell_type", "unified_exec",
      "visibility", "list", "supported_in_api", 1, "priority", 99, "support_verbosity", 0,
      "truncation_policy", "mode", "bytes", "limit", 10000, "experimental_supported_tools",
      "context_window", (int)capacity, "max_context_window", (int)capacity, "input_modalities",
      input, "base_instructions", qs_codex_instructions);
  json_decref(own);
  return row;
}
