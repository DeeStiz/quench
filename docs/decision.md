# Nemotron 3.5 Decision 8B NVFP4

Use [NVIDIA's Decision checkpoint](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4/tree/ef1a265d1bb1cf78685ef48cf249a9e3e0b28535)
to classify supplied evidence against named options. Each question gets a
bidirectional Ministral 3 read with a single masked position. Only the
candidate codes are scored. There is no generated text, streaming or KV cache.

## Run

Keep `config.json`, `decision.json`, `tokenizer.json`, `decision_template.jinja`
and `model.safetensors` together in the checkpoint folder. No conversion is needed.
The CLI reads one System One request from stdin. Its positional directory
selects the weights and the request's model field names the result.

```sh
make build/quench-decision build/quench-server build/stages.metallib
MODEL="$HOME/models/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4"
cat > build/ticket.json <<'JSON'
{
  "model": "decision",
  "state": "The service is down and all users are affected.",
  "questions": {
    "urgent": {"type": "noul", "instructions": "Does the ticket need urgent attention?"},
    "team": {"type": "choice", "instructions": "Who should respond?",
             "criteria": {"billing": "Invoice questions", "ops": "Service outages"}},
    "impact": {"type": "score", "instructions": "Rate user impact.",
               "criteria": ["None", "Partial outage", "Full outage"]}
  }
}
JSON
build/quench-decision "$MODEL" --device cpu < build/ticket.json
```

Metal is the default for both the CLI and server. The example above explicitly
uses the CPU so it can run alongside the live server. To run on the GPU, use
the existing server or, in an approved exclusive window with consumers paused
and requests drained, run

```sh
quench-build gpu --consumers-paused -- build/quench-decision "$MODEL" < build/ticket.json
```

The CLI looks for `stages.metallib` beside the executable. Override that path
with `--metallib PATH`. A Metal error fails the read. To keep chat resident,
use `--decision-device cpu` on the server.

Serve Decision alone on a separate CPU port with
`build/quench-server "$MODEL" --model-name decision --decision-device cpu --port 8091`.
For a server with a chat primary, append `--decision-model "decision=$MODEL"`
to its startup command instead. The registered name appears in `GET /v1/models`.
Use that exact name in requests to the server.

```sh
curl -fsS http://127.0.0.1:8091/v1/systemone \
  -H 'Content-Type: application/json' --data-binary @build/ticket.json
```

Read `answers.urgent.noul` for the probability of true, `answers.team.choice`
for the winning key and `answers.impact.score` for the expected zero-based
level. Choice and score include probabilities and confidence. Confidence
measures how concentrated the scores are. It is not calibrated accuracy.
For custom Boolean descriptions, supply `criteria` keyed by `false` and `true`.

## Limits and implementation

- Quench accepts text or JSON state and 1–512 named questions. Every question
  needs `instructions`. Choice and score need 2–256 candidates. Choice follows
  object insertion order. Score follows array order.
- Both CPU and Metal backends enforce a 4,096-token limit per rendered question (also at most 1 MiB
  rendered and 1 MiB per HTTP request), including the full state, options and template. Overlong inputs
  fail before inference. NVIDIA specifies up to 131,072 tokens for this model.
- The default layout is `state_sees_own_question`. To restrict state rows to
  state keys, pass `"read_kwargs":{"decision_attention_layout":"state_sees_no_questions"}`.
  Quench runs separate reads in both cases, without packing or reusing state.
  `usage.input_tokens` includes each read. The server serializes Decision
  requests. Only the System One schema is implemented.
- Metal reads acquire the shared stage device only after all questions pass
  validation. This waits for chat to finish and evicts its engine, including
  cached prefixes. Decision stays resident for subsequent reads until chat
  needs the device or another lane needs the memory. Chat reloads on demand.
  Check `quench.device` and `quench.active` in the model listing.
- [The loader](../src/decision_config.c) validates 34 layers and the ModelOpt
  projection mix. Both backends expand E2M1 pairs with
  per-16 E4M3 scales and a tensor scale for 139 projections, and E4M3 with a
  tensor scale for 99. Both round inputs to the corresponding activation
  formats. [The CPU engine](../src/decision.c) uses Apple Accelerate.
- [The C runner](../src/decision_metal.c) maps the packed checkpoint and
  reuses space for one expanded matrix. [Metal kernels](../src/decision.metal)
  perform embedding, normalization, quantization, projections, rotary encoding,
  bidirectional attention, SwiGLU and selected-code scoring. Matrix products
  use FP16 operands with FP32 accumulation, followed by tensor scaling.
  Reduction order and activation rounding can change probabilities. No
  bitwise agreement with the CPU or NVIDIA hardware is assumed.
- [Prompt construction and scoring](../src/decision_prompt.c) follow
  [SGLang's Decision encoder](https://github.com/sgl-project/sglang/blob/2e64d25d/python/sglang/srt/entrypoints/systemone/nemotron_decision.py)
  and the checkpoint's decision template. The native renderer escapes literal
  control tokens in user data. It does not execute arbitrary Jinja.

## Checks

`make decision-test` compares native prompt IDs with the checkpoint template
and Hugging Face tokenizer and checks label scoring. It needs Jinja2 and
tokenizers in `DECISION_PYTHON`. `make decision-read-test` exercises HTTP routing,
input rejection, both attention layouts and all three answer types using real
weights. Both use the CPU and default to the model folder above. Set
`DECISION_MODEL` in the environment to override the directory.

In an approved window after pausing consumers and draining the live server,
run `quench-build gpu --consumers-paused -- make decision-gpu-test`. This uses
the same HTTP cases on Metal, checks four values against CPU controls within
0.02 absolute error and logs GPU command time per read. It also exercises a
longer CLI read and checks that a missing library fails the request. Set
`QUENCH_PROFILE_DECISION=1` for those timings in the CLI or server. They
exclude model setup, tokenization and host-side scoring.
