# Automatic optimization policy

This is a design and a [CPU-only selection example](../tests/optimization_policy_test.c). The running engine still uses the [current tuning controls](tuning.md#controls).

Quench should choose a balanced configuration when a user opens a model with no tuning options. The default should minimize request time within a validated accuracy and memory envelope. Advanced users can choose another objective or pin individual settings.

## Starting point

At the start of this work, Qwen4 is the only family with saved hardware and model calibration. All families already register capabilities and server defaults. Other adapters select their own kernels and execution paths from the checkpoint, request and hardware. The calibration code measures Qwen4 kernels on the local GPU and can reuse saved model results. Some server opens also run a short prefill comparison. Deep draft trials are explicit. Failed calibration retains built-in choices. See [current tuning behavior](tuning.md) and the [adapter matrix](runtime.md#running-a-model).

The existing objectives are `auto`, `latency`, `throughput` and `memory`. `--explain` reports applied tuning, and `--no-autotune` skips calibration and profile use. Explicit settings such as chunk size, draft limits, named cache formats and context capacity retain their existing meaning. See [controls](tuning.md#controls) and the [fixed-token presets](fixed-token-generation.md#choosing-a-decoding-path).

## Shared resolution

Use the existing family registry as the entry point. Each family supplies compatible paths and baseline defaults. A shared resolver chooses among the paths at model open. Pass its effective options to the adapter and memory planner, and expose its decision to the generator, server and diagnostics. Keep eligibility and graph decisions in the owning adapter when they depend on its tensor layout or request state.

Apply precedence per setting.

1. Validate explicit overrides against available hardware, adapter capabilities and memory accounting. Honor valid overrides and surface conflicts clearly.
2. Treat the requested objective as the ranking rule for eligible paths. In `auto`, measure first ID plus decode time on representative workloads.
3. Apply qualified profile results where the inputs still match and no explicit override pins the setting.
4. Use qualified built-in selections with their published applicability.
5. Fall back to the existing compatible family default when evidence is missing, the profile is invalid or calibration fails.

Treat `accuracy` and `deterministic` as proposed objectives. Accuracy would choose the path closest to an adapter's documented reference. Deterministic would pin the relevant graph, precision and sampling choices and state the hardware and build scope of reproducibility. Switching within a request requires evidence that the participating paths preserve the same contract, including seeded output or sampling distribution as applicable. Explicit user settings and model capabilities still govern.

Extend `--explain` to show the effective objective, model and device, precision, context and chunk, draft and verifier, and selected backend. Label each decision by source, such as explicit, profile, built-in, or fallback. Give a reason for fallback and list the accuracy qualification scope when available. Display the selected configuration without running inference for diagnostics.

## Decision lifetime

Resolve the effective head, KV format, prefill precision and depth after applying any profile. Pass a single immutable decision to planning and graph construction. Derive the persisted prefix namespace from the effective verifier as well as the existing checkpoint and build identity. A cache created with matrix verification must not silently carry over to a row-verification session. Include the route in calibration records so a result measured with one verifier cannot select another.

Some inputs, including sampling and grammar constraints, arrive after model open. Plan the memory needed for the supported alternatives before accepting the request. If the engine cannot isolate graph and cache state by route, choose the compatible fallback for the whole session. Do not change process-wide environment variables to implement per-request choices. Never probe a new policy in the middle of a user request. A failed or stale profile must leave explicit settings intact.

## Adapter inventory

The candidates below identify where a family could use the common policy. Each requires qualification for the specific path and layout. They do not describe new defaults. See the [runtime adapter matrix](runtime.md#running-a-model).

| Family | Current path to inventory | Candidate for automatic selection |
| --- | --- | --- |
| Qwen4 | Embedded MTP, configured DFlash2, copy drafts, sparse attention and cached tuning | Joint draft, verifier and expert kernel presets with KV and sampling guards |
| Inkling-2 | Copies and DSpark, with a greedy acceptance-based pause | Draft width and pause policy with the installed compatible head |
| Nemotron-H | Recurrent state rollback, verified copies with BF16 KV, long-context attention | Prompt chunks and copy policy by state and context regime |
| Qwen3.5 | GatedDeltaNet, text copies with BF16 KV and checkpoint-specific LoopRes | Affine kernels, prefill and recurrent state handling by model and modality |
| Gemma 4 | Dense and MoE checkpoints, copies and multimodal input | Qualified decode and prefill kernels by weight layout and modality |
| Muse Glimmer 1.5 | Native optional DFlash2, long conversation cache and prefill options | Assistant policy and precision by request regime, with sampled tool replay |
| Mistral 5 NemoChonk | Grouped experts and verified copies with GDP state rollback | Expert and prompt tiles with rounding and rollback qualification |
| LFM3 | Short convolution and attention, image input and matching DFlash2 | Chunk and draft policy by quantization and modality |
| Qwen3 | Dense shared decoder with copied drafts | Shared projection, attention and prompt kernels |
| Llama 3 | Dense shared decoder with weight-alignment and rotary requirements | Shared kernels by weight layout and context regime |
| GLM-4.7-Flash | Shared decoder with latent attention and expert layers | Attention crossover, grouped experts and scratch bounds |

## Promotion and calibration

Store the qualification envelope with each candidate. Key it to the model revision or proven tensor layout, hardware and OS features, weight and KV formats, verifier, context range, request mode and relevant build or shader identity. The shipped default should be a deliberate decision. A small local benchmark can select among paths already qualified for that envelope, and invalidation should restore the built-in policy. Reuse the existing profile keys for Qwen4. Extend keys only when a new decision depends on an additional input. Calibrate with fixed inputs and a bounded startup budget. Run longer workloads through explicit deep calibration.

Test the proposed default and participating combinations against the shipping default and an appropriate reference. Compare exact tokens for greedy paths with an exact contract. For numerical or sampled paths, use the adapter's agreed error bounds and seeded or statistical tests. Include a hard prompt or memory corner, copy and tool workloads where relevant, and continuation, pause/resume and prefix reuse. Record first-ID time, decode throughput, full request time, setup cost and peak memory. Require repeatable improvements on the stated objective within the qualification envelope. A combination can qualify even when one of its parts is neutral on its own. See [benchmark acceptance](benchmarks.md).

Qwen4's existing `rows-mtp` option is the first candidate for promotion. It couples strict row verification, residual prediction and parallel expert down. On the tested 48 GiB M5 Max checkpoint it matched plain greedy IDs in all 32 final opt-in comparisons. The comparison with the production configuration measured +3.53% median decode across those pairs, including different texts, and +4.50% on pairs with identical outputs. Some copy and editing requests slowed. Keep the eligibility scoped to the measured contract, including batched depth-two MTP and BF16 KV. Adaptive depth had inconsistent throughput and changed seeded fallback behavior in the trial. See [the wider Qwen4 benchmark](experiments.md#qwen4-mtp-on-a-wider-workload-set).

Report both typical and total request cost. In the archived final comparison, the median paired request saving was 2.46%. Adding the 32 request times gave 49.008 seconds for the candidate versus 49.295 seconds for the original, a 0.58% saving. These totals include different outputs. For the 16 identical-output pairs the totals were 23.232 versus 23.542 seconds. Keep workload weights explicit and inspect regressions by task before changing a default. A median alone can hide an expensive long request.

## Small selection test

Run `make optimization-policy-test`. The test uses the real provider registry with constructed options. It opens no model and makes no GPU measurements. It checks that a Qwen4-only policy leaves every other family and unknown architectures on their existing paths. Its proposed decision for the balanced objective uses the following rules.

- Check the explicit verifier first. Keep compatible manual choices available outside the automatically qualified device set. Diagnose unknown values. A conflicting explicit `rows-mtp` request keeps the adapter fallback with an explanation.
- Without an override, require a qualified checkpoint and library on the measured 48 GiB M5 Max, macOS 27.3, an available embedded head, greedy unconstrained decoding, fast attention, BF16 prefill and KV, batched depth two, 32,768 draft IDs and copy gram eight. Otherwise keep the family policy. The test supplies a qualification bit in place of a real evidence lookup.
- Disabling calibration skips learned profiles. It need not disable built-in selections. Existing objectives other than auto keep their current policies until independently qualified.

The example tests selection only. The production decision still needs an evidence lookup, consistent planning and cache keys, request guards and integration tests. Confirm that kernel and model calibration use the resolved verifier, and that explicit chunk, KV, capacity and draft settings survive model switches.

## Rollout and tests

1. Unify selection and explanation for a narrow, already qualified path and retain its explicit override. Test input precedence, unknown capabilities, unsupported modes, missing and stale profiles, memory limits, and agreement between planner and runtime using synthetic inputs.
2. Register qualified defaults and shared kernels for additional families. Carry forward existing adapter defaults while that evidence is collected. Test the smallest representative checkpoint for any changed graph and the real target when the decision depends on its layout.
3. Add bounded calibration for each family as it gains several qualified implementations. Compare first-open cost and cached behavior, and keep exploratory benchmarks out of the ordinary request path.
4. Qualify accuracy and deterministic objectives with explicit contracts for each adapter. Add workload-aware switching one path at a time when it improves the objective without changing the promised output behavior.
