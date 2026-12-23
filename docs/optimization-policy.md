# Automatic optimization policy

The generator and server apply a common policy at model open. With no tuning flags, Quench keeps each adapter’s qualified defaults and uses the [Qwen4 selection below](#automatic-qwen4-selection) when the checkpoint, settings and hardware match. Use [tuning controls](tuning.md#controls) to pin individual choices.

## Starting point

Qwen4 is the only family with saved hardware and model calibration. All families already register capabilities and server defaults. Other adapters select their own kernels and execution paths from the checkpoint, request and hardware. The calibration code measures Qwen4 kernels on the local GPU and can reuse saved model results. Some server opens also run a short prefill comparison. Deep draft trials are explicit. Failed calibration retains built-in choices. See [current tuning behavior](tuning.md) and the [adapter matrix](runtime.md#running-a-model).

The existing objectives are `auto`, `latency`, `throughput` and `memory`. `--explain` reports applied tuning, and `--no-autotune` skips calibration and profile use. Explicit settings such as chunk size, draft limits, named cache formats and context capacity retain their existing meaning. See [controls](tuning.md#controls) and the [fixed-token presets](fixed-token-generation.md#choosing-a-decoding-path).

## Design goals for shared resolution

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

### Defaults already in use

Several adapters already select measured paths automatically. Keep the existing eligibility checks when routing these choices through a shared policy.

| Family | Automatic choice and scope |
| --- | --- |
| Qwen3.5 | Matrix-unit prefill from Apple GPU family 10, with the row kernels available as the exact reference. The accuracy study covered 34 prompt cases and 1,024 forced steps. See the [prefill results](experiments.md#december-21-2026-qwen35-matrix-unit-prefill). |
| Nemotron-H, Qwen3.5 and NemoChonk | Eligible BF16 text paths use verified copied drafts. The recurrent adapters restore their accepted state, and the trial matched plain greedy IDs and seeded samples. NemoChonk has a separate [long-context copy investigation](experiments.md#december-22-2026-nemochonk-copies-a-ledger-wrongly). See the [hybrid copy results](experiments.md#december-19-2026-copied-drafts-on-the-hybrid-recurrent-adapters). |
| Gemma 4 | Shape-specific decode kernels already cover the qualified dense checkpoints. The MoE checkpoints have their own eligibility, and the larger dense rollout used an explicit exception to the accuracy criteria. See the [decode experiment](experiments.md#december-22-2026-gemma-4-decode-kernels) and [E2B and E4B results](experiments.md#december-23-2026-gemma-4-e2b-and-e4b). |
| Muse Glimmer 1.5 | Wide verification already applies when a compatible DFlash2 assistant is configured. A lower verification cap remains available for plain greedy parity. See the [width measurements](experiments.md#december-22-2026-wider-verification-for-muse-glimmer). |
| Qwen3 and Llama 3 | The measured 4-bit dense shapes already select shared inverse RMS and fused KV writes on M5 Max with macOS 27.3. The evidence is stronger for Llama. See the [paired shared-kernel measurements](experiments.md#december-23-2026-shared-projection-and-cache-experiments). |
| GLM-4.7-Flash | Long latent-attention prefill chunks already expand keys and values per head. The 4,096-token trial improved first-token time from 1.876 to 0.967 seconds. Short chunks retain the latent route. See the [prefill measurements](experiments.md#december-23-2026-faster-glm-prompts). |

Keep precision-changing routes explicit in this rollout. On Muse Glimmer's packed INT4 checkpoint, INT8 prefill reduced first-token time from 12.96 to 8.74 seconds for 8,192 IDs. It also changed 13 of 1,280 top choices and raised mean negative log likelihood by 0.45%, within the study's 1% limit. Its four coding tasks support a scoped option and leave limited evidence for a default across workloads. Keep DFlash2 checkpoint selection explicit for Glimmer and LFM3, where draft compatibility depends on the installed target and assistant. See the [INT8 quality and speed checks](int8-prefill.md#quality) and the [LFM3 draft experiment](experiments.md#december-22-2026-lfm3-vl-and-its-dflash2-draft).

## Promotion and calibration

Store the qualification envelope with each candidate. Key it to the model revision or proven tensor layout, hardware and OS features, weight and KV formats, verifier, context range, request mode and relevant build or shader identity. The shipped default should be a deliberate decision. A small local benchmark can select among paths already qualified for that envelope, and invalidation should restore the built-in policy. Reuse the existing profile keys for Qwen4. Extend keys only when a new decision depends on an additional input. Calibrate with fixed inputs and a bounded startup budget. Run longer workloads through explicit deep calibration.

Test the proposed default and participating combinations against the shipping default and an appropriate reference. Compare exact tokens for greedy paths with an exact contract. For numerical or sampled paths, use the adapter's agreed error bounds and seeded or statistical tests. Include a hard prompt or memory corner, copy and tool workloads where relevant, and continuation, pause/resume and prefix reuse. Record first-ID time, decode throughput, full request time, setup cost and peak memory. Require repeatable improvements on the stated objective within the qualification envelope. A combination can qualify even when one of its parts is neutral on its own. See [benchmark acceptance](benchmarks.md).

Qwen4's existing `rows-mtp` option is the first new automatic choice. It couples strict row verification, residual prediction and parallel expert down. On the tested 48 GiB M5 Max checkpoint it matched plain greedy IDs in all 32 final opt-in comparisons. The comparison with the production configuration measured +3.53% median decode across those pairs, including different texts, and +4.50% on pairs with identical outputs. Some copy and editing requests slowed. Keep the eligibility scoped to the measured contract, including batched depth-two MTP and BF16 KV. Adaptive depth had inconsistent throughput and changed seeded fallback behavior in the trial. See [the wider Qwen4 benchmark](experiments.md#qwen4-mtp-on-a-wider-workload-set).

Report both typical and total request cost. In the archived final comparison, the median paired request saving was 2.46%. Adding the 32 request times gave 49.008 seconds for the candidate versus 49.295 seconds for the original, a 0.58% saving. These totals include different outputs. For the 16 identical-output pairs the totals were 23.232 versus 23.542 seconds. Keep workload weights explicit and inspect regressions by task before changing a default. A median alone can hide an expensive long request.

## Automatic Qwen4 selection

The planner and engine use the [same resolver](../src/optimization_runtime.h). The engine resolves the optional head and applies one verification route for the session. The automatic rows-mtp route requires all of the following.

- A measured Apple M5 Max, family 10, 48 GiB, macOS 27.3 and Metal 4.
- The stock stages.metallib beside the executable and matching SHA-256 digests of config.json and model.safetensors.index.json for Qwen4-35B-A3B-abliterated-oQ4-mtp. This checks metadata only. A repack with unchanged metadata can also match.
- The auto objective, fast attention, BF16 KV, default or BF16 prefill, batched embedded MTP at depth two, 32,768 draft IDs, copy gram eight and the standard seven-token copy limit.

The decision stays fixed across requests. GPU sampling skips residual correction. The greedy benchmark does not establish equality across sampled or constrained requests. DFlash2, headless exports, other objectives and unmatched configurations retain hardware selection. Masked attention uses rows. Use QUENCH_QWEN4_VERIFY=matrix or rows to pin the verifier, or rows-mtp to request the combination on compatible paths. Unknown or incompatible values fall back to hardware selection. Use --explain to see the decision at open.

Disk prefixes include the effective verifier. Model calibration keys include the policy version and override. Disabling calibration leaves built-in choices enabled. Run `make optimization-policy-test` for [CPU selection checks](../tests/optimization_policy_test.c) across the registry.

## Rollout and tests

1. Unify selection and explanation for a narrow, already qualified path and retain its explicit override. Test input precedence, unknown capabilities, unsupported modes, missing and stale profiles, memory limits, and agreement between planner and runtime using synthetic inputs.
2. Register qualified defaults and shared kernels for additional families. Carry forward existing adapter defaults while that evidence is collected. Test the smallest representative checkpoint for any changed graph and the real target when the decision depends on its layout.
3. Add bounded calibration for each family as it gains several qualified implementations. Compare first-open cost and cached behavior, and keep exploratory benchmarks out of the ordinary request path.
4. Qualify accuracy and deterministic objectives with explicit contracts for each adapter. Add workload-aware switching one path at a time when it improves the objective without changing the promised output behavior.
