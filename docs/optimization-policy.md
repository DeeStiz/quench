# Automatic optimization policy

Quench resolves a plan at model open. The [operation registry](../src/optimization_registry.h) describes the choices each adapter can run. Hardware checks, model layout and explicit settings narrow those choices. The server can compare eligible combinations locally. The generator can reuse matching results without starting a search.

[`quench optimize`](commands.md#plan-for-a-workload) chooses a launch command
before the server starts. Its [reasoning profiles](commands.md#reasoning-defaults)
change the default prompt or reasoning target. The calibration described
here compares execution settings at model open.

## Controls and scope

- Use `--explain` to see the selection. `--no-autotune` skips measurements and profiles while retaining built-in choices. The local search runs only under the default `--optimize auto` objective. See [tuning controls](tuning.md#controls).
- Explicit `--chunk` pins the prefill chunk for all families, including alternate models. Explicit draft options keep their existing meaning. The search never changes KV format, prefill precision, sampling parameters or context capacity.
- For each family in the [registry](../src/optimization_registry.h), the tuner can compare an unpinned prefill chunk of 1,024–2,048 rows with half its size. The scalar path has a separate four-row comparison below. Nemotron-H, Qwen3.5 and NemoChonk can also try disabling verified copies on BF16 KV, both alone and with the smaller chunk. Qwen4 can compare row verification and corrected batched MTP at both chunk sizes. The corrected route couples residual prediction and parallel routed expert down. Neither component is offered alone by this graph.
- DFlash2, custom shader libraries and simulated devices skip the new search. Existing adapter-specific controls and Qwen4 kernel, prefill and deep tuning still apply. The memory planner uses the requested or default chunk and draft settings before calibration. A local winner can reduce a chunk or remove copies. Planning does not subtract those potential savings in advance.

## Local calibration

On an eligible cache miss the server runs the sibling generator with fixed in-vocabulary IDs before opening the model. The [probe](../src/optimization_probe.m) budgets up to 30 seconds for the new comparison, with up to eight seconds per process. Where [Metal qualification](hardware.md#check-metal-kernels) put a kernel for wide chunks on the scalar path, it compares an unpinned chunk with four rows instead. This uses a 512-token prompt, a four-row plain reference and up to 100 seconds with a 30-second limit per child. A winning four-row Qwen4 plan also sets the long chunk. On matrix kernels the default chunk stays, because it [read long prompts two to three times as fast as four rows](experiments.md#four-rows-against-wide-chunks).

For Qwen4 on matrix kernels the server also measures where wide chunks start to win. It reads 64 and 512 tokens with four rows and with the default chunk, takes the length where the two lines cross, and keeps it for the next start. Whenever fewer prompt tokens than that are left to read, in a short prompt, a new turn or the end of a long prompt, they go four rows at a time. The crossing can lie past 512 tokens. The limit is at most 1,024 and never above the chunk, so a full chunk is never split. None is used if the replies to the 512-token prompt differ or time runs out (100 seconds, 30 per process). [Results](experiments.md#short-prompts-on-matrix-kernels). Muse Glimmer checks at most five rows at a time, the pending token included, when a wide kernel is on the scalar path, unless `--dflash-max-rows` or `--no-autotune` is given. This also keeps copied drafts to four tokens. On matrix kernels it checks up to 16, as on an M5, since [an M1 Max](experiments.md#glimmers-new-attention-on-an-m1-max) replied 39% faster that way. Up to 0.3.5 the limit applied there too.

Explicit chunk settings skip the prompt comparisons, but not the Glimmer limit. This cost is separate from existing Qwen4 calibration. A failed comparison leaves the built-in or previously tuned settings in place. The server attempts a given search at most once per process. If the search runs out of time, for example because loading the model alone takes longer than its limit, the next start tries once more, and later ones keep the current settings until an update.

Each round compares 40 greedy output IDs with plain decoding. The second round reverses candidate order (keeping four rows first where they are compared) and appends 16 reference IDs to the prompt. It prefills this history from scratch. Each candidate must match every output ID in both rounds and exercise the changed path. A combination can win when its components lose individually. With an exact baseline the winner must save at least 3% of first-ID plus decode time in **both** rounds. A candidate must also stay within 5% of the exact baseline for summed first-ID time, summed decode time and the larger of reported Metal allocation and peak process bytes per round. Only a switch to four rows with plain decoding and the same verifier can omit the separate decode limit. Decode still counts toward total time. Copy drafting, MTP and other speculative paths retain the separate decode limit even when only the prompt chunk changes. [Verification buffers](memory-planning.md) can hold a wider block than the prompt chunk. Profile identity includes all three shader libraries and the selected operation mask. If the baseline differs from plain decoding, prefer the fastest eligible exact match. The comparison excludes process startup. Missing references or serious thermal pressure block a new profile. The four-row comparison can retain another exact, exercised two-round plan if a trial fails. Missing trials have no score.

If a shorter prompt would change the chunk for all lengths, Quench checks a 2,048-token prompt within the same time budget. It skips this when the new plan read both shorter prompts at least twice as fast, more than [wide chunks gain](experiments.md#four-rows-against-wide-chunks) from the longer prompt. It compares all 40 IDs against a fresh plain reference and applies the same speed and memory limits against the incumbent. A measured loss lets another qualifying combination compete. An incomplete check leaves the current plan in place. If it ran out of time or the context is too short for it, that result is saved, so the next start does not repeat the search. Qwen4 adjustments confined to short prompts skip this step. A baseline that returned wrong IDs or exhausted a full child timeout can be replaced by an exercised exact match without another length or a speed comparison against that baseline.

Older plan profiles are invalidated. Profiles under `~/.quench/tuning/*.plans.json` contain numeric evidence. Quench rechecks eligibility and [scores the measurements](../src/optimization_score.h) on reuse. The key covers device and OS, generator and shader library, file metadata for the checkpoint, runtime settings, tuning inputs and available combinations. A hardware, model or build change can therefore invalidate timings without excluding the new configuration from consideration.

These local checks establish parity on their fixtures only. They do not certify task accuracy, sampled output, grammar constraints, long contexts or parked state. Those require separate [acceptance tests](benchmarks.md) before changing an adapter's correctness contract. The selected plan stays fixed for the engine session.

## Adapter inventory

The candidates below identify where a family could use the common policy. Each requires qualification for the specific path and layout. They do not describe new defaults. See the [runtime adapter matrix](runtime.md#running-a-model).

| Family | Current path to inventory | Candidate for automatic selection |
| --- | --- | --- |
| Qwen4 | Embedded MTP, configured DFlash2, copy drafts, sparse attention and cached tuning | Joint draft, verifier and expert kernel presets with KV and sampling guards |
| Inkling-2 | Copies and DSpark, with a greedy acceptance-based pause | Draft width and pause policy with the installed compatible head |
| Nemotron-H | Recurrent state rollback, verified copies with BF16 KV, long-context attention | Prompt chunks and copy policy by state and context regime |
| Qwen3.5 | GatedDeltaNet, text copies with BF16 KV, DFlash2 on Qwen3.8 27B and checkpoint-specific LoopRes | Affine kernels, prefill and recurrent state handling by model and modality |
| Gemma 4 | Dense and MoE checkpoints, copies, [draft models](google-models.md#draft-model) and multimodal input | Qualified decode and prefill kernels by weight layout and modality |
| Muse Glimmer 1.5 | Native optional DFlash2, long conversation cache and prefill options | Assistant policy and precision by request regime, with sampled tool replay |
| Mistral 5 NemoChonk | Grouped experts, optional MTP and verified copies with GDP state rollback | Expert and prompt tiles with rounding and rollback qualification |
| LFM3 | Short convolution and attention, image input and matching DFlash2 | Chunk and draft policy by quantization and modality |
| Qwen3 | Dense and MoE shared decoder with copied drafts | Shared projection, attention and prompt kernels |
| Llama 3 | Dense shared decoder with weight-alignment and rotary requirements | Shared kernels by weight layout and context regime |
| GLM-4.7-Flash | Shared decoder with latent attention and expert layers | Attention crossover, grouped experts and scratch bounds |
| GPT-OSS | Shared decoder with MXFP4 experts, attention sinks and sliding windows | Chunk size, MXFP4 expert batching and SSD paging |
| Mistral Small 4 | Shared decoder with 256-latent MLA and 128 softmax experts | Chunk size, latent prefill and SSD paging |
| Qwen4-Exp | 4-stream hyper-connections, 16-head PLE, QSA sparse attention and 512 experts | Chunk size, sparse selection and SSD paging |
| [Dory2.0](dory2.md) | Looped blocks with separate KV state and copied drafts | Prefill chunk size |

### Defaults already in use

Several adapters already select measured paths automatically. Keep the existing eligibility checks when routing these choices through a shared policy.

| Family | Automatic choice and scope |
| --- | --- |
| Qwen3.5 | Matrix-unit prefill from Apple GPU family 10, with the row kernels available as the exact reference. The accuracy study covered 34 prompt cases and 1,024 forced steps. See the [prefill results](experiments.md#december-21-2026-qwen35-matrix-unit-prefill). |
| Nemotron-H, Qwen3.5 and NemoChonk | Eligible BF16 text paths use verified copied drafts. The recurrent adapters restore their accepted state, and the trial matched plain greedy IDs and seeded samples. NemoChonk has a separate [long-context copy investigation](experiments.md#december-22-2026-nemochonk-copies-a-ledger-wrongly). See the [hybrid copy results](experiments.md#december-19-2026-copied-drafts-on-the-hybrid-recurrent-adapters). |
| Gemma 4 | Shape-specific fused decode kernels (`src/gemma4_step.c`) cover 3, 4, 5, 6 and 8-bit dense checkpoints and 26B-A4B MoE (`hidden <= 4096`), with the larger dense rollout using an explicit exception to the accuracy criteria. See the [decode experiment](experiments.md#december-22-2026-gemma-4-decode-kernels), [E2B and E4B results](experiments.md#december-23-2026-gemma-4-e2b-and-e4b) and [MoE fused decode](experiments.md#mlxgguf-formats-gemma-4-moe-fused-decode-qwen38-dflash2-nax-verify-and-parallel-gguf-load). |
| Muse Glimmer 1.5 | Wide verification already applies when a compatible DFlash2 assistant is configured. A lower verification cap remains available for plain greedy parity. See the [width measurements](experiments.md#december-22-2026-wider-verification-for-muse-glimmer). |
| Qwen3 and Llama 3 | The measured 4-bit dense shapes already select shared inverse RMS and fused KV writes on M5 Max with macOS 27.3. The evidence is stronger for Llama. See the [paired shared-kernel measurements](experiments.md#december-23-2026-shared-projection-and-cache-experiments). |
| GLM-4.7-Flash | Long latent-attention prefill chunks already expand keys and values per head. The 4,096-token trial improved first-token time from 1.876 to 0.967 seconds. Short chunks retain the latent route. See the [prefill measurements](experiments.md#december-23-2026-faster-glm-prompts). |

Keep precision-changing routes explicit in this rollout. On Muse Glimmer's packed INT4 checkpoint (and opt-in on MLX group-64 4/8-bit files), INT8 prefill reduced first-token time from 12.96 to 8.74 seconds for 8,192 IDs on INT4. It also changed 13 of 1,280 top choices and raised mean negative log likelihood by 0.45%, within the study's 1% limit. Its four coding tasks support a scoped option and leave limited evidence for a default across workloads. Keep DFlash2 checkpoint selection explicit for Glimmer and LFM3, where draft compatibility depends on the installed target and assistant. See the [INT8 quality and speed checks](int8-prefill.md#quality) and the [LFM3 draft experiment](experiments.md#december-22-2026-lfm3-vl-and-its-dflash2-draft).

## Promotion and calibration

For an example of why the unit of measurement matters, see the
[attention trials](performance-trials.md#compressed-attention).
A faster reduction in isolation gives no estimate of the time saved
per reply. The trials left device selection unchanged.

Store the qualification envelope with each candidate. Key it to the model revision or proven tensor layout, hardware and OS features, weight and KV formats, verifier, context range, request mode and relevant build or shader identity. The shipped default should be a deliberate decision. A small local benchmark can select among paths already qualified for that envelope, and invalidation should restore the built-in policy. Reuse the existing profile keys for Qwen4. Extend keys only when a new decision depends on an additional input. Calibrate with fixed inputs and a bounded startup budget. Run longer workloads through explicit deep calibration.

Test the proposed default and participating combinations against the shipping default and an appropriate reference. Compare exact tokens for greedy paths with an exact contract. For numerical or sampled paths, use the adapter's agreed error bounds and seeded or statistical tests. Include a hard prompt or memory corner, copy and tool workloads where relevant, and continuation, pause/resume and prefix reuse. Record first-ID time, decode throughput, full request time, setup cost and peak memory. Require repeatable improvements on the stated objective within the qualification envelope. A combination can qualify even when one of its parts is neutral on its own. See [benchmark acceptance](benchmarks.md).

Qwen4's existing `rows-mtp` option is the first new automatic choice. It couples strict row verification, residual prediction and parallel expert down. On the tested 48 GiB M5 Max checkpoint it matched plain greedy IDs in all 32 final opt-in comparisons. The comparison with the production configuration measured +3.53% median decode across those pairs, including different texts, and +4.50% on pairs with identical outputs. Some copy and editing requests slowed. Keep the eligibility scoped to the measured contract, including batched depth-two MTP and BF16 KV. Adaptive depth had inconsistent throughput and changed seeded fallback behavior in the trial. See [the wider Qwen4 benchmark](experiments.md#qwen4-mtp-on-a-wider-workload-set).

Report both typical and total request cost. In the archived final comparison, the median paired request saving was 2.46%. Adding the 32 request times gave 49.008 seconds for the candidate versus 49.295 seconds for the original, a 0.58% saving. These totals include different outputs. For the 16 identical-output pairs the totals were 23.232 versus 23.542 seconds. Keep workload weights explicit and inspect regressions by task before changing a default. A median alone can hide an expensive long request.

## Automatic Qwen4 selection

The [runtime and planner](../src/optimization_runtime.h) use the same capability and layout checks. The built-in `rows-mtp` route requires a measured, supported Metal 4 GPU with the engine's threadgroup capacity in the tuned hardware class (Apple GPU family 10 or newer). Earlier compatible Apple GPUs can qualify it through local measurement. The engine still checks its deployment target and available memory. Eligibility does not depend on a GPU name, installed RAM size, OS point release or checkpoint hash.

The stock shader path requires a compatible Qwen4 configuration, an embedded head and the expected routed down tensor types and shapes in the trunk and head. See the [structural checks](../src/optimization_identity.h). The validated preset uses fast attention, BF16 KV, default or BF16 prefill, batched depth two, 32,768 draft IDs, copy gram eight and the standard seven-token copy limit. These settings describe the qualified combination.

Set `QUENCH_QWEN4_VERIFY=rows`, `matrix` or `rows-mtp` to pin a compatible verifier. Masked attention uses rows. Unknown or incompatible choices fall back to hardware selection. Disk prefixes include the effective verifier. GPU sampling skips residual correction. A greedy result can differ from matrix verification because of rounding. See [Qwen4 verification](qwen4.md#checking-seven-or-eight-tokens).

Run `make optimization-policy-test` for CPU-only capability, override and combination checks and `make tuning-test` for native profile and child-output validation without inference.
