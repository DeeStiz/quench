# Quench Tools Index

Helper scripts, benchmarks, converters, and offline study harnesses. None of these files are imported on the runtime C/Metal inference path (`AGENTS.md`).

## Task evaluation

Use the [evaluation guide](../docs/evaluation.md) for commands, prerequisites and
grading rules. Only generation uses the GPU in the Lean workflow.

| Tools | Purpose |
| --- | --- |
| `reasoning_bench.py`, `eval_tasks.py`, `reasoning_compare.py` | Run and compare the [71-task suite and three agent workflows](../docs/evaluation.md#suites). Check the fixtures with `make reasoning-bench-test`. |
| [`lean_tasks.json`](lean_tasks.json), [`lean_corpus.py`](lean_corpus.py) | Pin the 100 Lean tasks and prepare the local corpus from their source ranges. |
| [`lean_check.py`](lean_check.py) | Validate references and broken proofs, then check generated tactics in the OS sandbox. |
| [`lean_bench.py`](lean_bench.py) | Record requests, grade replies and retry misses with feedback. Omit request effort and budget when [testing server defaults](../docs/evaluation.md#compare-launch-profiles). |
| [`lean_grade.py`](lean_grade.py), [`lean_compare.py`](lean_compare.py) | Share identical checks across recordings and compare paired runs with declared setting changes. Check the workflow offline with `make lean-bench-test`. |

## Benchmarks and profiling

For GPU work, follow the [exclusive window procedure](../AGENTS.md). Reading
reports and comparing recorded results can run offline.

- `bench_engine.py`, `bench_fairness.py` — End-to-end generation & fair A/B comparison harnesses against oMLX/MLX.
- `coding_bench.py` — Four fixed coding requests on the chat models of a running server.
- `mlx_lm_compare.py` — First-token time, plain and copied-draft decoding and Metal memory of one or more MLX files, against mlx-lm and other Quench builds.
- `bench_kernels.py`, `bench_layers.py`, `bench_matvec.py`, `bench_stages.py`, `bench_prefill_chunks.py` — Microbenchmarks for individual Metal kernels, transformer layers, matvecs, and prefill chunk sizes.
- `bench_prefill.py` — First-token time of long prompts with two `--prefill` choices, in alternating fresh processes (`make bench-prefill-test`).
- `glimmer_replay.py`, `logit_score.py` — A recorded OpenCode session through the engine, and what a precision change did to its scores (`make logit-score-test`).
- `glimmer_compare.py` — Muse Glimmer comparison report helper (`make muse-glimmer-compare-test`).
- `command_times.m`, `memory_probe.py`, `request_timeline.py`, `measure_tool.py`, `benchmark_history.py` — Command-buffer timing interposer, memory footprint probes, and latency timeline tools.

## Checkpoint Conversion, Verification & Reference Oracles
- `older_gpu_kernels.py` — Compiles the stage shaders for the GPUs of M1 to M4 with Apple's offline compiler, and lists the kernels that use tensor operations (`make older-gpu-test`).
- `check_accuracy.py`, `pin_check.py`, `capture_inputs.py` — Reference output comparison and revision pinning (`make accuracy-test`).
- [`tests/reference/reference_generate.py`](../tests/reference/reference_generate.py) runs the Qwen4 Python reference used for parity checks.
- `nemochonk_convert.py`, `nemochonk_alloc_*.json`, `nemochonk_chat_calibration.json` — Mistral 5 NemoChonk checkpoint quantizer/converter (`make nemochonk-convert-test`).
- `nemochonk_mlx_cut.py` — writes NemoChonk's first blocks in the oQ4e MLX layout and compares the engine with the FP32 oracle on them ([checks](../docs/nemochonk.md#checks-of-the-mlx-layout)).
- `nemochonk_reference.py`, `nemochonk_*_fixture.py`, `nemochonk_quant_study.py`, `nemochonk_expert_layout.{m,metal,py,sh}`, `nemochonk_tap_bisect.py` — NemoChonk PyTorch reference oracle, block fixture generators, and quantization/layout studies (`mk/nemochonk_*.mk`).

## Non-LLM Media & Voice Packers
- `klein_pack.py`, `media_pack.py`, `ltx_mlx_pack.c` — Weight packers for FLUX.2 Klein image generation and LTX-2.5 video.
- `fish_pack.py` — Voice/TTS checkpoint asset packer.

## Docs
- `docs_tables.py` — Writes the model-family and speed tables of the README, `AGENTS.md` and `docs/runtime.md` from `src/model_family.c` and `docs/data/` (`make docs-tables-test`).
