# Quench working guide

Start with [README.md](README.md) and [current implementation and performance](docs/current-status.md). For commands and correctness coverage use [fixed-token generation](docs/fixed-token-generation.md); consult [benchmark acceptance](docs/benchmarks.md) and the specific linked experiment before changing or measuring a path. Earlier stage-gate reports preserve historical decisions and do not supersede current status.

Write engine code in C, Objective-C (only where Apple frameworks need bridging) or Metal. The engine is everything on the inference path: graph building, the decode and MTP loops, PLE row reads, kernel selection and submission. Python is allowed only for tests and tooling outside the engine that cannot affect its performance, such as test harnesses, pinned-oMLX parity checks, benchmark drivers and analysis. Don't add engine logic to the Python runner; it is being replaced by a native one.

The current Qwen4 runner is a Python-orchestrated, fixed-token greedy engineering path using Metal and a C checkpoint inspector, not a production server. Single-row verification is the default; batched verification and the draft vocabulary limit are opt-in. Preserve complete token and state correctness, including rollback and token-plus-history PLE lookup. Do not generalize parity or speed claims beyond the measured configuration.

For benchmarks, pin the model and reference revisions, inputs, generation and prefill settings; alternate comparable fresh processes and check complete output IDs. Record timing boundaries, memory accounting, thermal state and swap. Avoid disrupting the user's existing local inference service; follow the inherited local-inference isolation and restoration instructions. Keep model data and bulky generated traces out of commits.

Use the inherited Python 3.15 JIT preflight and Git worktree/PR workflow. This repository is private; public release and deployment require separate authorization.
