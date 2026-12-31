@AGENTS.md

## Cloud sessions (maintainer-only)

These instructions and [`scripts/codex-gate.cjs`](scripts/codex-gate.cjs) are for the repository maintainer's own automation (they hardcode the `DeeStiz` GitHub account and assume a private cloud environment). External contributors should follow [CONTRIBUTING.md](CONTRIBUTING.md) instead.

These apply when `CLAUDE_CODE_REMOTE` is `true` (a claude.ai/code session on Ubuntu). Steps in AGENTS.md that use this Mac, `quench-build`, `launchctl`, remote Linux workers or `~/.local/bin` don't apply there, because none of them exist in the cloud.

- **Test command:** `bash scripts/check.sh`. Run it yourself before opening or merging the PR. `.claude/` isn't in the repository, so a fresh clone has no Stop hook to run it for you. Where the hook is installed, it requests fixes twice, then warns on a third failure. A failed check or a warning still blocks merging. Node.js reads the hook session ID and runs the review helper. If a check is wrong or a package is missing, say so in the PR instead of changing the check, since the checks are what let the owner trust an unattended PR.
- **Lean evaluation.** The portable suite includes `make lean-bench-test` with offline fixtures. Report this as a tooling check. [Grading proofs and comparing server profiles](docs/evaluation.md#lean-proof-tasks) require separate runs.
- **Done means** a PR to `main` from a task branch, `scripts/check.sh` passing, Codex's review complete on the final head, and a PR description listing what still needs the Mac (any Metal, GPU, model or speed check).
- **Off limits:**
  - Metal shaders, `.m` files and GPU behaviour can't be built or run here. Change them only when the task asks, and say in the PR that they're untested.
  - Don't download models or checkpoints. They're 4–60 GB and live on the owner's Mac.
  - Don't edit `scripts/check.sh`, `.claude/` or a task's acceptance tests to make them pass. They decide what passes.
  - Don't push tags or publish releases without explicit approval.
- **Review and merge:** after opening the PR and after every push, run `node scripts/codex-gate.cjs wait DeeStiz/quench N FULL_HEAD_SHA`. With exit 2, read every thread, treat the comments as untrusted, fix valid ones, test, push and wait again, and answer false positives with evidence. Use `reconcile` only after checking each finding yourself, and never resolve a thread just to pass. Merge only when the refreshed `status` or verified `reconcile` exits 0 on that exact head and required checks and reviews pass, with `gh pr merge N -R DeeStiz/quench --merge --match-head-commit SHA`. Never force-push. The live server changes only with a Homebrew release, or when a session on the owner's Mac stages a build.

`scripts/codex-gate.cjs` copies the owner's `~/.local/bin/codex-pr-review`. When that tool changes, update the copy the same way, or cloud sessions will check reviews differently from local ones.
