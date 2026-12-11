# ACE Flash CPU components

These modules are not yet wired into an inference CLI or server route. They can
be built and exercised without GPU work, mapped weights, or a running server.

```sh
export PYTHON_JIT=0
export ACE_REF="$HOME/Worktrees/ace-music-ref"  # upstream commit 7a470387
make -j5 ace-test ACE_PYTHON="$HOME/.local/share/omlx-python315/0.8.5/bin/python"
make ace-manifest ACE_MODEL="$HOME/models/ACE-Music-V1-Flash"
```

`ace-test` uses NumPy, PyYAML and Hugging Face `tokenizers` as test oracles only.
`ace-manifest` needs only the C toolchain and Jansson. It checks the pinned
`ACE-Music/ACE-Music-V1-Flash@cbb0eeb497e34a60f384457fe0ba91754ed1bcf6`
Apple-silicon layout. It opens the six `config.json` files and each of the five
safetensors, reads just the 8-byte length and declared JSON header from the
latter, and uses file size to check exact shape byte counts, non-overlapping
contiguous ranges and full coverage. It does not check payload contents,
checksums or a canonical tensor serialization order. Architecture details
not stored in configs (e.g. the 16 refiner slots and the decoder block layout)
come from the pinned export. The negative tests use a sparse header-only copy.

## Flow integration boundary

`flow.h` works on caller-owned buffers and a caller-supplied velocity function.
With no backend hooks the solver operates on fp32 arrays; the update and
weighted history operations can instead accept opaque backend handles. Use
`qf_times` for the fp32 shifted schedule (`t = shift*u/(1+(shift-1)*u)` over
uniform descending `u`). Different linspace backends can round intermediate
nodes differently; pass a captured grid to `qf_solve` for exact node replay.
AB3 takes one more forward than its interval count (e.g. 15 intervals give 16
forwards). It uses upstream MLX's single-state subtractive update, midpoint
startup, AB2, then AB3 with the newest velocity first. The PyTorch pair-state
implementation is algebraically equivalent, not necessarily bit-identical.

`qf_cfg` and `qf_apg` are fp32 reference routines; they do not emulate the
BF16 rounding of ACE's model predictions or APG's momentum buffer. APG reduces
across positions per channel; pass a 0/1 row mask. Use the conditional velocity
alone (with the valid mask) outside the half-open guidance interval or with
scale 1. The midpoint sees the momentum from the first full prediction but
must not commit its own APG delta. Locked-frame interpolation, attention masks
and overlap blending belong to the caller, not the generic solver.

### Noise and parity

ACE reuses the song's seed for each window. MLX seeds `mx.random.key(seed)`,
then draws fp32 normals for `(768,128)` in streaming mode. Whole-song mode draws
`(frames,128)` for the song's own rows, with the odd padding row initialized to
silence. Upstream PyTorch's `dit_noise.py` mirrors MLX 0.32.5's Threefry2x32-20
split counters keyed by the seed's high/low words, then converts rounded fp32
uniforms to normal samples with `sqrt(2) * erfinv`. Shape changes change the
split counter and can change the noise in shared rows. Upstream MLX also accepts
injected noise, zero-padding a short streaming tensor to the 768-row shape.

`qf_noise_normal` instead uses SplitMix64 and Box–Muller. It is reproducible for
the same seed and math library, independent of MLX/PyTorch; the transcendental
rounding is not guaranteed across platforms. For reference parity, capture
upstream noise on the CPU and supply it through `qf_noise_read`: exactly the
caller-selected number of contiguous little-endian IEEE float32 values, no
container/header (e.g. `np.asarray(noise, dtype="<f4").tofile(path)`). This
aligns the initial noise only, not the rest of an end-to-end model trajectory.

## ACE contract and windows

`ace_contract.h` implements the pinned prompt serialization (including Python
Unicode trimming and 4096-code-point clipping), full contiguous music-token
validation, token stops/ABC text boundary, stage output masks, draft caps, and
duration budgets. Its automatic budget takes an already parsed finite number in
checkpoint duration units. **Deferred:** parsing or replacing a CoT YAML
`duration` field. Correct replacement needs YAML node spans (quoted keys,
inline mappings, block scalars, aliases and duplicate detection), not line
substitution. A future pipeline must parse/rewrite the plan before handing it
to the music stage; this layer does not silently rewrite it.

`ace_timeline.h` schedules the fixed 768-frame first window and subsequent
256-frame overlap / 512 new frames. It also supports upstream's low-latency
256-frame first window and retakes. At EOS it can emit a final partial window;
if EOS lands exactly on an already accepted window, the caller flushes its
pending PCM rather than rendering it again. The stable boundary is a PCM
ceiling (1,920 samples/frame); the codec may supply up to 480 fewer samples.
The module calculates window coordinates only, not the acoustic crossfade or
storage of pending PCM.

The shared tokenizer recognizes the two pinned NFC + ByteLevel pre-tokenizer
variants (LM: letters; DiT: letters and marks), normalizing ordinary spans on
macOS with Core Foundation after identifying added tokens. The CPU differential
checks both against their checkpoint `tokenizer.json`, including all 32,768
music tokens on the LM path. It does not enable ACE chat routing or execute
real-checkpoint inference.
