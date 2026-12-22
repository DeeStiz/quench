# Experimental draft vocabulary

`--experimental-draft-vocab SIZE` restricts only the MTP draft head to token IDs `[0, SIZE)`. The target verifier still projects and selects from the entire vocabulary. The [Qwen4 automatic preset](../fixed-token-generation.md#choosing-a-decoding-path) uses 32,768 IDs. An explicit `--mtp N` leaves the head unrestricted unless a size is supplied. The following measurements predate the automatic preset.

For the later [plain, MTP and DFlash2 comparison](engine-audit.md#draft-methods), only MTP used this shortlist. Do not apply the MTP vocabulary flag to a DFlash2 run.

A draft whose correct next token is outside the shortlist is rejected by full-vocabulary verification. The final output can remain the same, but more rejections can make generation slower. Existing experimental batched verification has its own numerical-parity limitations; the shortlist does not remove them.

On the 48 GiB M5 Max with the installed Qwen4-35B-A3B oQ4 MTP checkpoint, attention replay plus a 32,768-token draft shortlist gave these medians across three fresh-process alternating 64-token pairs against pinned oMLX `9f86abb`:

| Prompt | Quench MTP | oMLX MTP | oMLX ordinary |
| --- | ---: | ---: | ---: |
| Coding | 155.50 | 157.80 | 104.93 |
| Reasoning | 153.66 | 157.44 | 109.59 |

All configurations produced the same IDs in these pairs. Quench beat oMLX MTP in one coding pair, but oMLX retained the higher median in both tasks. These measurements include attention replay from PR #40 and do not establish server throughput or the full performance gate.

In separate 256-token runs, the 32,768-token shortlist returned the same coding and reasoning IDs as the full-vocabulary draft. It accepted 157 of 196 proposed coding tokens versus 159 of 192 for the full draft, and 158 of 192 reasoning tokens versus 159 of 190. Smaller shortlists lost more drafts on the Japan prompt; choose a size based on the workload rather than assuming the shortest list is fastest.

A 2,050-token prompt with 64 outputs matched the full-draft result and acceptance counts at depth 2. A separate 16-output ordinary-verifier test with a one-token shortlist rejected all 27 proposed drafts and still matched the full-draft output.

With the separate verifier-submission change from PR #39 also applied, a fresh three-pair comparison matched all output IDs. Coding medians were 157.88 tokens/s for Quench MTP and 154.21 for oMLX MTP; Quench won all three coding pairs. Reasoning medians were 152.61 and 160.69 respectively, with oMLX faster. These are 64-output-token workloads and the combined build includes changes from PRs #39 and #40, which have since been merged.

A separate two-pair comparison of that combined build with 256 output tokens also matched every ID. Coding medians were 158.57 tokens/s for Quench MTP versus 180.61 for oMLX MTP; reasoning medians were 159.55 versus 178.95. The shorter coding win therefore does not extend to these longer responses.
