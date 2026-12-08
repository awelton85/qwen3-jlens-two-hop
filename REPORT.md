# J-lens size ladder: how Qwen3 answers a two-hop question

December 7, 2026. Qwen3 1.7B, 4B, 8B and 14B, with the pre-fitted Jacobian lenses published by Neuronpedia. Runs v1 to v5, all on one home workstation (RX 7800 XT for 1.7B and 4B, CPU for 8B and 14B).

## Question

Given "the capital of the country where the Eiffel Tower stands is", does the model work out France on the way to Paris? If it does, where and when does that happen, and what moves it?

## Answer, in one picture

For this kind of prompt, the answer takes five steps:

| Depth | Where | What happens | Evidence |
|---|---|---|---|
| 0 to 0.25 | landmark token ("Tower") | the landmark is recognized | swapping in another landmark's state flips the answer from 0.05 depth |
| 0.25 to 0.6 | landmark token | the country is resolved there | the J-lens reads France at rank 1 or 2; a push along the France to Italy direction flips the answer |
| 0.64 to 0.74 | landmark to last token | one or two attention heads copy the country to the answer position | sharp hand-off; single-head swaps flip it |
| 0.67 to 0.85 | last token | country becomes capital | last-token edits flip it here; later pushes make the model say the country itself |
| 0.85 to 1 | last token | output | edits no longer change the capital |

## Results by run

**v2 (readout).** On correctly answered two-hop prompts, the lens finds the unstated middle step in the top 10 about 82% of the time, at median rank 2 to 3. The same tokens sit at rank 300 to 1,000 on unrelated prompts. Accuracy rises with size: 17, 21, 23 and 24 out of 31. The 1.7B more often shows the answer before the bridge, which is consistent with memorized shortcuts.

**v3 (edits at the last token).** Pushing along the lens direction for "donor country minus own country" flips the answer to the donor's capital in 92 to 98% of pairs for the 4B, 8B and 14B, at about 0.7 to 0.8 depth. Random pushes of the same size flip 0%. Before about 0.67 depth nothing done at the last token matters, not even a full swap, because later layers fetch the country again from the landmark. The plain logit-lens direction worked as well as the J-lens this late. The 1.7B peaked at 57%.

**v4 (edits at the landmark token).** These work from early on and stop dead at about 0.62 to 0.67 depth, exactly where last-token edits start. Here the Jacobian matters: in the 14B at 0.2 to 0.3 depth, the J-lens push flips 57 to 88% and the plain-lens push 18 to 45%. At the landmark the J-lens found the country in 10 of 10 prompts, against 6 of 10 for the plain lens. Random: 0% everywhere.

**v5 (heads).** The copy is one head in the 1.7B, 4B and 8B, and two in the 14B:

| Model | Head | Depth | Attention to landmark | Head output (J-lens) | Alone flips |
|---|---|---|---|---|---|
| 1.7B | L20 h13 | 0.74 | 80% | country, rank 2 | 62% |
| 4B | L24 h26 | 0.69 | 91% | country, rank 1 | 56% |
| 8B | L24 h26 | 0.69 | 83% | country, rank 1 | 77% |
| 14B | L25 h1, L26 h29 | 0.64, 0.67 | 89%, 56% | country, rank 1 | 0% alone; top 3: 80%, top 5: 93% (held out) |

Random head sets of the same size, from the same depth band, flipped 0% at every size.

Zeroing (held out, top-k by the attribution screen, which ranked a late head first in the 4B, 8B and 14B, so the copy head enters at k=3 there): in the 1.7B, zeroing the copy head alone kept the answer on 3 of 3 held-out prompts, and zeroing 5 heads broke all of them. In the 14B, zeroing 5 heads that include both copy heads kept the answer on 4 of 5 held-out prompts; zeroing 20 kept it on 2 of 5. So the answer survives losing its main couriers, which suggests backup heads, but the held-out sets are 3 to 5 prompts. No single-head ablation of the 4B, 8B or 14B copy heads was run.

## Side findings

- **The 4B and 8B share head indices.** The copy head is L24 h26 in both, and 11 of the top 12 heads match exactly (both have 36 layers and 32 heads). That points to a shared origin, such as one being derived from the other. Nothing published was found to confirm it. A cheap check: compare those heads' weights directly.
- **The Jacobian earns its keep only early.** Late in the network the J-lens and the plain logit lens agree; at the landmark token in early to middle layers, the J-lens is clearly better, for both reading and steering.
- **The fast screen misjudged the copy heads.** Attribution patching (a linear estimate) rated the copy heads at about a fifth of their real effect, because attention swaps are strongly nonlinear. Real swaps were used for every conclusion above.

## Limits

- One template (capital of the country where [landmark] is), 7 to 10 prompts per model and 3 to 4 donors each. The v2 readout used 31 two-hop prompts of mixed types.
- In v4, the 8B and 14B edited every other layer.
- Multi-token landmarks were edited only on their last piece ("um", "iza", "os"). It worked, but the earlier pieces were never tested.
- On the GPU models, the cached shortcut differed from a full forward pass by up to 0.5 logit (bf16 kernel noise). The CPU models matched exactly.
- Base models only, no chat template, greedy top-1 answers.

## Files

- `results_v2` to `results_v5`: per-run CSVs, `report.txt`, `run.log`
- Scripts: `readout_v2.py` + `prompts_v2.py`, `patch_v3.py`, `patch_v4.py`, `heads_v5.py`; launchers `run-v2.ps1` to `run-v5.ps1`
- `data/the-hand-off_data.json`: the plotted numbers, extracted from the result CSVs
