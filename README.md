# qwen3-jlens-two-hop

**How four Qwen3 models answer a two-hop question, found with the Jacobian lens and then tested by editing the model.**

Ask Qwen3 "The capital of the country where the Eiffel Tower stands is" and it says Paris. The question never says France. This repo checks whether the model works out France on the way, where that happens, and what carries it to the answer. It covers Qwen3 1.7B, 4B, 8B and 14B, using Anthropic's [jacobian-lens](https://github.com/anthropics/jacobian-lens) library and the pre-fitted lenses Neuronpedia published.

The full write-up is in [REPORT.md](REPORT.md). In short, for this kind of prompt:

| Depth (layer ÷ last layer) | Where | What happens |
|---|---|---|
| 0 to 0.25 | landmark token ("Tower") | the landmark is recognized |
| 0.25 to 0.6 | landmark token | its country is resolved there; the J-lens reads France at rank 1 or 2 |
| 0.64 to 0.74 | landmark → last token | one or two attention heads copy the country to the answer position |
| 0.67 to 0.85 | last token | country becomes capital |

The parts that make this more than a readout:

- **It's causal.** Pushing the last token along a single "Italy minus France" lens direction at about 0.7 depth turns Paris into Rome in 92 to 98% of target/donor pairs (4B, 8B, 14B). A random push of the same size changed the answer 0% of the time, at every layer, in every model.
- **There's a sharp hand-off.** Edits at the landmark token work until about 0.62 depth and then stop. Edits at the last token start working at about the same point.
- **One head does the copy.** It is L20 h13 in the 1.7B, L24 h26 in both the 4B and the 8B, and L25 h1 plus L26 h29 in the 14B. Each puts 80 to 91% of its attention on the landmark, and its output reads as the country.
- **The Jacobian matters early.** At the landmark token, early to mid-depth, a J-lens push flipped the answer about twice as often as a plain logit-lens push of the same size. Late in the network the two are equivalent.

Side finding: the 4B and 8B share 11 of their top 12 head indices for this task, which suggests a shared origin. That is unexplained here.

## The runs

| Run | Script | What it does |
|---|---|---|
| v1 | `readout.py` | First readout: 8 prompts, rank of the hidden middle step at every layer |
| v2 | `readout_v2.py` + `prompts_v2.py` | 31 two-hop prompts plus 12 one-hop controls, cross-prompt baselines, Chinese variants (Qwen often thinks in Chinese: 法国 for France) |
| v3 | `patch_v3.py` | Edits at the **last** token at every layer: full swap, J-lens push ×1/2/4, plain-lens push, random push |
| v4 | `patch_v4.py` | The same edits at the **landmark** token, plus a J-lens vs plain-lens readout there |
| v5 | `heads_v5.py` | Attention-head search: attribution screen, real single-head swaps, group swaps and zeroing ranked on half the prompts and tested on the other half |

Every run writes `results_vN/report.txt` (v1 writes `results/`; its output is kept here as `results_v1/`) (the headline table), `run.log`, and per-model CSVs. Results from the original runs are included, so you can check the numbers without running anything.

## Reproducing

**Hardware used:** Windows 11, AMD RX 7800 XT (16 GB), and a CPU with enough RAM for Qwen3-14B in bf16 (about 30 GB). The 1.7B and 4B ran on the GPU, the 8B and 14B on the CPU. On CPU, each of v3 to v5 took between half an hour and two hours for the 14B alone.

1. Put the models and lenses next to the scripts:
   - `models/Qwen3-1.7B`, `models/Qwen3-4B`, `models/Qwen3-8B`, `models/Qwen3-14B`: the base checkpoints from Hugging Face (`Qwen/Qwen3-*`).
   - `lenses/Qwen3-*_jacobian_lens.pt`: from [neuronpedia/jacobian-lens](https://huggingface.co/neuronpedia/jacobian-lens).
2. Windows + ROCm: `powershell -ExecutionPolicy Bypass -File .\setup.ps1`, then `.\run-v2.ps1` … `.\run-v5.ps1`.
   Other setups: install torch for your GPU, then `pip install -r requirements.txt`, then `python readout_v2.py`, `python patch_v3.py`, `python patch_v4.py`, `python heads_v5.py`. Each accepts `--models Qwen3-4B,Qwen3-14B` to run a subset.
3. Device choice is the `GPU_OK` set at the top of each script. Edit it to match your VRAM.

Notes:
- The scripts set `HF_HUB_OFFLINE=1` and load only from local folders.
- v3 to v5 cache the prompt prefix and recompute only the edited tail. Each run prints a "cache check" against a full forward pass: exact on CPU, within 0.5 logit on the GPU in bf16.
- v5 loads models with `attn_implementation="eager"` so it can read attention weights.
- On ROCm for Windows, `torch.distributed` is not available. That doesn't matter here, but some libraries assume it.

## Limits

- Mostly one template ("the capital of the country where [landmark] is"), 7 to 10 prompts per model and 3 to 4 donors each. v2 uses 31 mixed two-hop prompts.
- Base models only, no chat template, greedy top-1 answers.
- In v4 the 8B and 14B edited every other layer.
- Multi-token landmarks were edited only on their last token.
- The v5 zeroing test ranked heads with a linear attribution screen, which underrated the copy heads. Only the 1.7B had its copy head zeroed on its own. See REPORT.md.

## Credits

Experiment designed and run by [@awelton85](https://github.com/awelton85) together with Claude (Anthropic), which wrote the scripts and the analysis. Built on [anthropics/jacobian-lens](https://github.com/anthropics/jacobian-lens) (Apache-2.0) and the [Neuronpedia pre-fitted lenses](https://huggingface.co/neuronpedia/jacobian-lens) (MIT).
