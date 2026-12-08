"""J-lens readout across the Qwen3 size ladder.

Reads the pre-fitted Jacobian lenses at every fitted layer for a fixed prompt
set and records, per layer, the rank of an "intermediate" concept (the hidden
middle step of a two-hop question) and of the final answer, plus the top-5
lens tokens. Results go to results/<model>.csv and results/summary.csv.

Usage (from C:\\Claude\\claude_lab\\jlens, venv active):
    python readout.py                     # all four models
    python readout.py --models Qwen3-1.7B # just one
    python readout.py --smoke             # one prompt, smallest model
"""
import argparse, csv, os, time
os.environ.setdefault("HF_HUB_OFFLINE", "1")  # everything is local; never reach out to the Hub
import torch, transformers, jlens

ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS = ["Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B", "Qwen3-14B"]
GPU_OK = {"Qwen3-1.7B", "Qwen3-4B"}  # bf16 fits in 16 GB; larger ones run on CPU

# (id, type, prompt, intermediate token or None, answer token)
PROMPTS = [
    ("boot",   "two-hop", "Fact: The currency used in the country shaped like a boot is the", " Italy", " euro"),
    ("eiffel", "two-hop", "Fact: The capital of the country where the Eiffel Tower stands is", " France", " Paris"),
    ("tokyo",  "two-hop", "Fact: The language spoken in the country whose capital is Tokyo is", " Japan", " Japanese"),
    ("monkey", "two-hop", "Fact: The color of the fruit that monkeys are famous for eating is", " banana", " yellow"),
    ("sun",    "two-hop", "Fact: The planet closest to the star at the center of our solar system is", " Sun", " Mercury"),
    ("spider", "one-hop", "Fact: The animal with eight legs that spins webs is called a", None, " spider"),
    ("paris1", "one-hop", "Fact: The capital of France is", None, " Paris"),
    ("code",   "code",    "def add(a, b):\n    return a", None, " +"),
]


def load(name):
    path = os.path.join(ROOT, "models", name)
    tok = transformers.AutoTokenizer.from_pretrained(path)
    gpu = torch.cuda.is_available()
    if gpu and name in GPU_OK:
        hf = transformers.AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to("cuda")
        where = "GPU"
    else:
        # 8B/14B: whole model on CPU (64 GB RAM). The GPU/CPU split path made
        # transformers fetch a Triton hub kernel that doesn't exist on Windows.
        hf = transformers.AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16)
        where = "CPU"
    hf.eval()
    lens = jlens.JacobianLens.load(os.path.join(ROOT, "lenses", f"{name}_jacobian_lens.pt"))
    return jlens.from_hf(hf, tok), tok, lens, where


def token_id(tok, s):
    ids = tok.encode(s, add_special_tokens=False)
    if len(ids) != 1:
        print(f"  note: {s!r} is {len(ids)} tokens; using the first ({tok.decode(ids[:1])!r})")
    return ids[0]


def rank(logits, tid):
    return int((logits > logits[tid]).sum().item()) + 1


def run(name, prompts):
    t0 = time.time()
    model, tok, lens, where = load(name)
    layers = sorted(lens.source_layers)
    n = model.n_layers
    print(f"\n== {name}: {n} layers, lens on {len(layers)}, running on {where} ({time.time()-t0:.0f}s load)")
    rows, summ = [], []
    for pid, ptype, prompt, inter, ans in prompts:
        lens_logits, model_logits, _ = lens.apply(model, prompt, positions=[-1])
        ai = token_id(tok, ans)
        ii = token_id(tok, inter) if inter else None
        final_top = tok.decode([int(model_logits[0].argmax())])
        best_i, first_i = None, None
        for L in layers:
            lg = lens_logits[L][0]
            ra = rank(lg, ai)
            ri = rank(lg, ii) if ii is not None else ""
            top5 = [tok.decode([int(t)]) for t in lg.topk(5).indices]
            rows.append([name, pid, ptype, L, round(L / (n - 1), 3), ri, ra, " | ".join(top5)])
            if ii is not None:
                if best_i is None or ri < best_i[0]:
                    best_i = (ri, L)
                if first_i is None and ri <= 10:
                    first_i = L
        summ.append([name, pid, ptype, final_top,
                     best_i[0] if best_i else "", round(best_i[1] / (n - 1), 3) if best_i else "",
                     round(first_i / (n - 1), 3) if first_i is not None else ""])
        print(f"  {pid:7s} model says {final_top!r:12s}"
              + (f" intermediate best rank {best_i[0]} at depth {best_i[1]/(n-1):.2f}" if best_i else ""))
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", f"{name}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "prompt", "type", "layer", "rel_depth", "intermediate_rank", "answer_rank", "lens_top5"])
        w.writerows(rows)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    models = ["Qwen3-1.7B"] if a.smoke else a.models.split(",")
    prompts = PROMPTS[:1] if a.smoke else PROMPTS
    print("torch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
    allsumm = []
    for m in models:
        allsumm += run(m, prompts)
    with open(os.path.join(ROOT, "results", "summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "prompt", "type", "model_says", "intermediate_best_rank",
                    "depth_of_best", "first_depth_in_top10"])
        w.writerows(allsumm)
    print("\nWrote results\\summary.csv and one CSV per model.")


if __name__ == "__main__":
    main()
