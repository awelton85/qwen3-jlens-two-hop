"""J-lens size ladder, v2: 31 two-hop prompts + 12 one-hop controls, Qwen3 1.7B-14B.

For every prompt, at every fitted layer, at the last token, reads the Jacobian
lens and records the rank of:
  - the prompt's own intermediate concept (the unstated middle step),
  - its answer,
  - every OTHER prompt's intermediate (cross-prompt baseline: how high does
    "Italy" rank on prompts that have nothing to do with Italy?).
Targets are checked in English and Chinese; only single-token variants count.

Outputs (results_v2/):
  <model>_layers.csv   per prompt x layer: ranks + lens top 5
  <model>_prompts.csv  per prompt summary
  report.txt           cross-model comparison table
Usage:  venv\\Scripts\\python.exe -u readout_v2.py [--models Qwen3-1.7B,Qwen3-4B]
"""
import argparse, csv, os, statistics as st, sys, time
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch, transformers, jlens

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from prompts_v2 import TWO_HOP, ONE_HOP

MODELS = ["Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B", "Qwen3-14B"]
GPU_OK = {"Qwen3-1.7B", "Qwen3-4B"}
OUT = os.path.join(ROOT, "results_v2")
TOP = 10  # "readable" threshold


def load(name):
    path = os.path.join(ROOT, "models", name)
    tok = transformers.AutoTokenizer.from_pretrained(path)
    if torch.cuda.is_available() and name in GPU_OK:
        hf = transformers.AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to("cuda")
        where = "GPU"
    else:
        hf = transformers.AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16)
        where = "CPU"
    hf.eval()
    lens = jlens.JacobianLens.load(os.path.join(ROOT, "lenses", f"{name}_jacobian_lens.pt"))
    return jlens.from_hf(hf, tok), tok, lens, where


def single_ids(tok, variants):
    ids = []
    for v in variants:
        e = tok.encode(v, add_special_tokens=False)
        if len(e) == 1 and e[0] not in ids:
            ids.append(e[0])
    return ids


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(st.median(xs), 3) if xs else None


def run_model(name, log):
    t0 = time.time()
    model, tok, lens, where = load(name)
    layers = sorted(lens.source_layers)
    n = model.n_layers
    depth = {L: L / (n - 1) for L in layers}
    log(f"\n== {name}: {n} layers, lens on {len(layers)}, {where}, load {time.time()-t0:.0f}s")

    inter = {pid: single_ids(tok, iv) for pid, _, iv, _ in TWO_HOP}
    ans = {pid: single_ids(tok, av) for pid, _, _, av in TWO_HOP}
    ans.update({cid: single_ids(tok, av) for cid, _, av, _ in ONE_HOP})
    all_ids = sorted({i for s in list(inter.values()) + list(ans.values()) for i in s})
    pos = {i: k for k, i in enumerate(all_ids)}
    idx = torch.tensor(all_ids)

    def ranks_of(lg):
        v = lg[idx]
        r = (lg.unsqueeze(0) > v.unsqueeze(1)).sum(1) + 1
        return r.tolist()

    def set_rank(r, ids):
        return min(r[pos[i]] for i in ids)

    items = [(pid, p, "two-hop", pid) for pid, p, _, _ in TWO_HOP] + \
            [(cid, p, "one-hop", m) for cid, p, _, m in ONE_HOP]
    per = {}  # pid -> dict
    lrows = []
    for pid, prompt, kind, match in items:
        lens_logits, model_logits, _ = lens.apply(model, prompt, positions=[-1])
        top1 = int(model_logits[0].argmax())
        rec = {"kind": kind, "match": match, "says": tok.decode([top1]),
               "correct": top1 in ans[pid], "inter": {}, "ans": {}, "other": {}}
        for L in layers:
            lg = lens_logits[L][0]
            r = ranks_of(lg)
            rec["ans"][L] = set_rank(r, ans[pid])
            if kind == "two-hop":
                rec["inter"][L] = set_rank(r, inter[pid])
                rec["other"][L] = {q: set_rank(r, inter[q]) for q in inter}
            top5 = " | ".join(tok.decode([int(t)]).replace("\n", "\\n") for t in lg.topk(5).indices)
            lrows.append([name, pid, kind, L, round(depth[L], 3),
                          rec["inter"].get(L, ""), rec["ans"][L], top5])
        per[pid] = rec
        msg = f"  {pid:11s} {kind:7s} says {rec['says']!r:14s} {'ok ' if rec['correct'] else 'MISS'}"
        if kind == "two-hop":
            b = min(rec["inter"].values())
            msg += f"  intermediate best rank {b}"
        log(msg)

    # ---- per-prompt summary
    def first_depth(d):
        hits = [L for L in layers if d[L] <= TOP]
        return round(depth[hits[0]], 3) if hits else None

    prow = []
    for pid, _, _, _ in TWO_HOP:
        rec = per[pid]
        own = set(inter[pid]) | set(ans[pid])
        # baseline: this intermediate's best rank on unrelated two-hop prompts
        base_best, base_layers = [], []
        for q, _, _, _ in TWO_HOP:
            if q == pid or own & (set(inter[q]) | set(ans[q])):
                continue
            base_best.append(min(per[q]["other"][L][pid] for L in layers))
            base_layers.append(sum(per[q]["other"][L][pid] <= TOP for L in layers))
        rec["best"] = min(rec["inter"].values())
        rec["best_depth"] = round(depth[min(layers, key=lambda L: rec["inter"][L])], 3)
        rec["layers_top"] = sum(v <= TOP for v in rec["inter"].values())
        rec["first_top"] = first_depth(rec["inter"])
        rec["ans_first"] = first_depth(rec["ans"])
        rec["base_best"] = med(base_best)
        rec["base_layers"] = med(base_layers)
        prow.append([name, pid, rec["says"], rec["correct"], rec["best"], rec["best_depth"],
                     rec["layers_top"], rec["first_top"], rec["base_best"], rec["base_layers"],
                     rec["ans_first"]])
    for cid, _, _, m in ONE_HOP:
        rec = per[cid]
        rec["ans_first"] = first_depth(rec["ans"])
        prow.append([name, cid, rec["says"], rec["correct"], "", "", "", "", "", "",
                     rec["ans_first"]])

    with open(os.path.join(OUT, f"{name}_layers.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "prompt", "kind", "layer", "rel_depth", "intermediate_rank", "answer_rank", "lens_top5"])
        w.writerows(lrows)
    with open(os.path.join(OUT, f"{name}_prompts.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "prompt", "model_says", "correct", "inter_best_rank", "inter_best_depth",
                    f"inter_layers_top{TOP}", f"inter_first_depth_top{TOP}",
                    "baseline_best_rank_median", f"baseline_layers_top{TOP}_median", f"answer_first_depth_top{TOP}"])
        w.writerows(prow)

    # ---- model-level aggregate
    two = [per[p] for p, _, _, _ in TWO_HOP]
    ok = [r for r in two if r["correct"]]
    pairs = [(per[m]["ans_first"], per[c]["ans_first"]) for c, _, _, m in ONE_HOP
             if per[m]["correct"] and per[c]["correct"]
             and per[m]["ans_first"] is not None and per[c]["ans_first"] is not None]
    agg = {
        "model": name, "n_layers": n,
        "two_hop_correct": f"{len(ok)}/{len(two)}",
        "one_hop_correct": f"{sum(per[c]['correct'] for c, _, _, _ in ONE_HOP)}/{len(ONE_HOP)}",
        "inter_readable_pct": round(100 * sum(r["layers_top"] > 0 for r in ok) / max(1, len(ok))),
        "inter_best_rank_med": med([r["best"] for r in ok]),
        "baseline_best_rank_med": med([r["base_best"] for r in ok]),
        "inter_layers_med": med([r["layers_top"] for r in ok]),
        "baseline_layers_med": med([r["base_layers"] for r in ok]),
        "inter_first_depth_med": med([r["first_top"] for r in ok]),
        "inter_best_depth_med": med([r["best_depth"] for r in ok]),
        "ans_depth_two_hop_med": med([a for a, _ in pairs]),
        "ans_depth_one_hop_med": med([b for _, b in pairs]),
        "n_pairs": len(pairs),
    }
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    log(f"  done in {time.time()-t0:.0f}s")
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    logf = open(os.path.join(OUT, "run.log"), "a", encoding="utf-8")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n"); logf.flush()

    log(f"torch {torch.__version__} | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}")
    aggs = [run_model(m, log) for m in a.models.split(",")]

    keys = list(aggs[0].keys())
    with open(os.path.join(OUT, "aggregate.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(aggs)
    lines = ["J-lens size ladder v2 (stats over correctly answered two-hop prompts)", ""]
    for k in keys[1:]:
        lines.append(f"{k:24s}" + "".join(f"{str(g[k]):>14s}" for g in aggs))
    lines.insert(2, f"{'':24s}" + "".join(f"{g['model']:>14s}" for g in aggs))
    lines += ["", f"readable = rank <= {TOP}. baseline = same intermediate read on unrelated prompts.",
              "ans_depth_* = depth where the answer first becomes readable, two-hop vs its one-hop control."]
    rep = "\n".join(lines)
    open(os.path.join(OUT, "report.txt"), "w", encoding="utf-8").write(rep + "\n")
    log("\n" + rep)


if __name__ == "__main__":
    main()
