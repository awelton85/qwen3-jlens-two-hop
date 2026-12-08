"""J-lens v4: the early half. Where does "Eiffel Tower -> France" happen?

v3 showed that editing the LAST token only matters from ~0.7 depth on: before
that, later layers re-fetch the country from the landmark tokens and overwrite
the edit. v4 moves the edit to the landmark itself (its last token: "Tower",
"Colosseum", "Gate"...), at every layer, and reads the same place with the lens.

Part A, readout: at the landmark's last token, at each layer, rank of the
country token under the J-lens and under the plain logit lens (no J). Early on
these should differ if the Jacobian earns its keep.

Part B, interventions at the landmark's last token, one layer at a time,
scored at the model's answer (same scoring as v3):
  full      replace with the donor's landmark-last-token residual
  jlens@a   move along the J-lens "donor country minus target country" direction
  raw@4     same size, plain logit-lens direction (no J)
  rand@4    same size, random direction
Expected if the story holds: landmark edits work EARLY and stop working around
where v3's last-token edits start working (the hand-off).

Outputs (results_v4/): <model>_runs.csv, <model>_readout.csv, report.txt
Usage: venv\\Scripts\\python.exe -u patch_v4.py [--models ...] [--donors 4]
"""
import argparse, copy, csv, os, statistics as st, sys, time, warnings
os.environ.setdefault("HF_HUB_OFFLINE", "1")
warnings.filterwarnings("ignore", category=FutureWarning)
import torch, transformers, jlens

ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS = ["Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B", "Qwen3-14B"]
GPU_OK = {"Qwen3-1.7B", "Qwen3-4B"}
OUT = os.path.join(ROOT, "results_v4")

T = "Fact: The capital of the country where {} {} is"
ITEMS = [  # id, landmark, verb, country variants, answer variants
    ("eiffel",      "the Eiffel Tower",          "stands",       [" France", "法国"],        [" Paris"]),
    ("colosseum",   "the Colosseum",             "stands",       [" Italy", "意大利"],       [" Rome"]),
    ("pyramid",     "the Great Pyramid of Giza", "stands",       [" Egypt", "埃及"],         [" Cairo"]),
    ("kangaroo",    "kangaroos",                 "live wild",    [" Australia", "澳大利亚"], [" Canberra"]),
    ("mounties",    "the Mounties",              "ride",         [" Canada", "加拿大"],      [" Ottawa"]),
    ("acropolis",   "the Acropolis",             "stands",       [" Greece", "希腊"],        [" Athens"]),
    ("greatwall",   "the Great Wall",            "stands",       [" China", "中国"],         [" Beijing"]),
    ("sushi",       "sushi",                     "originated",   [" Japan", "日本"],         [" Tokyo"]),
    ("brandenburg", "the Brandenburg Gate",      "stands",       [" Germany", "德国"],       [" Berlin"]),
    ("redsquare",   "Red Square",                "is located",   [" Russia", "俄罗斯"],      [" Moscow"]),
]
ALPHAS = [1, 2, 4]
TOP = 10


def load(name):
    path = os.path.join(ROOT, "models", name)
    tok = transformers.AutoTokenizer.from_pretrained(path)
    dev = "cuda" if torch.cuda.is_available() and name in GPU_OK else "cpu"
    hf = transformers.AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to(dev)
    hf.eval()
    lens = jlens.JacobianLens.load(os.path.join(ROOT, "lenses", f"{name}_jacobian_lens.pt"))
    return hf, tok, lens, dev


def first_ids(tok, variants):
    ids = []
    for v in variants:
        e = tok.encode(v, add_special_tokens=False)
        if e and e[0] not in ids:
            ids.append(e[0])
    return ids


def single_ids(tok, variants):
    ids = []
    for v in variants:
        e = tok.encode(v, add_special_tokens=False)
        if len(e) == 1 and e[0] not in ids:
            ids.append(e[0])
    return ids


class Model:
    def __init__(self, hf, tok, lens, dev):
        self.hf, self.tok, self.lens, self.dev = hf, tok, lens, dev
        self.lm = jlens.from_hf(hf, tok)
        self.layers = self.lm.layers
        self.n = self.lm.n_layers
        self.W = self.lm._lm_head.weight.float().to(dev)
        self.g = self.lm._final_norm.weight.float().to(dev)
        self.patch = None   # (layer, pos_in_chunk, delta | None, full | None)
        self.handles = [l.register_forward_hook(self._hook(i)) for i, l in enumerate(self.layers)]

    def _hook(self, i):
        def hook(mod, inp, out):
            if self.patch is None or self.patch[0] != i:
                return None
            h = out if torch.is_tensor(out) else out[0]
            _, p, delta, full = self.patch
            if full is not None:
                h[0, p] = full.to(h.dtype)
            else:
                h[0, p] = (h[0, p].float() + delta).to(h.dtype)
            return out
        return hook

    def landmark_pos(self, prompt, landmark):
        enc = self.tok(prompt, return_offsets_mapping=True, add_special_tokens=True)
        ids = self.lm.encode(prompt)[0].tolist()
        if enc["input_ids"] != ids:
            raise RuntimeError("tokenizer/encode mismatch")
        end = prompt.index(landmark) + len(landmark)
        cands = [k for k, (a, b) in enumerate(enc["offset_mapping"]) if a < end and b > a]
        return max(cands)

    @torch.no_grad()
    def prepare(self, prompt, landmark):
        ids = self.lm.encode(prompt)
        p = self.landmark_pos(prompt, landmark)
        rec = {}
        hs = [l.register_forward_hook(lambda m, i_, o, k=k: rec.__setitem__(
            k, (o if torch.is_tensor(o) else o[0])[0, p].float().clone())) for k, l in enumerate(self.layers)]
        logits = self.hf(input_ids=ids).logits[0, -1].float()
        for h in hs:
            h.remove()
        cache = self.hf(input_ids=ids[:, :p], use_cache=True).past_key_values if p > 0 else None
        return {"ids": ids, "p": p, "res": rec, "logits": logits, "cache": cache,
                "lm_tok": self.tok.decode([int(ids[0, p])])}

    @torch.no_grad()
    def tail(self, run, patch):
        """Re-run from the landmark token to the end; patch hits chunk position 0."""
        p = run["p"]
        self.patch = None if patch is None else (patch[0], 0, patch[1], patch[2])
        if run["cache"] is None:
            out = self.hf(input_ids=run["ids"])
        else:
            out = self.hf(input_ids=run["ids"][:, p:], past_key_values=copy.deepcopy(run["cache"]), use_cache=True)
        self.patch = None
        return out.logits[0, -1].float()

    def direction(self, layer, ids_a, ids_b, use_j=True):
        u = self.W[ids_a].mean(0) - self.W[ids_b].mean(0)
        v = self.g * u
        if use_j:
            v = self.lens.jacobians[layer].to(v.device).T @ v
        return v / v.norm()

    @torch.no_grad()
    def rank(self, h, layer, ids, use_j):
        r = self.lens.transport(h.unsqueeze(0), layer) if use_j else h.unsqueeze(0)
        lg = self.lm.unembed(r).float()[0]
        v = lg[ids].max()
        return int((lg > v).sum().item()) + 1


def first_depth(ranks, layers, n):
    for L in layers:
        if ranks[L] <= TOP:
            return round(L / (n - 1), 3)
    return None


def run_model(name, n_donors, log, w_runs, w_read, stride):
    t0 = time.time()
    hf, tok, lens, dev = load(name)
    m = Model(hf, tok, lens, dev)
    layers = sorted(lens.source_layers)
    step = stride if stride else (1 if dev == "cuda" else 2)
    edit_layers = layers[::step]
    log(f"\n== {name}: {m.n} layers, lens on {len(layers)}, {dev}, load {time.time()-t0:.0f}s")

    runs, good = {}, []
    for pid, lmk, verb, cv, av in ITEMS:
        r = m.prepare(T.format(lmk, verb), lmk)
        r["ans"] = first_ids(tok, av)[0]
        r["cty"] = single_ids(tok, cv) or first_ids(tok, cv)[:1]
        top = int(r["logits"].argmax())
        ok = top == r["ans"]
        log(f"  {pid:11s} landmark token {r['lm_tok']!r:12s} says {tok.decode([top])!r:12s} {'ok' if ok else 'MISS (dropped)'}")
        runs[pid] = r
        if ok:
            good.append(pid)
    p0 = good[0] if good else ITEMS[0][0]
    err = (m.tail(runs[p0], None) - runs[p0]["logits"]).abs().max().item()
    log(f"  cache check: max |logit diff| = {err:.4f}")

    # ---- Part A: readout at the landmark token
    read = {}
    for pid in good:
        r = runs[pid]
        rj = {L: m.rank(r["res"][L].to(dev), L, r["cty"], True) for L in layers}
        rr = {L: m.rank(r["res"][L].to(dev), L, r["cty"], False) for L in layers}
        read[pid] = (first_depth(rj, layers, m.n), first_depth(rr, layers, m.n))
        for L in layers:
            w_read.writerow([name, pid, L, round(L / (m.n - 1), 3), rj[L], rr[L]])

    # ---- Part B: interventions at the landmark token
    gen = torch.Generator().manual_seed(0)
    rows = []
    for ti, tid in enumerate(good):
        tr = runs[tid]
        donors = [good[(ti + k) % len(good)] for k in range(1, min(n_donors, len(good) - 1) + 1)]
        for did in donors:
            dr = runs[did]
            a_t, a_d = tr["ans"], dr["ans"]
            if a_t == a_d or set(tr["cty"]) & set(dr["cty"]):
                log(f"  skip {tid}/{did}: shared answer or country token")
                continue
            d0 = (tr["logits"][a_d] - tr["logits"][a_t]).item()
            span = (dr["logits"][a_d] - dr["logits"][a_t]).item() - d0
            for L in edit_layers:
                h_t, h_d = tr["res"][L].to(dev), dr["res"][L].to(dev)
                dj = m.direction(L, dr["cty"], tr["cty"], True)
                draw = m.direction(L, dr["cty"], tr["cty"], False)
                rnd = torch.randn(h_t.shape[0], generator=gen).to(dev)
                rnd = rnd / rnd.norm()
                shift = ((h_d - h_t) @ dj).item()
                mag = 4 * abs(shift)
                tests = [("full", 1, (L, None, h_d))]
                tests += [("jlens", a, (L, a * shift * dj, None)) for a in ALPHAS]
                tests += [("raw", 4, (L, mag * draw, None)), ("rand", 4, (L, mag * rnd, None))]
                for meth, a, patch in tests:
                    lg = m.tail(tr, patch)
                    d = (lg[a_d] - lg[a_t]).item()
                    top = int(lg.argmax())
                    p = torch.softmax(lg, 0)
                    rows.append([name, tid, did, L, round(L / (m.n - 1), 3), meth, a,
                                 round((d - d0) / span, 4) if abs(span) > 1e-6 else "",
                                 int(top == a_d), round(p[a_d].item(), 4), round(p[a_t].item(), 4),
                                 tok.decode([top]), round(shift, 3)])
        log(f"  {tid:11s} done ({len(donors)} donors, {time.time()-t0:.0f}s)")
    w_runs.writerows(rows)

    for h in m.handles:
        h.remove()
    del hf, m
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rows, good, read


def summarize(rows):
    by = {}
    for r in rows:
        by.setdefault((r[5], r[6]), {}).setdefault(r[3], []).append((r[7], r[8], r[4]))
    out = {}
    for key, per in by.items():
        prof = []
        for L in sorted(per):
            fr = [x[0] for x in per[L] if x[0] != ""]
            prof.append((L, per[L][0][2], st.mean(fr) if fr else 0, st.mean(x[1] for x in per[L])))
        best = max(prof, key=lambda q: (q[3], q[2]))
        on = [q[1] for q in prof if q[3] >= 0.5]
        out[key] = (best, prof, (min(on), max(on)) if on else None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--donors", type=int, default=4)
    ap.add_argument("--stride", type=int, default=0, help="edit every Nth lens layer (0 = 1 on GPU, 2 on CPU)")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    logf = open(os.path.join(OUT, "run.log"), "a", encoding="utf-8")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n"); logf.flush()

    log(f"torch {torch.__version__} | transformers {transformers.__version__} | "
        f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}")
    rep = ["J-lens v4: edits at the LANDMARK's last token, capital template",
           "frac = share of the way to the donor answer; flip = donor answer became top-1.",
           "window = depth range where flip rate >= 50%.", ""]
    for name in a.models.split(","):
        with open(os.path.join(OUT, f"{name}_runs.csv"), "w", newline="", encoding="utf-8") as f1, \
             open(os.path.join(OUT, f"{name}_readout.csv"), "w", newline="", encoding="utf-8") as f2:
            w1, w2 = csv.writer(f1), csv.writer(f2)
            w1.writerow(["model", "target", "donor", "layer", "rel_depth", "method", "alpha",
                         "frac", "flip", "p_donor_ans", "p_target_ans", "top1", "lens_shift"])
            w2.writerow(["model", "prompt", "layer", "rel_depth", "country_rank_jlens", "country_rank_logitlens"])
            rows, good, read = run_model(name, a.donors, log, w1, w2, a.stride)
        s = summarize(rows)
        fj = [v[0] for v in read.values() if v[0] is not None]
        fr = [v[1] for v in read.values() if v[1] is not None]
        rep.append(f"{name}  ({len(good)} prompts correct, {len(rows)} runs)")
        rep.append(f"  readout at landmark, country first in top {TOP}:  J-lens {len(fj)}/{len(read)} prompts, median depth "
                   f"{st.median(fj) if fj else '-'}   |   logit lens {len(fr)}/{len(read)}, median depth {st.median(fr) if fr else '-'}")
        rep.append(f"  {'method':9s} {'best':>5s} {'depth':>6s} {'flip%':>6s} {'frac':>6s} {'window':>12s}   flip% by depth (~10% steps)")
        for key in sorted(s, key=lambda k: (k[0] != 'full', k[0], k[1])):
            (L, dep, mf, fl), prof, win = s[key]
            spark = " ".join(f"{int(round(100*q[3])):3d}" for q in prof[::max(1, len(prof)//10)])
            ws = f"{win[0]:.2f}-{win[1]:.2f}" if win else "-"
            rep.append(f"  {key[0]+'@'+str(key[1]):9s} {L:5d} {dep:6.2f} {100*fl:6.0f} {mf:6.2f} {ws:>12s}   {spark}")
        rep.append("")
        open(os.path.join(OUT, "report.txt"), "w", encoding="utf-8").write("\n".join(rep) + "\n")
    log("\n" + "\n".join(rep))


if __name__ == "__main__":
    main()
