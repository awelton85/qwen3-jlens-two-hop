"""J-lens v5: which attention heads carry the country to the answer position?

v4 found a sharp hand-off near 0.62-0.67 depth: before it, editing the landmark
token flips the answer; after it, editing the last token does. Something copies
the country from the landmark to the last token in that narrow window. In a
transformer only attention heads move information between positions, so this
run looks for those heads.

Same capital template and donors as v3/v4. All edits are at the LAST token.

1. Screen (attribution patching): for each target/donor pair, one backward pass
   gives, for every head in every layer, a first-order estimate of how much
   swapping that head's last-token output for the donor's would move the answer
   toward the donor (logit-diff units, also as a fraction of the full gap).
2. Verify: real single-head patches for the top candidates.
3. Describe each top head: depth, how much its last token attends to the
   landmark, and whether its output reads as the country under the J-lens.
4. Group tests, ranked on half the prompts and tested on the other half:
     patch top-k heads together (k = 1, 3, 5, 10, 20)
     patch k random heads from the same depth band (control)
     zero top-k heads on the target's own run (does it lose its answer?)

Outputs (results_v5/): <model>_heads.csv, <model>_groups.csv, report.txt
Usage: venv\\Scripts\\python.exe -u heads_v5.py [--models ...] [--donors 3]
"""
import argparse, copy, csv, os, random, statistics as st, time, warnings
os.environ.setdefault("HF_HUB_OFFLINE", "1")
warnings.filterwarnings("ignore", category=FutureWarning)
import torch, transformers, jlens

ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS = ["Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B", "Qwen3-14B"]
GPU_OK = {"Qwen3-1.7B", "Qwen3-4B"}
OUT = os.path.join(ROOT, "results_v5")
T = "Fact: The capital of the country where {} {} is"
ITEMS = [
    ("eiffel",      "the Eiffel Tower",          "stands",     [" France", "法国"],        [" Paris"]),
    ("colosseum",   "the Colosseum",             "stands",     [" Italy", "意大利"],       [" Rome"]),
    ("pyramid",     "the Great Pyramid of Giza", "stands",     [" Egypt", "埃及"],         [" Cairo"]),
    ("kangaroo",    "kangaroos",                 "live wild",  [" Australia", "澳大利亚"], [" Canberra"]),
    ("mounties",    "the Mounties",              "ride",       [" Canada", "加拿大"],      [" Ottawa"]),
    ("acropolis",   "the Acropolis",             "stands",     [" Greece", "希腊"],        [" Athens"]),
    ("greatwall",   "the Great Wall",            "stands",     [" China", "中国"],         [" Beijing"]),
    ("sushi",       "sushi",                     "originated", [" Japan", "日本"],         [" Tokyo"]),
    ("brandenburg", "the Brandenburg Gate",      "stands",     [" Germany", "德国"],       [" Berlin"]),
    ("redsquare",   "Red Square",                "is located", [" Russia", "俄罗斯"],      [" Moscow"]),
]
NTOP = 20
KS = [1, 3, 5, 10, 20]
BAND = (0.35, 0.9)   # depth band for random-head controls


def load(name):
    path = os.path.join(ROOT, "models", name)
    tok = transformers.AutoTokenizer.from_pretrained(path)
    dev = "cuda" if torch.cuda.is_available() and name in GPU_OK else "cpu"
    hf = transformers.AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, attn_implementation="eager").to(dev)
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
        cfg = hf.config.get_text_config()
        self.n, self.H = self.lm.n_layers, cfg.num_attention_heads
        self.hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // self.H
        self.oproj = [l.self_attn.o_proj for l in self.lm.layers]
        self.mode = None          # None | ("rec", dict) | ("grad", dict) | ("patch", {L: [(h, vec|None)]})
        self.handles = [o.register_forward_pre_hook(self._hook(i)) for i, o in enumerate(self.oproj)]

    def _hook(self, i):
        def hook(mod, args):
            if self.mode is None:
                return None
            kind, store = self.mode
            x = args[0]
            if kind == "rec":
                store[i] = x[0, -1].float().clone()
                return None
            if kind == "grad":
                z = x[0, -1].detach().float().clone().requires_grad_(True)
                store[i] = z
                x = x.clone()
                x[0, -1] = z.to(x.dtype)
                return (x,) + tuple(args[1:])
            if kind == "patch" and i in store:
                x = x.clone()
                for h, vec in store[i]:
                    s = slice(h * self.hd, (h + 1) * self.hd)
                    x[0, -1, s] = 0 if vec is None else vec.to(x.dtype)
                return (x,) + tuple(args[1:])
            return None
        return hook

    def span(self, prompt, landmark):
        enc = self.tok(prompt, return_offsets_mapping=True, add_special_tokens=True)
        a0 = prompt.index(landmark); a1 = a0 + len(landmark)
        ks = [k for k, (a, b) in enumerate(enc["offset_mapping"]) if b > a and a < a1 and b > a0]
        return min(ks), max(ks)

    @torch.no_grad()
    def prepare(self, prompt, landmark):
        ids = self.lm.encode(prompt)
        lo, hi = self.span(prompt, landmark)
        rec = {}
        self.mode = ("rec", rec)
        out = self.hf(input_ids=ids, output_attentions=True)
        self.mode = None
        att_span = torch.stack([a[0, :, -1, lo:hi + 1].sum(-1).float() for a in out.attentions]).cpu()  # [L, H]
        cache = self.hf(input_ids=ids[:, :-1], use_cache=True).past_key_values
        return {"ids": ids, "z": rec, "logits": out.logits[0, -1].float(), "cache": cache, "att": att_span}

    def last(self, run, mode):
        self.mode = mode
        try:
            out = self.hf(input_ids=run["ids"][:, -1:], past_key_values=copy.deepcopy(run["cache"]), use_cache=True)
        finally:
            self.mode = None
        return out.logits[0, -1].float()

    def attribution(self, tr, dr, a_t, a_d):
        """d(logit a_d - logit a_t)/dz . (z_donor - z_target), per head, one backward."""
        store = {}
        with torch.enable_grad():
            lg = self.last(tr, ("grad", store))
            (lg[a_d] - lg[a_t]).backward()
        A = torch.zeros(self.n, self.H)
        for L, z in store.items():
            g = z.grad.float()
            dz = (dr["z"][L] - tr["z"][L]).to(g.device)
            A[L] = (g * dz).view(self.H, self.hd).sum(-1).cpu()
        return A

    @torch.no_grad()
    def head_country_rank(self, z, L, h, ids):
        """J-lens rank of the country among all tokens, for this head's write into the residual."""
        s = slice(h * self.hd, (h + 1) * self.hd)
        W = self.oproj[L].weight.float()
        write = W[:, s] @ z[s].to(W.device)
        if L in self.lens.jacobians:
            write = self.lens.transport(write.unsqueeze(0), L)[0]
        lg = self.lm.unembed(write.unsqueeze(0)).float()[0]
        return int((lg > lg[ids].max()).sum().item()) + 1


def score(lg, tr, a_t, a_d, d0, span):
    d = (lg[a_d] - lg[a_t]).item()
    return ((d - d0) / span if abs(span) > 1e-6 else 0.0), int(int(lg.argmax()) == a_d)


def run_model(name, n_donors, log, wh, wg):
    t0 = time.time()
    hf, tok, lens, dev = load(name)
    m = Model(hf, tok, lens, dev)
    log(f"\n== {name}: {m.n} layers x {m.H} heads, {dev}, load {time.time()-t0:.0f}s")

    runs, good = {}, []
    for pid, lmk, verb, cv, av in ITEMS:
        r = m.prepare(T.format(lmk, verb), lmk)
        r["ans"] = first_ids(tok, av)[0]
        r["cty"] = single_ids(tok, cv) or first_ids(tok, cv)[:1]
        top = int(r["logits"].argmax())
        ok = top == r["ans"]
        log(f"  {pid:11s} says {tok.decode([top])!r:12s} {'ok' if ok else 'MISS (dropped)'}")
        runs[pid] = r
        if ok:
            good.append(pid)
    err = (m.last(runs[good[0]], None) - runs[good[0]]["logits"]).abs().max().item()
    log(f"  cache check: max |logit diff| = {err:.4f}")

    pairs = []
    for ti, tid in enumerate(good):
        for k in range(1, min(n_donors, len(good) - 1) + 1):
            did = good[(ti + k) % len(good)]
            tr, dr = runs[tid], runs[did]
            a_t, a_d = tr["ans"], dr["ans"]
            if a_t == a_d or set(tr["cty"]) & set(dr["cty"]):
                continue
            d0 = (tr["logits"][a_d] - tr["logits"][a_t]).item()
            span = (dr["logits"][a_d] - dr["logits"][a_t]).item() - d0
            pairs.append((tid, did, a_t, a_d, d0, span))
    train = set(good[0::2])

    # 1. screen
    attr = {}
    for (tid, did, a_t, a_d, d0, span) in pairs:
        attr[(tid, did)] = m.attribution(runs[tid], runs[did], a_t, a_d) / span
    log(f"  attribution: {len(pairs)} pairs ({time.time()-t0:.0f}s)")

    def rank_heads(subset):
        A = torch.stack([attr[(p[0], p[1])] for p in pairs if p[0] in subset]).mean(0)
        order = sorted(((A[L, h].item(), L, h) for L in range(m.n) for h in range(m.H)), reverse=True)
        return A, [(L, h) for _, L, h in order]

    A_all, order_all = rank_heads(set(good))
    top = order_all[:NTOP]

    # 2-3. verify + describe top heads
    for (L, h) in top:
        fr, fl, rk, att = [], [], [], []
        for (tid, did, a_t, a_d, d0, span) in pairs:
            tr, dr = runs[tid], runs[did]
            s = slice(h * m.hd, (h + 1) * m.hd)
            lg = m.last(tr, ("patch", {L: [(h, dr["z"][L][s])]}))
            f, x = score(lg, tr, a_t, a_d, d0, span)
            fr.append(f); fl.append(x)
        for pid in good:
            rk.append(m.head_country_rank(runs[pid]["z"][L], L, h, runs[pid]["cty"]))
            att.append(runs[pid]["att"][L, h].item())
        wh.writerow([name, L, h, round(L / (m.n - 1), 3), round(A_all[L, h].item(), 4),
                     round(st.mean(fr), 4), round(st.mean(fl), 3), round(st.mean(att), 3),
                     st.median(rk), sum(r <= 10 for r in rk), len(rk)])
    log(f"  verified top {NTOP} ({time.time()-t0:.0f}s)")

    # 4. group tests, ranked on train prompts, scored on held-out prompts
    _, order_tr = rank_heads(train)
    test_pairs = [p for p in pairs if p[0] not in train]
    band = [(L, h) for L in range(m.n) for h in range(m.H) if BAND[0] <= L / (m.n - 1) <= BAND[1]]
    rnd = random.Random(0)
    for k in KS:
        sets = [("top", order_tr[:k])] + [(f"rand{i}", rnd.sample(band, min(k, len(band)))) for i in range(3)]
        for label, heads in sets:
            fr, fl, keep = [], [], []
            for (tid, did, a_t, a_d, d0, span) in test_pairs:
                tr, dr = runs[tid], runs[did]
                spec = {}
                for (L, h) in heads:
                    s = slice(h * m.hd, (h + 1) * m.hd)
                    spec.setdefault(L, []).append((h, dr["z"][L][s]))
                f, x = score(m.last(tr, ("patch", spec)), tr, a_t, a_d, d0, span)
                fr.append(f); fl.append(x)
            if label == "top":
                for pid in [g for g in good if g not in train]:
                    spec = {}
                    for (L, h) in heads:
                        spec.setdefault(L, []).append((h, None))
                    lg = m.last(runs[pid], ("patch", spec))
                    keep.append(int(int(lg.argmax()) == runs[pid]["ans"]))
            wg.writerow([name, k, label, round(st.mean(fr), 4), round(st.mean(fl), 3),
                         round(st.mean(keep), 3) if keep else "", len(test_pairs),
                         " ".join(f"L{L}h{h}" for L, h in heads)])
    log(f"  groups done ({time.time()-t0:.0f}s)")

    for hd in m.handles:
        hd.remove()
    del hf, m
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--donors", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    logf = open(os.path.join(OUT, "run.log"), "a", encoding="utf-8")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n"); logf.flush()

    log(f"torch {torch.__version__} | transformers {transformers.__version__} | "
        f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}")
    rep = ["J-lens v5: attention heads at the hand-off (all edits at the last token)", ""]
    for name in a.models.split(","):
        fh, fg = (open(os.path.join(OUT, f"{name}_{s}.csv"), "w", newline="", encoding="utf-8") for s in ("heads", "groups"))
        wh, wg = csv.writer(fh), csv.writer(fg)
        wh.writerow(["model", "layer", "head", "rel_depth", "attr_frac", "patch_frac", "patch_flip",
                     "attn_to_landmark", "country_rank_med", "country_top10", "n_prompts"])
        wg.writerow(["model", "k", "set", "frac", "flip", "keeps_answer_when_zeroed", "n_pairs", "heads"])
        run_model(name, a.donors, log, wh, wg)
        fh.close(); fg.close()
        rep.append(name)
        rep.append("  top heads (single-head swap, all pairs)")
        rep.append(f"  {'head':9s} {'depth':>6s} {'est':>6s} {'real':>6s} {'flip%':>6s} {'attn->lm':>9s} {'country rank':>13s}")
        with open(os.path.join(OUT, f"{name}_heads.csv"), encoding="utf-8") as f:
            for r in list(csv.DictReader(f))[:12]:
                rep.append(f"  L{r['layer']}h{r['head']:<5s} {float(r['rel_depth']):6.2f} {float(r['attr_frac']):6.2f} "
                           f"{float(r['patch_frac']):6.2f} {100*float(r['patch_flip']):6.0f} {float(r['attn_to_landmark']):9.2f} "
                           f"{r['country_rank_med']:>6s} ({r['country_top10']}/{r['n_prompts']} top10)")
        rep.append("  groups (ranked on half the prompts, tested on the other half)")
        rep.append(f"  {'k':>3s} {'top frac':>9s} {'top flip%':>10s} {'rand frac':>10s} {'rand flip%':>11s} {'zeroed: keeps answer':>22s}")
        with open(os.path.join(OUT, f"{name}_groups.csv"), encoding="utf-8") as f:
            g = list(csv.DictReader(f))
        for k in KS:
            t = [r for r in g if int(r["k"]) == k and r["set"] == "top"][0]
            rr = [r for r in g if int(r["k"]) == k and r["set"] != "top"]
            rep.append(f"  {k:3d} {float(t['frac']):9.2f} {100*float(t['flip']):10.0f} "
                       f"{st.mean(float(r['frac']) for r in rr):10.2f} {100*st.mean(float(r['flip']) for r in rr):11.0f} "
                       f"{100*float(t['keeps_answer_when_zeroed']):21.0f}%")
        rep.append("")
        open(os.path.join(OUT, "report.txt"), "w", encoding="utf-8").write("\n".join(rep) + "\n")
    log("\n" + "\n".join(rep))


if __name__ == "__main__":
    main()
