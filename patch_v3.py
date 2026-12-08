"""J-lens v3: is the bridge concept causal?

Two-hop prompts of one template ("The capital of the country where <landmark>
stands is"). For a target prompt T (Eiffel -> France -> Paris) and a donor D
(Colosseum -> Italy -> Rome), intervene on T's residual stream at ONE layer, at
the LAST token only, and see whether the model's answer moves from Paris to Rome.

Methods (each at every layer):
  full      replace T's whole last-token residual with D's. Upper bound: tells
            where the information lives, not what it is.
  jlens@a   move T's residual only along the lens direction for (D country minus
            T country): the direction in h whose J-lens readout raises "Italy"
            and lowers "France". a=1 sets the component to D's value; a=2,4 push
            further along the same line.
  raw@4     same displacement size as jlens@4, along the plain logit-lens
            direction (no J). Tests whether J matters.
  rand@4    same displacement size, random direction. Null control.

Score per run: frac = (d - d0) / (dD - d0), where d = logit(D answer) -
logit(T answer) at the output, d0 = unpatched T, dD = the same difference on
the donor prompt's own run. 0 = no effect, 1 = behaves like the donor.
flip = top token became D's answer.

Only the last token is changed, so the prefix is run once and cached; each
intervention is a one-token forward.

Outputs (results_v3/): <model>_runs.csv, report.txt
Usage: venv\\Scripts\\python.exe -u patch_v3.py [--models ...] [--donors 4]
"""
import argparse, copy, csv, os, statistics as st, sys, time
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import torch, transformers, jlens

ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS = ["Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B", "Qwen3-14B"]
GPU_OK = {"Qwen3-1.7B", "Qwen3-4B"}
OUT = os.path.join(ROOT, "results_v3")

T = "Fact: The capital of the country where {} is"
ITEMS = [  # id, landmark clause, country variants, answer variants
    ("eiffel",    "the Eiffel Tower stands",          [" France", "法国"],        [" Paris"]),
    ("colosseum", "the Colosseum stands",             [" Italy", "意大利"],       [" Rome"]),
    ("pyramid",   "the Great Pyramid of Giza stands", [" Egypt", "埃及"],         [" Cairo"]),
    ("kangaroo",  "kangaroos live in the wild",       [" Australia", "澳大利亚"], [" Canberra"]),
    ("mounties",  "the Mounties ride",                [" Canada", "加拿大"],      [" Ottawa"]),
    ("acropolis", "the Acropolis stands",             [" Greece", "希腊"],        [" Athens"]),
    ("greatwall", "the Great Wall stands",            [" China", "中国"],         [" Beijing"]),
    ("sushi",     "sushi originated",                 [" Japan", "日本"],         [" Tokyo"]),
    ("brandenburg", "the Brandenburg Gate stands",    [" Germany", "德国"],       [" Berlin"]),
    ("redsquare", "Red Square is located",            [" Russia", "俄罗斯"],      [" Moscow"]),
]
ALPHAS = [1, 2, 4]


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
        self.W = self.lm._lm_head.weight.float()            # [V, d]
        self.g = self.lm._final_norm.weight.float()         # [d]
        self.patch = None                                    # (layer, delta[d]) or (layer, None, full[d])

    def _hook(self, i):
        def hook(mod, inp, out):
            if self.patch is None or self.patch[0] != i:
                return None
            h = out if torch.is_tensor(out) else out[0]
            _, delta, full = self.patch
            if full is not None:
                h[0, -1] = full.to(h.dtype)
            else:
                h[0, -1] = (h[0, -1].float() + delta).to(h.dtype)
            return out
        return hook

    def install(self):
        self.handles = [l.register_forward_hook(self._hook(i)) for i, l in enumerate(self.layers)]

    @torch.no_grad()
    def prepare(self, prompt):
        """Full run (records last-token residual at every layer), plus prefix cache."""
        ids = self.lm.encode(prompt)
        rec = {}
        hs = [l.register_forward_hook(lambda m, i_, o, k=k: rec.__setitem__(
            k, (o if torch.is_tensor(o) else o[0])[0, -1].float().clone())) for k, l in enumerate(self.layers)]
        logits = self.hf(input_ids=ids).logits[0, -1].float()
        for h in hs:
            h.remove()
        pre = self.hf(input_ids=ids[:, :-1], use_cache=True).past_key_values
        return {"ids": ids, "res": rec, "logits": logits, "cache": pre}

    @torch.no_grad()
    def last(self, run, patch):
        self.patch = patch
        cache = copy.deepcopy(run["cache"])
        out = self.hf(input_ids=run["ids"][:, -1:], past_key_values=cache, use_cache=True)
        self.patch = None
        return out.logits[0, -1].float()

    def direction(self, layer, ids_a, ids_b, use_j=True):
        """Direction in the layer-`layer` residual that raises tokens a over b
        in the (J-)lens readout (final norm gain folded in, RMS scale ignored)."""
        u = self.W[ids_a].mean(0) - self.W[ids_b].mean(0)
        v = self.g * u
        if use_j:
            J = self.lens.jacobians[layer].to(v.device)
            v = J.T @ v       # readout is (J h); d/dh of u.(J h) = J^T u
        return v / v.norm()


def run_model(name, n_donors, log, w):
    t0 = time.time()
    hf, tok, lens, dev = load(name)
    m = Model(hf, tok, lens, dev)
    m.W, m.g = m.W.to(dev), m.g.to(dev)
    m.install()
    layers = sorted(lens.source_layers)
    log(f"\n== {name}: {m.n} layers, lens on {len(layers)}, {dev}, load {time.time()-t0:.0f}s")

    runs, good = {}, []
    for pid, clause, cv, av in ITEMS:
        r = m.prepare(T.format(clause))
        r["ans"] = first_ids(tok, av)[0]
        r["cty"] = single_ids(tok, cv) or first_ids(tok, cv)[:1]
        top = int(r["logits"].argmax())
        ok = top == r["ans"]
        log(f"  {pid:11s} says {tok.decode([top])!r:12s} {'ok' if ok else 'MISS (dropped)'}")
        runs[pid] = r
        if ok:
            good.append(pid)

    # sanity: one-token cached run reproduces the full run
    p0 = good[0] if good else ITEMS[0][0]
    err = (m.last(runs[p0], None) - runs[p0]["logits"]).abs().max().item()
    log(f"  cache check: max |logit diff| = {err:.4f}")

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
            dD = (dr["logits"][a_d] - dr["logits"][a_t]).item()
            span = dD - d0
            for L in layers:
                h_t, h_d = tr["res"][L].to(dev), dr["res"][L].to(dev)
                dj = m.direction(L, dr["cty"], tr["cty"], True)
                dr_ = m.direction(L, dr["cty"], tr["cty"], False)
                rnd = torch.randn(h_t.shape[0], generator=gen).to(dev)
                rnd = rnd / rnd.norm()
                shift = ((h_d - h_t) @ dj).item()          # donor minus target along lens dir
                tests = [("full", 1, (L, None, h_d))]
                for a in ALPHAS:
                    tests.append((f"jlens", a, (L, a * shift * dj, None)))
                mag = 4 * abs(shift)
                tests.append(("raw", 4, (L, mag * dr_, None)))
                tests.append(("rand", 4, (L, mag * rnd, None)))
                for meth, a, patch in tests:
                    lg = m.last(tr, patch)
                    d = (lg[a_d] - lg[a_t]).item()
                    top = int(lg.argmax())
                    p = torch.softmax(lg, 0)
                    rows.append([name, tid, did, L, round(L / (m.n - 1), 3), meth, a,
                                 round((d - d0) / span, 4) if abs(span) > 1e-6 else "",
                                 int(top == a_d), round(p[a_d].item(), 4), round(p[a_t].item(), 4),
                                 tok.decode([top]), round(shift, 3)])
        log(f"  {tid:11s} done ({len(donors)} donors, {time.time()-t0:.0f}s)")
    w.writerows(rows)

    for h in m.handles:
        h.remove()
    del hf, m
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rows, len(good)


def summarize(name, rows, n_good):
    """Per method: mean frac and flip rate by layer; best layer."""
    by = {}
    for r in rows:
        key = (r[5], r[6])
        by.setdefault(key, {}).setdefault(r[3], []).append((r[7], r[8], r[4]))
    out = {}
    for key, per in by.items():
        best = None
        prof = []
        for L in sorted(per):
            fr = [x[0] for x in per[L] if x[0] != ""]
            mf = st.mean(fr) if fr else 0
            fl = st.mean(x[1] for x in per[L])
            prof.append((L, per[L][0][2], mf, fl))
            if best is None or fl > best[3] or (fl == best[3] and mf > best[2]):
                best = prof[-1]
        out[key] = (best, prof)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--donors", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    logf = open(os.path.join(OUT, "run.log"), "a", encoding="utf-8")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n"); logf.flush()

    log(f"torch {torch.__version__} | transformers {transformers.__version__} | "
        f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}")
    rep = ["J-lens v3: last-token interventions, capital template",
           "frac = share of the way from target answer to donor answer (logit diff); flip = donor answer became top-1.",
           "Best layer = layer with the highest flip rate for that method.", ""]
    for name in a.models.split(","):
        with open(os.path.join(OUT, f"{name}_runs.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["model", "target", "donor", "layer", "rel_depth", "method", "alpha",
                        "frac", "flip", "p_donor_ans", "p_target_ans", "top1", "lens_shift"])
            rows, n_good = run_model(name, a.donors, log, w)
        s = summarize(name, rows, n_good)
        rep.append(f"{name}  ({n_good} prompts answered correctly, {len(rows)} runs)")
        rep.append(f"  {'method':10s} {'best layer':>10s} {'depth':>6s} {'flip%':>6s} {'frac':>6s}   flip% by depth (every ~10%)")
        for key in sorted(s, key=lambda k: (k[0] != 'full', k[0], k[1])):
            (L, dep, mf, fl), prof = s[key]
            spark = " ".join(f"{int(round(100*p[3])):3d}" for p in prof[::max(1, len(prof)//10)])
            rep.append(f"  {key[0]+'@'+str(key[1]):10s} {L:10d} {dep:6.2f} {100*fl:6.0f} {mf:6.2f}   {spark}")
        rep.append("")
        open(os.path.join(OUT, "report.txt"), "w", encoding="utf-8").write("\n".join(rep) + "\n")
    log("\n" + "\n".join(rep))


if __name__ == "__main__":
    main()
