"""UNLOCK MIL experiments (one process = one backbone x task/cohort x subset x protocol x tile budget).
Every choice (learning rate, epoch, aggregator) is made on an INNER validation split of the training patients only;
the held-out fold is used for reporting only. Saves per-partition/fold slide-level test scores (05_summarise.py
computes slide- and patient-level AUROC, bootstrap intervals and mixed models).
usage: python scripts/02_mil.py --bb uni --task resp --cohort PTRC-HGSOC --aggs mean,abmil --parts 10 [--subset all|clean|ffpe_excl|primary|metastatic]
                     [--protocol grouped|loco] [--tiles 0] [--perm N] [--tag name]"""
import os, sys, json, time, argparse, numpy as np, pandas as pd, torch, torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from unlock.aggregators import REGISTRY, NEEDS_Y
from unlock.paths import FEATS, LABELS as LAB, OUT
PART_SEEDS = [42, 2026, 1, 2, 3, 4, 5, 6, 7, 8]
LRS = (1e-4, 5e-4); MAXEP = 30; EVAL_EVERY = 2


def load(bb, task, cohort, subset, tiles, dev):
    if task == "tissue": cohort = "PTRC-HGSOC"
    df = pd.read_csv(f"{LAB}/{cohort}/labels.csv")
    if cohort == "PTRC-HGSOC":
        ext = pd.read_csv(f"{LAB}/PTRC-HGSOC/labels_extended.csv")
        df = df.merge(ext[["slide_id", "cohort", "tumor_type"]], on="slide_id", how="left"); df["site"] = df["cohort"]
    else:
        bc = df.slide_id.str.split("-")
        df["site"] = bc.str[1]; df["stype"] = bc.str[3].str[:2]; df["prep"] = np.where(df.slide_id.str.contains("-DX"), "FFPE", "frozen")
    d = f"{FEATS}/{bb}/{cohort}"
    df = df[[os.path.exists(f"{d}/{s}.pt") for s in df.slide_id]].reset_index(drop=True)
    if subset == "clean": df = df[df.stype == "01"].reset_index(drop=True)                      # drop normal (11) + recurrent (02)
    if subset == "clean_frozen": df = df[(df.stype == "01") & (df.prep == "frozen")].reset_index(drop=True)
    if subset in ("primary", "metastatic"): df = df[df.tumor_type.str.lower() == subset].reset_index(drop=True)
    rng = np.random.default_rng(12345); bags = []
    for s in df.slide_id:
        f = torch.load(f"{d}/{s}.pt", map_location="cpu", weights_only=False)["features"]
        if tiles and len(f) > tiles: f = f[np.sort(rng.choice(len(f), tiles, replace=False))]
        bags.append(f.to(device=dev, dtype=torch.float32))
    y = (df.tumor_type == "Metastatic").astype(int).values if task == "tissue" else (1 - df.label.values).astype(int)
    return cohort, df, bags, y


def pat_folds(df, y, seed):
    pat = df.case_id.astype(str).values; up = np.array(sorted(set(pat))); py = np.array([y[pat == p].max() for p in up])
    for tr, te in StratifiedKFold(3, shuffle=True, random_state=seed).split(up, py):
        a, b = set(up[tr]), set(up[te])
        yield np.array([i for i, p in enumerate(pat) if p in a]), np.array([i for i, p in enumerate(pat) if p in b])


def loco_folds(df):
    s = df.site.astype(str).values
    for v in sorted(set(s)): yield np.where(s != v)[0], np.where(s == v)[0]


def inner(df, y, tr, seed):
    pat = df.case_id.astype(str).values[tr]; up = np.array(sorted(set(pat))); py = np.array([y[tr][pat == p].max() for p in up])
    a, b = train_test_split(up, test_size=0.25, stratify=py, random_state=seed); a, b = set(a), set(b)
    return tr[[p in a for p in pat]], tr[[p in b for p in pat]]


def scores(m, bags, idx):
    m.eval(); s = np.zeros(len(idx))
    with torch.no_grad():
        for j, i in enumerate(idx): s[j] = torch.sigmoid(m(bags[i])[0]).item()
    m.train(); return s


def sauc(y, s):
    try: return roc_auc_score(y, s)
    except ValueError: return np.nan


def fit_tuned(agg, bags, y, itr, iva, te, seed, dev):
    """grid over LRS; checkpoint every EVAL_EVERY epochs; pick (lr, epoch) by inner-val AUC (ties -> earlier)."""
    best = (-1, None, None, None)
    for lr in LRS:
        torch.manual_seed(seed); np.random.seed(seed)
        m = REGISTRY[agg](bags[0].shape[1]).to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, MAXEP * len(itr))
        npos = max(int(y[itr].sum()), 1); nneg = max(len(itr) - npos, 1); wp, wn = len(itr) / (2 * npos), len(itr) / (2 * nneg)
        rng = np.random.default_rng(seed)
        for ep in range(1, MAXEP + 1):
            m.train()
            for i in rng.permutation(itr):
                yi = float(y[i]); logit, aux, _ = m(bags[i], y=yi) if agg in NEEDS_Y else m(bags[i])
                loss = (wp if yi > .5 else wn) * F.binary_cross_entropy_with_logits(logit, torch.tensor(yi, device=dev))
                if isinstance(aux, torch.Tensor): loss = loss + 0.3 * aux
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0); opt.step(); sch.step()
            if ep % EVAL_EVERY == 0:
                v = sauc(y[iva], scores(m, bags, iva))
                if v > best[0] + 1e-9: best = (v, lr, ep, scores(m, bags, te))
    return best


ap = argparse.ArgumentParser()
ap.add_argument("--bb"); ap.add_argument("--task", default="resp"); ap.add_argument("--cohort", default="PTRC-HGSOC")
ap.add_argument("--aggs", default="mean,abmil,pdamil"); ap.add_argument("--parts", type=int, default=10)
ap.add_argument("--subset", default="all"); ap.add_argument("--protocol", default="grouped"); ap.add_argument("--tiles", type=int, default=0)
ap.add_argument("--perm", type=int, default=0); ap.add_argument("--tag", default="main")
a = ap.parse_args(); dev = "cuda"
cohort, df, bags, y0 = load(a.bb, a.task, a.cohort, a.subset, a.tiles, dev)
name = f"{a.tag}__{a.task}__{cohort}__{a.subset}__{a.protocol}__t{a.tiles}__{a.bb}__a-{a.aggs.replace(chr(44), chr(43))}"
os.makedirs(f"{OUT}/{a.tag}", exist_ok=True)
print(f"[{name}] slides={len(y0)} pos={y0.sum()} dim={bags[0].shape[1]}", flush=True)
recs = []; t0 = time.time()
perms = range(a.perm) if a.perm else [None]
for agg in a.aggs.split(","):
    for pm in perms:
        y = y0.copy()
        if pm is not None:   # permute PATIENT labels (keeps within-patient structure)
            pat = df.case_id.astype(str).values; up = np.array(sorted(set(pat))); py = np.array([y0[pat == p].max() for p in up])
            mp = dict(zip(up, np.random.default_rng(10000 + pm).permutation(py))); y = np.array([mp[p] for p in pat])
        plist = [None] if a.protocol == "loco" else PART_SEEDS[:a.parts] if pm is None else [PART_SEEDS[0]]
        for ps in plist:
            folds = loco_folds(df) if a.protocol == "loco" else pat_folds(df, y, ps)
            for f, (tr, te) in enumerate(folds):
                if len(set(y[te])) < 2: continue
                itr, iva = inner(df, y, tr, 100 + f + (ps or 0))
                vauc, lr, ep, s = fit_tuned(agg, bags, y, itr, iva, te, 7 + f, dev)
                recs.append(dict(agg=agg, perm=pm, part=ps, fold=f, lr=lr, ep=ep, val_auc=vauc, test_auc=sauc(y[te], s),
                                 idx=te.tolist(), s=s.tolist()))
        last = [r["test_auc"] for r in recs if r["agg"] == agg and r["perm"] == pm]
        print(f"  {agg:9s} perm={pm} AUC {np.nanmean(last)*100:.1f} (n={len(last)}) t={time.time()-t0:.0f}s", flush=True)
json.dump(dict(args=vars(a), cohort=cohort, slide_id=df.slide_id.tolist(), case_id=df.case_id.astype(str).tolist(), y=y0.tolist(),
               site=df.site.astype(str).tolist(), tumor_type=df.get("tumor_type", pd.Series([""] * len(df))).astype(str).tolist(),
               stype=df.get("stype", pd.Series([""] * len(df))).astype(str).tolist(), prep=df.get("prep", pd.Series([""] * len(df))).astype(str).tolist(),
               recs=recs), open(f"{OUT}/{a.tag}/{name}.json", "w"))
print("DONE", flush=True)