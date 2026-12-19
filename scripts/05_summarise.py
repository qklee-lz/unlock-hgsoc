"""Aggregate MIL, probe and prototype results into summary tables (markdown).
Unit of analysis: a (partition) = mean over its 3 folds of fold AUROC (slide level) and pooled patient-level AUROC.
CIs: percentile bootstrap over partitions; family contrasts via cluster bootstrap
over encoders (clusters merge UNI/UNI2, Phikon/Phikon-v2, DINO/DINOv2) and a mixed model with encoder random effect."""
import json, glob, os, sys, numpy as np, pandas as pd, warnings
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from unlock.paths import OUT as R
OUT = f"{R}/tables"; os.makedirs(OUT, exist_ok=True)
PATH = ["uni", "uni2", "virchow2", "gigapath", "hoptimus", "phikon", "phikonv2", "midnight", "lunit"]
GEN = ["resnet50", "convnext", "vitb", "swin", "dinov1", "dinov2", "mambaout"]
CLUSTER = {"uni2": "uni", "phikonv2": "phikon", "dinov2": "dinov1"}
FAM = {b: "path" for b in PATH} | {b: "gen" for b in GEN}
rng = np.random.default_rng(0)


def pauc(y, s, case):   # patient-level AUROC: mean slide score per patient
    d = pd.DataFrame(dict(y=y, s=s, c=case)).groupby("c").agg(y=("y", "max"), s=("s", "mean"))
    return roc_auc_score(d.y, d.s) if d.y.nunique() == 2 else np.nan


def load_mil(tag):
    rows = []
    for f in glob.glob(f"{R}/{tag}/*.json"):
        J = json.load(open(f)); a = J["args"]; y = np.array(J["y"]); case = np.array(J["case_id"])
        for r in J["recs"]:
            rows.append(dict(bb=a["bb"], task=a["task"], cohort=J["cohort"], subset=a["subset"], protocol=a["protocol"], tiles=a["tiles"],
                             agg=r["agg"], perm=r["perm"], part=r["part"], fold=r["fold"], val_auc=r["val_auc"], test_auc=r["test_auc"],
                             lr=r["lr"], ep=r["ep"], idx=np.array(r["idx"]), s=np.array(r["s"]), y=y, case=case))
    return pd.DataFrame(rows)


def per_part(D):
    """partition-level: mean fold AUC (slide) + pooled patient AUC (scores pooled over the 3 test folds)."""
    out = []
    for k, g in D.groupby(["bb", "cohort", "task", "subset", "protocol", "tiles", "agg", "perm", "part"], dropna=False):
        y = g.y.iloc[0]; case = g.case.iloc[0]; idx = np.concatenate(g.idx.values); s = np.concatenate(g.s.values)
        out.append(dict(zip(["bb", "cohort", "task", "subset", "protocol", "tiles", "agg", "perm", "part"], k), slide_auc=g.test_auc.mean(),
                        patient_auc=pauc(y[idx], s, case[idx]), val_auc=g.val_auc.mean()))
    return pd.DataFrame(out)


def ci(x, B=2000):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) == 0: return (np.nan,) * 3
    b = [rng.choice(x, len(x)).mean() for _ in range(B)]; return x.mean(), *np.percentile(b, [2.5, 97.5])


def fam_contrast(P, metric="slide_auc"):
    """path-minus-gen family mean; cluster bootstrap over encoder clusters + partitions."""
    M = P.groupby(["bb", "part"])[metric].mean().unstack()           # bb x part
    cl = {b: CLUSTER.get(b, b) for b in M.index}; fams = {c: FAM[b] for b, c in cl.items()}
    point = M.loc[[b for b in M.index if FAM[b] == "path"]].values.mean() - M.loc[[b for b in M.index if FAM[b] == "gen"]].values.mean()
    clusters = {}; [clusters.setdefault(cl[b], []).append(b) for b in M.index]
    pc = [c for c in clusters if fams[c] == "path"]; gc = [c for c in clusters if fams[c] == "gen"]; bs = []
    for _ in range(2000):
        cols = rng.choice(M.columns, len(M.columns))
        pp = [b for c in rng.choice(pc, len(pc)) for b in clusters[c]]; gg = [b for c in rng.choice(gc, len(gc)) for b in clusters[c]]
        bs.append(M.loc[pp, cols].values.mean() - M.loc[gg, cols].values.mean())
    return point, *np.percentile(bs, [2.5, 97.5]), np.mean(np.array(bs) <= 0)


def mixed(P, metric="slide_auc"):
    import statsmodels.formula.api as smf
    d = P.copy(); d["fam"] = d.bb.map(FAM); d["cl"] = d.bb.map(lambda b: CLUSTER.get(b, b)); d["y"] = d[metric] * 100
    try:
        m = smf.mixedlm("y ~ C(fam, Treatment('gen'))", d, groups=d["cl"], re_formula="1", vc_formula={"part": "0 + C(part)"}).fit(reml=True)
        k = [c for c in m.params.index if "path" in c][0]; lo, hi = m.conf_int().loc[k]
        return m.params[k], lo, hi, m.pvalues[k]
    except Exception as e: return (np.nan,) * 4


def fmt(t): return f"{t[0]*100:.1f} [{t[1]*100:.1f}, {t[2]*100:.1f}]" if not np.isnan(t[0]) else "—"


lines = []
def H(s): lines.append(f"\n## {s}\n")
def T(df): lines.append(df.to_markdown(index=False))

# ---------- 1. main tuned benchmark: aggregator x family, both cohorts ----------
D = load_mil("main")
if len(D):
    P = per_part(D[D.perm.isna()]); P.to_pickle(f"{OUT}/main_parts.pkl")
    for coh in sorted(P.cohort.unique()):
        H(f"Main response benchmark (inner-tuned, 10 partitions x 3 folds) — {coh}")
        rows = []
        for agg, g in P[P.cohort == coh].groupby("agg"):
            for met in ("slide_auc", "patient_auc"):
                pa = ci(g[g.bb.isin(PATH)].groupby("part")[met].mean()); ge = ci(g[g.bb.isin(GEN)].groupby("part")[met].mean())
                fc = fam_contrast(g, met); mm = mixed(g, met)
                rows.append(dict(agg=agg, metric=met, n_enc=g.bb.nunique(), path=fmt(pa), gen=fmt(ge), diff=f"{fc[0]*100:+.1f} [{fc[1]*100:+.1f}, {fc[2]*100:+.1f}]",
                                 mixed=f"{mm[0]:+.1f} [{mm[1]:+.1f}, {mm[2]:+.1f}] p={mm[3]:.2f}"))
        T(pd.DataFrame(rows))
        E = P[P.cohort == coh].groupby(["bb", "agg"]).slide_auc.mean().unstack() * 100
        H(f"Per-encoder slide AUROC (mean of 10 partitions) — {coh}"); T(E.round(1).reset_index())
        # mean pooling vs each learned aggregator: paired over (encoder, partition)
        H(f"Learned aggregator minus mean pooling, paired over encoder x partition — {coh}")
        W = P[P.cohort == coh].pivot_table(index=["bb", "part"], columns="agg", values="slide_auc"); rr = []
        for agg in (W.columns if "mean" in W.columns else []):
            if agg == "mean": continue
            d = (W[agg] - W["mean"]).dropna(); db = d.groupby(level=0).mean()
            rr.append(dict(agg=agg, delta=f"{d.mean()*100:+.1f}", ci_encoder_boot=fmt(ci(db.values)).replace(" [", " [") , enc_better=f"{(db>0).sum()}/{len(db)}"))
        T(pd.DataFrame(rr))
        # hyper-parameters chosen
        H(f"Inner-selected hyper-parameters — {coh}")
        T(D[(D.cohort == coh) & D.perm.isna()].groupby("agg").agg(lr_1e4=("lr", lambda x: f"{(x==1e-4).mean():.2f}"), ep_median=("ep", "median")).reset_index())

# ---------- 2. tissue task: each aggregator separately + inner-loop selection ----------
D = load_mil("tissue")
if len(D):
    P = per_part(D[D.perm.isna()])
    H("Metastatic vs primary (PTRC, 128 tiles, all 16 encoders) — each aggregator reported separately")
    rows = []
    for agg, g in P.groupby("agg"):
        rows.append(dict(agg=agg, n_enc=g.bb.nunique(), path=fmt(ci(g[g.bb.isin(PATH)].groupby("part").slide_auc.mean())),
                         gen=fmt(ci(g[g.bb.isin(GEN)].groupby("part").slide_auc.mean())), diff="{:+.1f} [{:+.1f}, {:+.1f}]".format(*[v*100 for v in fam_contrast(g)[:3]])))
    T(pd.DataFrame(rows))
    # inner-loop selection between ABMIL and PDA-MIL (and among all) per encoder x partition x fold, using val_auc only
    H("Aggregator chosen on inner validation only (no test peeking)")
    rr = []
    for cand in (["abmil", "pdamil"], ["mean", "abmil", "pdamil"], sorted(D["agg"].unique())):
        sel = D[D["agg"].isin(cand) & D.perm.isna()].sort_values("val_auc").groupby(["bb", "part", "fold"]).tail(1)
        orac = D[D["agg"].isin(cand) & D.perm.isna()].groupby(["bb", "part", "agg"]).test_auc.mean().unstack().max(1).groupby("bb").mean()
        s = sel.groupby(["bb", "part"]).test_auc.mean().reset_index()
        for fam, L in (("path", PATH), ("gen", GEN)):
            rr.append(dict(candidates="+".join(cand), family=fam, inner_selected=fmt(ci(s[s.bb.isin(L)].groupby("part").test_auc.mean())),
                           test_max_of_aggs_biased=f"{orac[orac.index.isin(L)].mean()*100:.1f}"))
    T(pd.DataFrame(rr))
    E = P.groupby(["bb", "agg"]).slide_auc.mean().unstack() * 100; H("Tissue task per encoder"); T(E.round(1).reset_index())

# ---------- 3. provenance-controlled MIL: LOCO, within tissue, TCGA clean ----------
for tag in ("loco", "strat"):
    D = load_mil(tag)
    if not len(D): continue
    H(f"{tag}: response AUROC")
    if tag == "loco":
        g = D.groupby(["bb", "agg", "fold"]).test_auc.mean().reset_index()
        T((g.groupby(["agg", g.bb.map(FAM)]).test_auc.agg(["mean", "std", "count"]) * [100, 100, 1]).round(1).reset_index())
        T((D.groupby(["bb", "agg"]).test_auc.mean().unstack() * 100).round(1).reset_index())
    else:
        P = per_part(D)
        T(P.groupby(["cohort", "subset", "agg"]).apply(lambda g: pd.Series(dict(path=fmt(ci(g[g.bb.isin(PATH)].groupby("part").slide_auc.mean())),
              gen=fmt(ci(g[g.bb.isin(GEN)].groupby("part").slide_auc.mean())), patient_all=fmt(ci(g.groupby("part").patient_auc.mean()))))).reset_index())

# ---------- 4. tile budget with CIs ----------
D = load_mil("tiles"); M = load_mil("main")
if len(D):
    M = M[M["agg"].isin(["mean", "abmil"]) & M.perm.isna()]
    P = pd.concat([per_part(D), per_part(M)]); H("Tile budget: path - gen family gap (cluster bootstrap CI), 0 = all tiles (<=1024)"); rr = []
    for (coh, agg, t), g in P.groupby(["cohort", "agg", "tiles"]):
        fc = fam_contrast(g); rr.append(dict(cohort=coh, agg=agg, tiles=t, gap=f"{fc[0]*100:+.1f} [{fc[1]*100:+.1f}, {fc[2]*100:+.1f}]",
                                             path=f"{g[g.bb.isin(PATH)].slide_auc.mean()*100:.1f}", gen=f"{g[g.bb.isin(GEN)].slide_auc.mean()*100:.1f}"))
    T(pd.DataFrame(rr))

# ---------- 5. permutation null for MIL ----------
D = load_mil("perm"); Mn = load_mil("main"); Tn = load_mil("tissue")
if len(D):
    H("Permutation null (patient labels shuffled), partition 42"); rr = []
    for (bb, coh, task, agg), g in D.groupby(["bb", "cohort", "task", "agg"]):
        null = g.groupby("perm").test_auc.mean().values
        ref = (Tn if task == "tissue" else Mn); r = ref[(ref.bb == bb) & (ref["agg"] == agg) & (ref.cohort == coh) & (ref.part == 42) & ref.perm.isna()].test_auc.mean()
        rr.append(dict(bb=bb, cohort=coh, task=task, agg=agg, observed=f"{r*100:.1f}", null_mean=f"{null.mean()*100:.1f}", null_95=f"{np.percentile(null,95)*100:.1f}",
                       p=f"{(1+(null>=r).sum())/(1+len(null)):.3f}"))
    T(pd.DataFrame(rr))

# ---------- 6. probes: metadata vs image under identical nested tuning ----------
F = glob.glob(f"{R}/probe/*.json")
if F:
    rows, nulls, strat = [], [], []
    for f in F:
        bb = os.path.basename(f)[:-5]; J = json.load(open(f))
        for coh, C in J.items():
            y = np.array(C["y"]); case = np.array(C["case_id"]); site = np.array(C["site"]); tt = np.array(C["tt"])
            for r in C["recs"]:
                i = np.array(r["idx"]); rows.append(dict(bb=bb, cohort=coh, subset=r["subset"], protocol=r["protocol"], model=r["model"], part=r["part"],
                                                         fold=r["fold"], auc=roc_auc_score(y[i], r["s"]) if len(set(y[i])) > 1 else np.nan))
            nulls.append(dict(bb=bb, cohort=coh, null95=np.percentile(C["null"], 95), null_mean=np.mean(C["null"])))
            # site-stratified AUROC of the image probe: AUROC within each site, averaged (removes between-site shortcut)
            for r in C["recs"]:
                if r["subset"] != "all" or r["protocol"] != "grouped" or r["model"] not in ("img", "meta", "img_resid", "img+meta"): continue
                i = np.array(r["idx"]); s = np.array(r["s"]); a = []
                for v in set(site[i]):
                    m = site[i] == v
                    if len(set(y[i][m])) > 1 and m.sum() >= 6: a.append(roc_auc_score(y[i][m], s[m]))
                strat.append(dict(bb=bb, cohort=coh, model=r["model"], part=r["part"], within_site_auc=np.mean(a) if a else np.nan))
    Pr = pd.DataFrame(rows); N = pd.DataFrame(nulls); S = pd.DataFrame(strat)
    H("Linear probes, identical nested C tuning (10 partitions): image vs metadata vs stacked vs metadata-residualised")
    G = Pr[Pr.protocol == "grouped"].groupby(["cohort", "subset", "model", "bb", "part"]).auc.mean().reset_index()
    out = G.groupby(["cohort", "subset", "model"]).apply(lambda g: pd.Series(dict(path=fmt(ci(g[g.bb.isin(PATH)].groupby("part").auc.mean())),
          gen=fmt(ci(g[g.bb.isin(GEN)].groupby("part").auc.mean())), all16=fmt(ci(g.groupby("part").auc.mean())),
          n_enc_above_meta=""))).reset_index()
    T(out)
    H("Incremental value of image over metadata (stacked img+meta minus meta), paired over partitions, per encoder")
    W = G[G.subset == "all"].pivot_table(index=["cohort", "bb", "part"], columns="model", values="auc").reset_index(); rr = []
    for (coh, bb), g in W.groupby(["cohort", "bb"]):
        d = g["img+meta"] - g["meta"]; rr.append(dict(cohort=coh, bb=bb, fam=FAM[bb], meta=f"{g.meta.mean()*100:.1f}", img=f"{g.img.mean()*100:.1f}",
              stacked=f"{g['img+meta'].mean()*100:.1f}", delta=fmt(ci(d.values)), img_resid=f"{g.img_resid.mean()*100:.1f}", img_beats_meta=bool(g.img.mean() > g.meta.mean())))
    T(pd.DataFrame(rr))
    H("Within-site AUROC (site-stratified, removes between-site shortcut)"); T(S.groupby(["cohort", "model", S.bb.map(FAM)]).within_site_auc.mean().mul(100).round(1).unstack().reset_index())
    H("LOCO probes"); T(Pr[Pr.protocol == "loco"].groupby(["cohort", "model", Pr.bb.map(FAM)]).auc.mean().mul(100).round(1).unstack().reset_index())
    H("Permutation null of the image probe (100 permutations, nested tuning)"); T(N.groupby("cohort")[["null_mean", "null95"]].mean().mul(100).round(1).reset_index())

# ---------- 7. prototype baselines vs PDA-MIL ----------
F = glob.glob(f"{R}/proto/*.json")
if F:
    rows = []
    for f in F:
        task, coh, t, bb = os.path.basename(f)[:-5].split("__"); J = json.load(open(f))
        for r in J["recs"]: rows.append(dict(bb=bb[0:], task=task, cohort=coh, agg=r["agg"], part=r["part"], auc=r["test_auc"]))
    Q = pd.DataFrame(rows); Mn = load_mil("main"); Tn = load_mil("tissue")
    ref = pd.concat([Mn[Mn["agg"].isin(["pdamil", "abmil", "mean"]) & Mn.perm.isna()].assign(task="resp"), Tn[Tn["agg"].isin(["pdamil", "abmil", "mean"]) & Tn.perm.isna()].assign(task="tissue")])
    ref = ref.groupby(["bb", "task", "cohort", "agg", "part"]).test_auc.mean().reset_index().rename(columns={"test_auc": "auc"})
    A = pd.concat([Q.groupby(["bb", "task", "cohort", "agg", "part"]).auc.mean().reset_index(), ref])
    H("PDA-MIL vs published prototype baselines (H2T, PANTHER) and ABMIL/mean, all encoders, 10 partitions")
    T(A.groupby(["task", "cohort", "agg"]).apply(lambda g: pd.Series(dict(all16=fmt(ci(g.groupby("part").auc.mean())), n_enc=g.bb.nunique()))).reset_index())

open(f"{OUT}/summary.md", "w").write("\n".join(lines)); print("\n".join(lines))