"""Provenance-controlled response analyses on mean-pooled frozen features (linear probes), all with the SAME nested
procedure: C chosen by inner grouped 3-fold CV on the training patients only, for image, metadata, image+metadata and
metadata-residualised image models. Patient-level 3-fold x 10 partitions; LOCO; within-tissue; permutation null.
usage: python scripts/03_probes.py <encoder>"""
import os, sys, json, numpy as np, pandas as pd, torch, warnings
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from unlock.paths import FEATS, LABELS as LAB, OUT as _OUT
OUT = f"{_OUT}/probe"
os.makedirs(OUT, exist_ok=True); os.makedirs(f"{OUT}/../meanfeat", exist_ok=True)
PART_SEEDS = [42, 2026, 1, 2, 3, 4, 5, 6, 7, 8]; CS = np.logspace(-4, 1, 6); NPERM = 100


def meta(cohort):
    df = pd.read_csv(f"{LAB}/{cohort}/labels.csv")
    if cohort == "PTRC-HGSOC":
        ext = pd.read_csv(f"{LAB}/PTRC-HGSOC/labels_extended.csv")
        df = df.merge(ext[["slide_id", "cohort", "tumor_type"]], on="slide_id", how="left"); df["site"] = df["cohort"]; df["tt"] = df.tumor_type
        mcols = ["site", "tt"]
    else:
        bc = df.slide_id.str.split("-"); df["site"] = bc.str[1]; df["stype"] = bc.str[3].str[:2]
        df["prep"] = np.where(df.slide_id.str.contains("-DX"), "FFPE", "frozen"); mcols = ["site", "prep", "stype"]
    return df, mcols


def feats(bb, cohort, df):
    cf = f"{OUT}/../meanfeat/{bb}_{cohort}.npy"
    if os.path.exists(cf): X = np.load(cf)
    else:
        X = np.stack([torch.load(f"{FEATS}/{bb}/{cohort}/{s}.pt", map_location="cpu", weights_only=False)["features"].float().mean(0).numpy()
                      for s in df.slide_id]); np.save(cf, X)
    return X


def fit_nested(Xtr, ytr, gtr, Xte):
    best, bc = -1, CS[0]
    if len(set(ytr)) < 2: return np.full(len(Xte), 0.5), np.nan
    for C in CS:
        a = []
        for itr, iva in StratifiedGroupKFold(3, shuffle=True, random_state=0).split(Xtr, ytr, gtr):
            if len(set(ytr[iva])) < 2 or len(set(ytr[itr])) < 2: continue
            sc = StandardScaler().fit(Xtr[itr]); m = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(sc.transform(Xtr[itr]), ytr[itr])
            a.append(roc_auc_score(ytr[iva], m.predict_proba(sc.transform(Xtr[iva]))[:, 1]))
        if a and np.mean(a) > best: best, bc = np.mean(a), C
    sc = StandardScaler().fit(Xtr); m = LogisticRegression(C=bc, max_iter=3000, class_weight="balanced").fit(sc.transform(Xtr), ytr)
    return m.predict_proba(sc.transform(Xte))[:, 1], bc


def resid(Xtr, Mtr, Xte, Mte):
    A = np.c_[np.ones(len(Mtr)), Mtr]; B = np.linalg.lstsq(A, Xtr, rcond=None)[0]
    return Xtr - A @ B, Xte - np.c_[np.ones(len(Mte)), Mte] @ B


def pfolds(pat, y, seed):
    up = np.array(sorted(set(pat))); py = np.array([y[pat == p].max() for p in up])
    for tr, te in StratifiedKFold(3, shuffle=True, random_state=seed).split(up, py):
        a = set(up[tr]); yield np.array([p in a for p in pat]).nonzero()[0], np.array([p not in a for p in pat]).nonzero()[0]


def run_models(X, M, y, pat, tr, te, models):
    out = {}
    if "img" in models: out["img"] = fit_nested(X[tr], y[tr], pat[tr], X[te])
    if "meta" in models: out["meta"] = fit_nested(M[tr], y[tr], pat[tr], M[te])
    if "img+meta" in models:   # stacking: cross-fitted image score (inside training) + metadata -> logistic
        oof = np.full(len(tr), 0.5)
        for a_, b_ in StratifiedGroupKFold(3, shuffle=True, random_state=1).split(X[tr], y[tr], pat[tr]):
            oof[b_] = fit_nested(X[tr][a_], y[tr][a_], pat[tr][a_], X[tr][b_])[0]
        ste = out["img"][0] if "img" in out else fit_nested(X[tr], y[tr], pat[tr], X[te])[0]
        lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
        out["img+meta"] = fit_nested(np.c_[M[tr], lg(oof)], y[tr], pat[tr], np.c_[M[te], lg(ste)])
    if "img_resid" in models:
        a, b = resid(X[tr], M[tr], X[te], M[te]); out["img_resid"] = fit_nested(a, y[tr], pat[tr], b)
    return out


bb = sys.argv[1]; R = {}
for cohort in ["PTRC-HGSOC", "TCGA-OV"]:
    df, mcols = meta(cohort)
    df = df[[os.path.exists(f"{FEATS}/{bb}/{cohort}/{s}.pt") for s in df.slide_id]].reset_index(drop=True)
    X = feats(bb, cohort, df); y = (1 - df.label.values).astype(int); pat = df.case_id.astype(str).values
    M = pd.get_dummies(df[mcols].astype(str), drop_first=False).values.astype(float)
    ALL = ["img", "meta", "img+meta", "img_resid"]; recs = []
    subsets = {"all": np.arange(len(df))}
    if cohort == "PTRC-HGSOC":
        for t in ["Primary", "Metastatic"]: subsets[t.lower()] = np.where(df.tt.str.lower() == t.lower())[0]
    else: subsets["clean"] = np.where(df.stype == "01")[0]
    for sname, ix in subsets.items():
        for ps in PART_SEEDS:
            for f, (tr, te) in enumerate(pfolds(pat[ix], y[ix], ps)):
                tr, te = ix[tr], ix[te]
                for k, (s, C) in run_models(X, M, y, pat, tr, te, ALL).items():
                    recs.append(dict(subset=sname, protocol="grouped", part=ps, fold=f, model=k, C=C, idx=te.tolist(), s=s.tolist()))
    # leave-one-site(-group)-out
    site = df.site.astype(str).values; us = pd.Series(site).value_counts()
    if len(us) > 5:      # TCGA: greedy balance sites into 5 groups
        g, load = {}, [0] * 5
        for s, n in us.items(): j = int(np.argmin(load)); g[s] = j; load[j] += n
        grp = np.array([g[s] for s in site])
    else: grp = pd.factorize(site)[0]
    for j in sorted(set(grp)):
        tr, te = np.where(grp != j)[0], np.where(grp == j)[0]
        if len(set(y[te])) < 2: continue
        for k, (s, C) in run_models(X, M, y, pat, tr, te, ["img", "img_resid", "meta"]).items():
            recs.append(dict(subset="all", protocol="loco", part=None, fold=int(j), model=k, C=C, idx=te.tolist(), s=s.tolist()))
    # permutation null (image probe, partition 42), patient labels permuted
    up = np.array(sorted(set(pat))); py = np.array([y[pat == p].max() for p in up]); null = []
    for pm in range(NPERM):
        mp = dict(zip(up, np.random.default_rng(10000 + pm).permutation(py))); yp = np.array([mp[p] for p in pat]); a = []
        for tr, te in pfolds(pat, yp, 42):
            s, _ = fit_nested(X[tr], yp[tr], pat[tr], X[te]); a.append(roc_auc_score(yp[te], s))
        null.append(float(np.mean(a)))
    R[cohort] = dict(slide_id=df.slide_id.tolist(), case_id=pat.tolist(), y=y.tolist(), site=site.tolist(),
                     tt=df.get("tt", pd.Series([""] * len(df))).astype(str).tolist(), stype=df.get("stype", pd.Series([""] * len(df))).astype(str).tolist(),
                     prep=df.get("prep", pd.Series([""] * len(df))).astype(str).tolist(), recs=recs, null=null)
    a = {k: np.mean([roc_auc_score(y[r["idx"]], r["s"]) for r in recs if r["model"] == k and r["subset"] == "all" and r["protocol"] == "grouped"]) for k in ALL}
    print(bb, cohort, {k: round(v * 100, 1) for k, v in a.items()}, "null95", round(np.percentile(null, 95) * 100, 1), flush=True)
json.dump(R, open(f"{OUT}/{bb}.json", "w")); print("DONE", flush=True)