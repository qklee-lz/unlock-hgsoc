"""Published prototype-based slide representations as baselines for PDA-MIL (re-implemented on the same frozen tiles):
  H2T  (Vu et al., Med Image Anal 2023): k-means prototypes -> composition histogram + per-prototype mean
  PANTHER (Song et al., CVPR 2024): per-slide diagonal GMM initialised at global prototypes -> [pi, mu] (EM, 3 iters)
Prototypes are fitted on TRAINING-fold tiles only (PCA-64 space, fitted on training tiles); readout = logistic regression
with C chosen by inner grouped CV. usage: python scripts/04_prototypes.py <bb> <task resp|tissue> <cohort> [tiles]"""
import os, sys, json, numpy as np, pandas as pd, torch, warnings
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from unlock.paths import FEATS, LABELS as LAB, OUT as _OUT
OUT = f"{_OUT}/proto"
os.makedirs(OUT, exist_ok=True); PART_SEEDS = [42, 2026, 1, 2, 3, 4, 5, 6, 7, 8]; CS = np.logspace(-4, 1, 6); K = 16; DP = 64
bb, task, cohort = sys.argv[1], sys.argv[2], sys.argv[3]; tiles = int(sys.argv[4]) if len(sys.argv) > 4 else 0
if task == "tissue": cohort = "PTRC-HGSOC"
df = pd.read_csv(f"{LAB}/{cohort}/labels.csv")
if cohort == "PTRC-HGSOC":
    ext = pd.read_csv(f"{LAB}/PTRC-HGSOC/labels_extended.csv"); df = df.merge(ext[["slide_id", "tumor_type"]], on="slide_id", how="left")
df = df[[os.path.exists(f"{FEATS}/{bb}/{cohort}/{s}.pt") for s in df.slide_id]].reset_index(drop=True)
y = (df.tumor_type == "Metastatic").astype(int).values if task == "tissue" else (1 - df.label.values).astype(int)
pat = df.case_id.astype(str).values; rng = np.random.default_rng(12345); bags = []
for s in df.slide_id:
    f = torch.load(f"{FEATS}/{bb}/{cohort}/{s}.pt", map_location="cpu", weights_only=False)["features"].float()
    if tiles and len(f) > tiles: f = f[np.sort(rng.choice(len(f), tiles, replace=False))]
    bags.append(f.cuda())


def kmeans(X, k, it=50, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed); C = X[torch.randperm(len(X), generator=g)[:k].to(X.device)].clone()
    for _ in range(it):
        a = torch.cdist(X, C).argmin(1)
        for j in range(k):
            m = a == j
            if m.any(): C[j] = X[m].mean(0)
    return C


def reps(tr):
    T = torch.cat([bags[i][torch.randperm(len(bags[i]), device="cuda")[:256]] for i in tr])
    mu = T.mean(0); U, S, V = torch.pca_lowrank(T - mu, q=DP, center=False); W = V[:, :DP]
    C = kmeans((T - mu) @ W, K); var0 = (((T - mu) @ W)[:, None, :] - C[None]).pow(2).mean((0)).clamp_min(1e-3)
    H, P = [], []
    for b in bags:
        z = (b - mu) @ W; d = torch.cdist(z, C); a = d.argmin(1)
        hist = torch.bincount(a, minlength=K).float() / len(z)
        m = torch.stack([z[a == j].mean(0) if (a == j).any() else C[j] for j in range(K)])
        H.append(torch.cat([hist, (m - C).flatten()]).cpu().numpy())
        pi, mk, vk = torch.full((K,), 1.0 / K, device="cuda"), C.clone(), var0.clone()    # PANTHER-style EM
        for _ in range(3):
            ll = -0.5 * (((z[:, None, :] - mk[None]) ** 2) / vk[None] + vk.log()[None]).sum(-1) + pi.log()[None]
            r = torch.softmax(ll, 1); nk = r.sum(0).clamp_min(1e-6)
            pi = nk / len(z); mk = (r.t() @ z) / nk[:, None]; vk = ((r.t() @ (z ** 2)) / nk[:, None] - mk ** 2).clamp_min(1e-3)
        P.append(torch.cat([pi, mk.flatten()]).cpu().numpy())
    return np.stack(H), np.stack(P)


def fit_nested(Xtr, ytr, gtr, Xte):
    best, bc = -1, CS[0]
    for C in CS:
        a = []
        for itr, iva in StratifiedGroupKFold(3, shuffle=True, random_state=0).split(Xtr, ytr, gtr):
            if len(set(ytr[iva])) < 2: continue
            sc = StandardScaler().fit(Xtr[itr]); m = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(sc.transform(Xtr[itr]), ytr[itr])
            a.append(roc_auc_score(ytr[iva], m.predict_proba(sc.transform(Xtr[iva]))[:, 1]))
        if a and np.mean(a) > best: best, bc = np.mean(a), C
    sc = StandardScaler().fit(Xtr); m = LogisticRegression(C=bc, max_iter=3000, class_weight="balanced").fit(sc.transform(Xtr), ytr)
    return m.predict_proba(sc.transform(Xte))[:, 1]


recs = []; up = np.array(sorted(set(pat))); py = np.array([y[pat == p].max() for p in up])
for ps in PART_SEEDS:
    for f, (a_, b_) in enumerate(StratifiedKFold(3, shuffle=True, random_state=ps).split(up, py)):
        A = set(up[a_]); tr = np.array([p in A for p in pat]).nonzero()[0]; te = np.array([p not in A for p in pat]).nonzero()[0]
        torch.manual_seed(ps * 10 + f); H, P = reps(tr)
        for nm, X in (("h2t", H), ("panther", P)):
            s = fit_nested(X[tr], y[tr], pat[tr], X[te]); recs.append(dict(agg=nm, part=ps, fold=f, test_auc=roc_auc_score(y[te], s), idx=te.tolist(), s=s.tolist()))
    print(bb, task, cohort, ps, {k: round(np.mean([r["test_auc"] for r in recs if r["agg"] == k]) * 100, 1) for k in ("h2t", "panther")}, flush=True)
json.dump(dict(slide_id=df.slide_id.tolist(), case_id=pat.tolist(), y=y.tolist(), recs=recs), open(f"{OUT}/{task}__{cohort}__t{tiles}__{bb}.json", "w"))
print("DONE", flush=True)