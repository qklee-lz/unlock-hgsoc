"""Fixed tile index shared by every encoder.

Input: one (N, 2) array of tissue-tile grid positions (row, col) per slide, produced by tissue detection and
fixed-size 256 px tiling at the pyramid level closest to 0.5 um/px, before any feature extraction.
Up to 1024 tiles per slide are sampled once with a fixed seed and written to index/{cohort}.pkl.
usage: python scripts/00_tile_index.py"""
import os, sys, pickle, zlib, numpy as np, openslide
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from unlock.paths import SLIDES, COORDS, INDEX

COHORTS = ["PTRC-HGSOC", "TCGA-OV"]; CAP = 1024; TARGET_MPP = 0.5; SEED = 20260820

for cohort in COHORTS:
    idx = {}
    for f in sorted(os.listdir(f"{COORDS}/{cohort}")):
        sid = f.rsplit(".", 1)[0]; svs = f"{SLIDES}/{cohort}/{sid}.svs"
        coords = np.load(f"{COORDS}/{cohort}/{f}").astype(np.int32)
        sl = openslide.OpenSlide(svs); mpp = float(sl.properties.get("openslide.mpp-x", 0.25) or 0.25)
        level = sl.get_best_level_for_downsample(max(1.0, TARGET_MPP / mpp)); sl.close()
        rng = np.random.default_rng(SEED + zlib.crc32(sid.encode()) % 100000)
        keep = np.arange(len(coords)) if len(coords) <= CAP else np.sort(rng.choice(len(coords), CAP, replace=False))
        idx[sid] = dict(svs=svs, level=level, coords=coords[keep], n_total=len(coords))
    pickle.dump(idx, open(f"{INDEX}/{cohort}.pkl", "wb"))
    print(cohort, len(idx), "slides", sum(len(m["coords"]) for m in idx.values()), "tiles")
