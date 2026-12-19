"""Extract patch features with any registered backbone.

Tiles are read losslessly from the SVS at the (row, col) grid positions in
index/{cohort}.pkl (scripts/00_tile_index.py); the per-slide subset is fixed
once and shared by every backbone. No stain normalisation or augmentation.
usage: python scripts/01_extract_features.py <encoder>

Reading is done by a thread pool with a BOUNDED look-ahead: OpenSlide releases
the GIL, so threads give real parallelism, and unlike a process pool we never
ship 200 MB arrays through a pipe.
"""
import os, sys, pickle, time, argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch, torch.nn.functional as F, openslide
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from unlock.encoders import REGISTRY
from unlock.paths import INDEX, FEATS
COHORTS = ["TCGA-OV", "PTRC-HGSOC"]
PATCH = 256
PREFETCH = 8          # slides in flight -> at most ~1.6 GB of pixels resident


def read_slide(item):
    sid, m = item
    try:
        sl = openslide.OpenSlide(m["svs"])
        ds = sl.level_downsamples[m["level"]]
        n = len(m["coords"])
        arr = np.empty((n, PATCH, PATCH, 3), np.uint8)
        for j, (r, c) in enumerate(m["coords"]):
            arr[j] = np.asarray(sl.read_region((int(c * PATCH * ds), int(r * PATCH * ds)),
                                               m["level"], (PATCH, PATCH)).convert("RGB"))
        sl.close()
        return sid, arr, ""
    except Exception as e:
        return sid, None, f"{type(e).__name__}: {e}"


def stream(items, nthreads):
    """Yield (sid, arr, err) in order, never more than PREFETCH slides resident."""
    it = iter(items)
    with ThreadPoolExecutor(nthreads) as ex:
        futs = deque()
        for _ in range(PREFETCH):
            try: futs.append(ex.submit(read_slide, next(it)))
            except StopIteration: break
        while futs:
            res = futs.popleft().result()
            try: futs.append(ex.submit(read_slide, next(it)))
            except StopIteration: pass
            yield res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    group, disp, loader = REGISTRY[a.model]
    print(f"[{a.model}] {disp} ({group})", flush=True)
    model, meta = loader()
    model = model.cuda().eval()
    S = meta["size"]
    mean = torch.tensor(meta["mean"]).view(1, 3, 1, 1).cuda()
    std = torch.tensor(meta["std"]).view(1, 3, 1, 1).cuda()
    print(f"  params {sum(p.numel() for p in model.parameters())/1e6:.1f}M  "
          f"dim {meta['dim']}  input {S}px", flush=True)

    for cohort in COHORTS:
        out = f"{FEATS}/{a.model}/{cohort}"; os.makedirs(out, exist_ok=True)
        idx = pickle.load(open(f"{INDEX}/{cohort}.pkl", "rb"))
        items = [(s, m) for s, m in idx.items() if not os.path.exists(f"{out}/{s}.pt")]
        if not items:
            print(f"  {cohort}: already done", flush=True); continue
        total = sum(len(m["coords"]) for _, m in items)
        print(f"  {cohort}: {len(items)} slides, {total} patches", flush=True)
        done, t0 = 0, time.time()
        for sid, arr, err in stream(items, a.workers):
            if arr is None:
                print(f"    ERR {sid}: {err}", flush=True); continue
            feats = []
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                for i in range(0, len(arr), a.bs):
                    x = torch.from_numpy(arr[i:i + a.bs]).cuda(non_blocking=True)
                    x = x.permute(0, 3, 1, 2).float().div_(255)
                    if S != PATCH:
                        x = F.interpolate(x, (S, S), mode="bilinear",
                                          align_corners=False, antialias=True)
                    x = (x - mean) / std
                    f = model(x)
                    if isinstance(f, (tuple, list)): f = f[0]
                    assert f.shape[1] == meta["dim"], f"dim {f.shape[1]} != {meta['dim']}"
                    feats.append(f.float().half().cpu())
            torch.save({"features": torch.cat(feats),
                        "coords": torch.from_numpy(idx[sid]["coords"])}, f"{out}/{sid}.pt")
            done += len(arr)
            if done % 20000 < len(arr):
                r = done / max(time.time() - t0, 1e-9)
                print(f"    {done}/{total}  {r:.0f} img/s  eta {(total-done)/r/60:.1f} min",
                      flush=True)
        print(f"  {cohort}: done in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
