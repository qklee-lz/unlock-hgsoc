"""Paths read from config.yaml (repository root)."""
import os, yaml

_cfg = yaml.safe_load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.yaml")))
SLIDES = _cfg["slides_root"]      # {SLIDES}/{cohort}/{slide_id}.svs
COORDS = _cfg["coords_root"]      # {COORDS}/{cohort}/{slide_id}.npy  (N, 2) tile grid (row, col)
LABELS = _cfg["labels_root"]      # {LABELS}/{cohort}/labels.csv
WORK = _cfg["work_root"]
INDEX, FEATS, OUT = f"{WORK}/index", f"{WORK}/feats", f"{WORK}/results"
for _d in (INDEX, FEATS, OUT): os.makedirs(_d, exist_ok=True)
