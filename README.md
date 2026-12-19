# unlock-hgsoc

UNLOCK: a controlled whole-slide evaluation of pathology foundation models for tissue classification and platinum response in high-grade serous ovarian cancer. Sixteen frozen encoders (nine pathology, seven general-vision) are applied to the same tiles; nine multiple-instance aggregators, including PDA-MIL, share the same bags, patient-level partitions and inner-loop tuning.

## Setup

```bash
pip install -r requirements.txt
```

Set paths in `config.yaml`. Encoder weights are loaded from the Hugging Face Hub or timm (gated pathology models require access granted by the model owners).

## Data layout

```
slides_root/{PTRC-HGSOC,TCGA-OV}/{slide_id}.svs   TCIA PTRC-HGSOC and GDC TCGA-OV H&E
coords_root/{cohort}/{slide_id}.npy               tissue tile grid (row, col), 256 px at ~0.5 um/px
labels_root/{cohort}/labels.csv                   slide_id, case_id, label (1 = sensitive, 0 = refractory/resistant)
labels_root/PTRC-HGSOC/labels_extended.csv        slide_id, cohort (centre), tumor_type (Primary/Metastatic)
```

TCGA-OV tissue source site, sample type and preparation are parsed from the slide barcode.

## Run

```bash
python scripts/00_tile_index.py                    # fixed tile subset (<=1024 per slide) shared by all encoders
python scripts/01_extract_features.py uni2         # frozen tile embeddings (GPU), one encoder per call
python scripts/02_mil.py --bb uni2 --task resp --cohort PTRC-HGSOC --aggs mean,abmil,pdamil   # MIL (GPU)
python scripts/03_probes.py uni2                   # linear probes, metadata, stacked and metadata-adjusted models
python scripts/04_prototypes.py uni2 resp PTRC-HGSOC   # H2T and PANTHER baselines (GPU)
python scripts/05_summarise.py                     # tables: bootstrap intervals, mixed models, permutation nulls
```

`scripts/run_all.sh` lists every configuration reported in the paper (main benchmark, tissue classification, within-stratum, leave-one-centre-out, tile budget, permutation nulls).

## Protocol

- Partitions: stratified three-fold splits grouped by patient, seeds `42, 2026, 1, ..., 8` (`PART_SEEDS`); all slides of a patient stay in one fold.
- Tuning: learning rate (1e-4, 5e-4) and epoch (<=30, every 2 epochs) selected on an inner 25% patient split of the training fold; the held-out fold is used only for reporting. Probes select C over 1e-4 ... 10 by inner patient-grouped CV.
- Model components: `unlock/encoders.py` (16 encoders), `unlock/aggregators.py` (mean, max, ABMIL, gated ABMIL, CLAM-SB, TransMIL, DSMIL, DTFD-MIL, PDA-MIL; shared 256-d input projection).

Results are written to `work_root/results/`.

## License

MIT (see `LICENSE`). Pretrained encoder weights remain under the licenses of their owners.
