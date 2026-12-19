#!/usr/bin/env bash
# Full pipeline as used in the paper (GPU required for 01, 02 and 04).
set -e
ENC_PATH="uni uni2 virchow2 gigapath hoptimus phikon phikonv2 midnight lunit"
ENC_GEN="resnet50 convnext vitb swin dinov1 dinov2 mambaout"
AGGS=mean,max,abmil,gabmil,clamsb,dsmil,pdamil,transmil,dtfd
python scripts/00_tile_index.py
for e in $ENC_PATH $ENC_GEN; do
  python scripts/01_extract_features.py $e
  # main benchmark: response (both cohorts) and tissue classification (128 tiles)
  python scripts/02_mil.py --bb $e --task resp --cohort PTRC-HGSOC --aggs $AGGS --tag main
  python scripts/02_mil.py --bb $e --task resp --cohort TCGA-OV --aggs $AGGS --tag main
  python scripts/02_mil.py --bb $e --task tissue --aggs $AGGS --tiles 128 --tag tissue
  # within-stratum, TCGA-OV subsets and leave-one-centre-out
  for s in metastatic primary; do python scripts/02_mil.py --bb $e --cohort PTRC-HGSOC --subset $s --aggs mean,abmil --parts 3 --tag strat; done
  for s in clean clean_frozen; do python scripts/02_mil.py --bb $e --cohort TCGA-OV --subset $s --aggs mean,abmil --parts 3 --tag strat; done
  python scripts/02_mil.py --bb $e --cohort PTRC-HGSOC --protocol loco --aggs mean,abmil,pdamil,transmil --tag loco
  # linear probes (image, metadata, stacked, metadata-adjusted, within-stratum, LOCO, permutation null)
  python scripts/03_probes.py $e
  # prototype baselines (H2T, PANTHER)
  python scripts/04_prototypes.py $e resp PTRC-HGSOC; python scripts/04_prototypes.py $e resp TCGA-OV; python scripts/04_prototypes.py $e tissue PTRC-HGSOC 128
done
# tile budget (8 encoders, 3 partitions)
for e in uni2 virchow2 hoptimus phikonv2 resnet50 convnext vitb dinov2; do for t in 128 512; do
  for c in PTRC-HGSOC TCGA-OV; do python scripts/02_mil.py --bb $e --cohort $c --aggs mean,abmil --tiles $t --parts 3 --tag tiles; done
done; done
# label-permutation nulls (one partition)
for e in uni2 virchow2 resnet50; do
  for c in PTRC-HGSOC TCGA-OV; do python scripts/02_mil.py --bb $e --cohort $c --aggs mean,abmil --perm 20 --tag perm; done
  python scripts/02_mil.py --bb $e --task tissue --tiles 128 --aggs abmil,pdamil --perm 10 --tag perm
done
python scripts/05_summarise.py
