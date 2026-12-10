# FaceRec

FaceRec learns complementary preference facets from sequential item histories. The final Transformer layer assigns evidence competitively across facets. Log-sum-exp combines their item scores for catalog ranking.

## Install and verify

```bash
python -m pip install -e .
facerec-verify
```

## Train and evaluate

The input is a trusted pickle containing `(item_count, history_window, user_sequences)`. Map user IDs to chronological lists of item IDs in `1..item_count`. Reserve item ID 0 for padding. The last two interactions are held out for validation and test.

```bash
facerec-train --dataset beauty --data data/beauty.pickle \
  --variant full --output results/beauty/seed2026 --seed 2026
```

Use seeds 2026, 2027, and 2028 for three-run reporting. The trainer saves checkpoint and full-catalog Hit and NDCG metrics in the output directory. Use `--variant encoder` for the matched encoder, `--window` for a history-length control, and `--help` for the available variants. The catalog command supports `--objective exact` and `--objective sce`. Both training commands accept `--device cpu` for small runs.

## Modules

- `encoder.py` and `model.py` implement history encoding, facet readout, and item scoring.
- `data.py` and `evaluation.py` build next-item batches and compute ranking metrics.
- `controls.py`, `ablations.py`, and `sensitivity.py` define model variants.
- `losses.py` provides exact chunked and scalable cross-entropy.
- `inference.py` provides the optimized forward path for a loaded two-facet model.
