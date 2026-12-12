# FacetRec

Code for **FacetRec: Composing Preference Facets for Sequential Recommendation**. The final Transformer layer assigns historical evidence competitively across two preference facets. Log-sum-exp combines their item scores for full-catalog ranking.

## Install and verify

```bash
git clone https://github.com/LIZESHENG13/FacetRec.git
cd FacetRec
python -m pip install -e .
facetrec-verify
```

## Project structure

```text
FacetRec/
├── facetrec/
│   ├── encoder.py        # Contextual history encoder
│   ├── model.py          # FacetRec readout and catalog scores
│   ├── data.py           # Chronological next-item splits
│   ├── train.py          # Full-catalog cross-entropy training
│   ├── train_catalog.py  # Chunked cross-entropy and SCE controls
│   ├── evaluation.py     # Full-catalog ranking metrics
│   ├── inference.py      # Optimized inference with trained weights
│   ├── ablations.py      # Component replacements
│   ├── sensitivity.py    # Facet-count controls
│   ├── controls.py       # Model variant construction
│   ├── losses.py         # Catalog objectives
│   ├── utils.py          # Seeds and result writing
│   └── verify.py         # Forward, backward, and loss checks
├── pyproject.toml
└── README.md
```

## Train and evaluate

The input is a trusted pickle containing `(item_count, history_window, user_sequences)`. Map user IDs to chronological lists of item IDs in `1..item_count`. Reserve item ID 0 for padding. The last two interactions are held out for validation and test.

```bash
facetrec-train --dataset beauty --data data/beauty.pickle \
  --variant full --output results/beauty/seed2026 --seed 2026
```

Use seeds 2026, 2027, and 2028 for three-run reporting. The trainer saves checkpoints and full-catalog Hit and NDCG metrics in the output directory. Checkpoints are selected by validation Hit@20, and evaluation masks observed history items and padding. Use `--variant encoder` for the matched encoder, `--window` for a history-length control, and `--help` for the available variants. Facet-count controls include `k1-latest`, `k1-mean`, `k4`, and `k8`. The catalog command supports `--objective exact` and `--objective sce`. Both training commands accept `--device cpu` for small runs.

The data file supplies the history window. The paper uses 50 positions for Beauty, Toys, and Sports, and 200 for Yelp.

## Inference

```python
from facetrec import FacetRec, build_history_encoder
from facetrec.inference import FacetInference

model = FacetRec(build_history_encoder(item_count, history_window))
model.load_state_dict(checkpoint["model"])
model.eval()
predictor = FacetInference(model).eval()
scores = predictor(reversed_right_padded_histories)
```

Input histories list the most recent observed item first, with trailing zeros for padding. Apply the observed-item and padding masks to scores before selecting recommendations.

## Modules

- `encoder.py` and `model.py` implement history encoding, facet readout, and item scoring.
- `data.py` and `evaluation.py` build next-item batches and compute ranking metrics.
- `controls.py`, `ablations.py`, and `sensitivity.py` define model variants.
- `losses.py` provides exact chunked and scalable cross-entropy.
- `inference.py` provides the optimized forward path for a loaded two-facet model.
