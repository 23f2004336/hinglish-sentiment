# Results

All scores are **Macro F1 on the test split** (8,538 rows, of which 485 are tagged Hinglish).
The test set was scored once per model, after picking the best epoch on validation.

| Model | Overall | Hinglish | English | Where the number comes from |
|---|---|---|---|---|
| TF-IDF + Logistic Regression | 0.817 | 0.518 | 0.826 | `notebooks/01-eda-baseline.ipynb` (baseline cell output) |
| mBERT (3 epochs) | 0.847 | 0.630 | 0.855 | Earlier run, before the training code moved into `src/`. Its output is not kept in this repo. |
| MuRIL (2 epochs, seed 42) | 0.847 | 0.624 | 0.856 | `notebooks/03-error-analysis.ipynb`, which loads `Shrishti03/hinglish-sentiment-muril` from the Hub and scores it |

The same numbers are in [`metrics.json`](metrics.json).

## Files

- `confusion_matrix.png`: MuRIL on the Hinglish test slice (485 rows). Made in `03-error-analysis.ipynb`.
- `metrics.json`: the table above plus per-class Hinglish recall for MuRIL.

## Per-class recall, MuRIL, Hinglish test slice

| Class | Recall |
|---|---|
| Negative | 0.49 |
| Neutral | 0.86 |
| Positive | 0.45 |

## Notes

- `02-finetune.ipynb` trains MuRIL and pushes it to the Hub. Its old outputs were from a 1-epoch smoke test on 3,000
  rows (0.319 Macro F1) and were cleared so they are not mistaken for the final model.
- mBERT and MuRIL are within 0.006 of each other on Hinglish. With 485 rows that gap is noise, so treat them as tied.
