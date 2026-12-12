# PDC Assignment 2 (FA23-BCS-015): Food-101 classifier with automated retraining

GitHub push of data/*.csv -> Jenkins -> Kaggle (T4 x2) -> accuracy gate -> Docker Hub -> EC2.

- `split.py` per-student split (unchanged from the assignment)
- `kaggle/` training script and kernel metadata
- `app/` FastAPI service: `GET /accuracy`, `POST /predict` (field `image`)
- `scripts/` Jenkins build step and one-time helpers
- `data/` new batches (`image_id,label`)
