"""REST service: GET /accuracy and POST /predict."""
import io
import json
from pathlib import Path

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
from torchvision import models, transforms as T

MODEL_DIR = Path(__file__).parent / "model"
FIELDS = ["accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id"]

torch.set_num_threads(2)
metrics = json.loads((MODEL_DIR / "metrics.json").read_text())
ck = torch.load(MODEL_DIR / "model.pt", map_location="cpu", weights_only=True)
model = models.resnet50()
model.fc = torch.nn.Linear(model.fc.in_features, len(ck["classes"]))
model.load_state_dict(ck["state"])
model.eval()

# same as eval_tf in kaggle/train.py
tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

app = FastAPI()


@app.get("/accuracy")
def accuracy():
    return {k: metrics[k] for k in FIELDS}


@app.post("/predict")
def predict(image: UploadFile = File(...)):
    try:
        img = Image.open(io.BytesIO(image.file.read())).convert("RGB")
    except Exception:
        raise HTTPException(400, "not a readable image")
    with torch.inference_mode():
        prob = model(tf(img).unsqueeze(0)).softmax(1)[0]
    conf, idx = prob.max(0)
    return {"label": ck["classes"][int(idx)], "confidence": round(float(conf), 4)}
