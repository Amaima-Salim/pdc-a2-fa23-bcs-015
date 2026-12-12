"""Kaggle training script (GPU T4 x2).
First run (no model.pt in the checkpoint dataset): full training on train.txt.
Later runs: 5 more epochs on the new batch + 30,000 random train.txt images.
Kaggle uploads only this file, so split() is copied here unchanged from split.py
and Jenkins writes the three values below before each push."""
import csv, hashlib, json, os, random, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms as T

MODEL_VERSION = "build-0"
BATCH_NAME = "none"
BATCH_HASH = ""

STUDENT_ID = "FA23-BCS-015"
SEED, TRAIN_FRAC, TEST_FRAC = 1573371535, 0.7, 0.2

INPUT = os.environ.get("INPUT_DIR", "/kaggle/input")
OUT = Path(os.environ.get("OUT_DIR", "/kaggle/working"))
SMOKE = os.environ.get("SMOKE") == "1"          # tiny CPU test only
BATCH_SIZE = 4 if SMOKE else 128                # total, split across the GPUs
WORKERS = 0 if SMOKE else os.cpu_count()
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def split(seed, food_dir, tr=0.70, te=0.20):
    meta = Path(food_dir) / "meta"
    classes = [l.strip() for l in open(meta / "classes.txt") if l.strip()]
    per = {c: [] for c in classes}
    for name in ("train.txt", "test.txt"):              # all 1000 images per class
        for l in open(meta / name):
            if l.strip(): per[l.strip().split("/")[0]].append(l.strip())
    train, test, reserved = [], [], []
    for ci, c in enumerate(sorted(classes)):
        ids = sorted(per[c])
        random.Random(seed * 1000 + ci).shuffle(ids)    # stratified, deterministic
        a, b = round(len(ids) * tr), round(len(ids) * (tr + te))
        train += ids[:a]; test += ids[a:b]; reserved += ids[b:]
    return train, test, reserved


def find_inputs():
    """Locate the Food-101 folder, model.pt and the batch CSV without listing 101k images."""
    food = ckpt = batch = None
    for root, dirs, files in os.walk(INPUT):
        if "meta" in dirs and "images" in dirs and (Path(root) / "meta" / "classes.txt").is_file():
            food = food or Path(root)
            dirs.remove("images")
        elif "images" in dirs:
            dirs.remove("images")
        if "model.pt" in files:
            ckpt = Path(root) / "model.pt"
        if f"{BATCH_NAME}.csv" in files:
            batch = Path(root) / f"{BATCH_NAME}.csv"
    assert food, "Food-101 dataset is not attached"
    return food, ckpt, batch


def rows_hash(rows):
    return hashlib.md5("\n".join(sorted(f"{i},{l}" for i, l in rows)).encode()).hexdigest()


def read_batch(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [(r["image_id"].strip(), r["label"].strip()) for r in csv.DictReader(f)]


class Food(Dataset):
    def __init__(self, items, food, class_to_idx, tf):
        self.items, self.dir, self.c2i, self.tf = items, food / "images", class_to_idx, tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        image_id, label = self.items[i]
        img = Image.open(self.dir / f"{image_id}.jpg").convert("RGB")
        return self.tf(img), self.c2i[label]


train_tf = T.Compose([T.RandomResizedCrop(224, scale=(0.4, 1.0)), T.RandomHorizontalFlip(),
                      T.ColorJitter(0.3, 0.3, 0.3), T.ToTensor(), T.Normalize(MEAN, STD)])
# app/main.py must use exactly the same transform as this one
eval_tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize(MEAN, STD)])


class Net(nn.Module):
    """autocast lives inside forward so that every DataParallel replica uses it."""
    def __init__(self, n, pretrained):
        super().__init__()
        self.m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        self.m.fc = nn.Linear(self.m.fc.in_features, n)

    def forward(self, x):
        with torch.autocast("cuda", enabled=torch.cuda.is_available()):
            return self.m(x).float()


def build(n, device, gpus, pretrained, state=None):
    net = Net(n, pretrained)
    if state:
        net.m.load_state_dict(state)
    net = net.to(device)
    return net, (nn.DataParallel(net, device_ids=list(range(gpus))) if gpus > 1 else net)


def loader(ds, train):
    return DataLoader(ds, BATCH_SIZE, shuffle=train, num_workers=WORKERS,
                      pin_memory=True, drop_last=train)


def train(model, dl, epochs, lr, device, tag):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * len(dl), pct_start=0.15)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    for ep in range(epochs):
        model.train()
        t, total = time.time(), 0.0
        for x, y in dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
        print(f"[{tag}] epoch {ep + 1}/{epochs} loss {total / len(dl):.3f} "
              f"time {time.time() - t:.0f}s", flush=True)


@torch.no_grad()
def evaluate(model, dl, device):
    model.eval()
    ok = n = 0
    for x, y in dl:
        ok += (model(x.to(device)).argmax(1).cpu() == y).sum().item()
        n += len(y)
    return ok / n


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)
    gpus = torch.cuda.device_count()
    device = "cuda" if gpus else "cpu"
    print("GPU count:", gpus, [torch.cuda.get_device_name(i) for i in range(gpus)], flush=True)
    assert SMOKE or gpus == 2, "Run this on GPU T4 x2"

    food, ckpt_path, batch_path = find_inputs()
    train_ids, test_ids, _ = split(SEED, food, TRAIN_FRAC, TEST_FRAC)
    classes = sorted({i.split("/")[0] for i in train_ids})
    c2i = {c: k for k, c in enumerate(classes)}
    train_items = [(i, i.split("/")[0]) for i in train_ids]
    test_dl = loader(Food([(i, i.split("/")[0]) for i in test_ids], food, c2i, eval_tf), False)
    (OUT / "train.txt").write_text("\n".join(train_ids))
    (OUT / "test.txt").write_text("\n".join(test_ids))
    print(f"train={len(train_ids)} test={len(test_ids)} classes={len(classes)}")

    extra = {}
    if ckpt_path is None:
        assert BATCH_NAME == "none", "Retrain requested but the checkpoint dataset has no model.pt"
        # read every file once so that disk caching does not favour the second timing
        with ThreadPoolExecutor(32) as pool:
            list(pool.map(lambda i: len((food / "images" / f"{i}.jpg").read_bytes()), train_ids))
        train_dl = loader(Food(train_items, food, c2i, train_tf), True)
        seconds = {}
        for n in ([1, 2] if gpus == 2 else [1]):
            _, m = build(len(classes), device, n, not SMOKE)
            t = time.time()
            train(m, train_dl, 1, 1e-4, device, f"timing {n} GPU")
            seconds[n] = time.time() - t
        extra = {"epoch_seconds_1gpu": round(seconds[1], 1)}
        if 2 in seconds:
            extra["epoch_seconds_2gpu"] = round(seconds[2], 1)
            extra["speedup"] = round(seconds[1] / seconds[2], 2)
        print("TIMING", extra, flush=True)
        # 15-20 epochs, aiming for about 55 minutes
        epochs = 1 if SMOKE else max(15, min(20, round(3300 / seconds[2])))
        start = time.time()
        net, model = build(len(classes), device, gpus, not SMOKE)
        train(model, train_dl, epochs, 3e-4, device, "first run")
        acc = evaluate(model, test_dl, device)
        train_gpus = gpus
        train_minutes = round((time.time() - start) / 60, 1)
    else:
        assert batch_path, f"{BATCH_NAME}.csv not found in the batch dataset"
        rows = read_batch(batch_path)
        assert rows_hash(rows) == BATCH_HASH, "Kaggle mounted a different version of the batch"
        start = time.time()
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        assert ck["classes"] == classes
        test_set = set(test_ids)
        batch_items = [(i.removesuffix(".jpg"), l) for i, l in rows]
        batch_items = [r for r in batch_items if r[0] not in test_set]   # never train on test
        rng = random.Random(BATCH_HASH)
        old = rng.sample(train_items, min(30000, len(train_items)))
        items = batch_items + old
        print(f"retrain: {len(batch_items)} batch rows + {len(old)} old images")
        net, model = build(len(classes), device, gpus, False, ck["state"])
        epochs = 1 if SMOKE else 5
        train(model, loader(Food(items, food, c2i, train_tf), True), epochs, 3e-5, device, "retrain")
        acc = evaluate(model, test_dl, device)
        train_gpus, train_minutes = ck["gpus"], ck["train_minutes"]     # first-run values
        extra["retrain_minutes"] = round((time.time() - start) / 60, 1)

    metrics = {"accuracy": round(acc, 4), "model_version": MODEL_VERSION,
               "trained_on_batch": BATCH_NAME, "gpus": train_gpus,
               "train_minutes": train_minutes, "student_id": STUDENT_ID, **extra}
    state = {k: v.cpu() for k, v in net.m.state_dict().items()}
    # old-style file: stops Kaggle from unpacking the .pt like a zip archive
    torch.save({"state": state, "classes": classes, "gpus": train_gpus,
                "train_minutes": train_minutes}, OUT / "model.pt",
               _use_new_zipfile_serialization=False)
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("METRICS", json.dumps(metrics))


if __name__ == "__main__":
    main()
