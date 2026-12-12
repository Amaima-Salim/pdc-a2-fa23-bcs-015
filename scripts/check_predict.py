"""Imitates the grader. Run in a Kaggle notebook (Internet ON, Food-101 added).
Set URL, then paste this whole file into one cell."""
import glob, random, requests

URL = "http://YOUR_ELASTIC_IP:8000"

meta = glob.glob("/kaggle/input/**/meta/classes.txt", recursive=True)[0]
root = meta.rsplit("/meta/", 1)[0]
classes = open(meta).read().split()
per = {c: [] for c in classes}
for name in ("train.txt", "test.txt"):
    for line in open(f"{root}/meta/{name}").read().split():
        per[line.split("/")[0]].append(line)
test = []
for ci, c in enumerate(sorted(classes)):
    ids = sorted(per[c])
    random.Random(1573371535 * 1000 + ci).shuffle(ids)
    test += ids[round(len(ids) * 0.7):round(len(ids) * (0.7 + 0.2))]

reported = requests.get(URL + "/accuracy", timeout=30).json()
print(reported)
sample = random.sample(test, 200)
ok = 0
for i in sample:
    with open(f"{root}/images/{i}.jpg", "rb") as f:
        r = requests.post(URL + "/predict", files={"image": f}, timeout=60).json()
    ok += r["label"] == i.split("/")[0]
acc = ok / 200
print(f"/predict accuracy {acc:.3f}, reported {reported['accuracy']}")
print("PASS" if acc >= 0.65 and abs(acc - reported["accuracy"]) <= 0.08 else "FAIL")
