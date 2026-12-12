"""Make a practice batch from train.txt. Never name it batch_01 (the grader uses that name).
Usage: python3 scripts/make_test_batch.py out/train.txt data/batch_test.csv [--wrong-labels]"""
import random, sys

ids = open(sys.argv[1]).read().split()
rows = random.sample(ids, 1000)
classes = sorted({i.split("/")[0] for i in ids})
wrong = "--wrong-labels" in sys.argv
with open(sys.argv[2], "w") as f:
    f.write("image_id,label\n")
    for i in rows:
        label = i.split("/")[0]
        if wrong:
            label = random.choice([c for c in classes if c != label])
        f.write(f"{i},{label}\n")
print("wrote", sys.argv[2])
