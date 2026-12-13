"""Compare the masking effect by current-frame other-vehicle footprint (Train only)."""
from pathlib import Path
from zipfile import ZipFile
import io
import json
import sys

import numpy as np
from sklearn.metrics import average_precision_score
from compare_cv import ROOT, BASE, read, require, records

RUN = ROOT / "ab01-mask-others"
CACHE = RUN / "occupancy_train.json"


def measure():
    import hashlib
    hashes = read(RUN / "run.json")["manifests_sha256"]
    counts = {}
    for i in range(40):
        path = Path("data/bev_sequences") / f"train_{i:05d}.zip"
        with ZipFile(path) as zipfile:
            raw = zipfile.read("manifest.json")
            require(hashlib.sha256(raw).hexdigest() == hashes[path.name], "manifest mismatch")
            manifest = json.loads(raw)
            require(manifest["channels"][-1] == "other_vehicles", "unexpected channels")
            for r in manifest["samples"]:
                key = r["sample_id"]
                require(r["split"] == "train" and key not in counts, "invalid Train ID")
                with np.load(io.BytesIO(zipfile.read(r["member"])), allow_pickle=False) as arrays:
                    mask = arrays["cars_20cm"][-1, 2]
                    counts[key] = int(np.bitwise_count(mask).sum())
    require(len(counts) == 117502, "incomplete Train coverage")
    with CACHE.open("x", encoding="utf8") as out:
        json.dump(counts, out)
    print(len(counts), np.quantile(list(counts.values()), [0, .25, .5, .75, 1]))


def compare():
    counts = read(CACHE)
    cutoff = float(np.median(list(counts.values())))
    data = {"median_pixels": cutoff, "median_m2": cutoff * .04}
    for name, run in (("all", BASE), ("masked", RUN)):
        rows = [r for i in range(1, 6) for r in records(run / f"fold-{i}" / "predictions.csv")]
        require(len(rows) == len(counts) and {r["sample_id"] for r in rows} == counts.keys(), "ID mismatch")
        high = np.array([counts[r["sample_id"]] > cutoff for r in rows])
        scores = np.array([float(r["score"]) for r in rows])
        y = np.array([int(r["label"]) for r in rows])
        hit = scores >= np.array([float(r["threshold"]) for r in rows])
        data[name] = {}
        for label, subset in (("low", ~high), ("high", high)):
            positive = subset & (y == 1)
            data[name][label] = dict(n=int(subset.sum()), positives=int(positive.sum()),
                                     found=int(hit[positive].sum()), recall=float(hit[positive].mean()),
                                     ap=float(average_precision_score(y[subset], scores[subset])))
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    if sys.argv[1:] == ["--measure"]:
        measure()
    else:
        compare()
