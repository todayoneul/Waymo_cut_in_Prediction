"""Experiment 6 (Train only): current-velocity planes and global average pooling in one model.

Reuses train_velocity.py (velocity planes, fold-wise scaling) and train_pool.py (average pooling) without copying
them. The channel width comes from the usual --width option. Usage: python scripts/bev/train_combo.py <train.py options>
"""
import hashlib
import sys
from pathlib import Path

import train
import train_velocity
from train_pool import configure

HERE = Path(__file__).resolve().parent
SOURCES = ("train_combo.py", "train_velocity.py", "train_inputs.py", "train_pool.py")


def main():
    if any("--final".startswith(x) for x in sys.argv[1:] if x.startswith("--")):
        raise SystemExit("Train only")
    factory = train.network
    train.Sequences = train_velocity.Motion
    train.run_fold = train_velocity.run
    train.network = lambda *args, **kwargs: configure(factory(*args, **kwargs), "avg")

    def save(path, obj):
        if path.name == "run.json":
            obj["args"]["pool"] = "avg"
            obj["velocity_planes"] = ["ref_vx", "ref_vy", "target_vx", "target_vy"]
            obj["extra_sources"] = {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in SOURCES}
        train_velocity.original_save(path, obj)

    train.save_json = save
    train.main()


if __name__ == "__main__":
    main()
