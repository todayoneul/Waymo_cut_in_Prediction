"""Experiment 6: current-velocity planes and global average pooling in one model.

Reuses train_velocity.py (velocity planes, fold-wise scaling) and train_pool.py (average pooling) without copying
them. The channel width comes from the usual --width option. With --fold 0 it runs Train 5-fold; with --final it trains
once on Train and evaluates the 12 Validation shards (Test is never read).
Usage: python scripts/bev/train_combo.py <train.py options>
"""
import hashlib
from pathlib import Path

import train
import train_velocity
from train_pool import configure

HERE = Path(__file__).resolve().parent
SOURCES = ("train_combo.py", "train_velocity.py", "train_inputs.py", "train_pool.py")


def main():
    factory = train.network
    train.Sequences = train_velocity.Motion
    train.run_fold = train_velocity.run
    train.run_final = train_velocity.run_final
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
