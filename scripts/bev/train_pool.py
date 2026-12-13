"""Train-only ablation: keep the 384-channel reduction and change only global pooling."""
import argparse
import hashlib
from pathlib import Path
import sys

import torch.nn as nn
import train


def configure(net, mode):
    if mode == "avg":
        net.max_pool = nn.AdaptiveAvgPool2d((3, 6))
    elif mode == "max":
        net.avg_pool = nn.AdaptiveMaxPool2d((3, 6))
    else:
        raise ValueError(mode)
    return net


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--pool", required=True, choices=["avg", "max"])
    cfg, cli = parser.parse_known_args()
    if any("--final".startswith(x) for x in cli if x.startswith("--")):
        parser.error("Train only")
    sys.argv[1:] = cli
    factory, save = train.network, train.save_json

    def build(*args, **kwargs):
        return configure(factory(*args, **kwargs), cfg.pool)

    def record(path, obj):
        if path.name == "run.json":
            obj["args"]["pool"] = cfg.pool
            obj["extra_sources"] = {"train_pool.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        save(path, obj)

    train.network = build
    train.save_json = record
    train.main()


if __name__ == "__main__":
    main()
