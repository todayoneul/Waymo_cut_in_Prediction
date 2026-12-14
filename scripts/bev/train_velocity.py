"""Experiment 2: pass raw current velocities through workers, scale in the main process."""
import hashlib
from sklearn.model_selection import StratifiedGroupKFold
from pathlib import Path
import sys
import torch
import train
from train_inputs import aligned

original_run = train.run_fold
original_final = train.run_final
original_save = train.save_json
SHARDS = {"train": 40, "validation": 12}


class Motion(train.Sequences):
    def __init__(self, directory, count, resolution, frames, channels, mirror=False, **kwargs):
        split = kwargs.get("expected_split", "train")
        if (resolution, frames, channels, mirror, count) != ("20cm", 11, "all", False, SHARDS[split]):
            raise ValueError("Requires all Train or Validation shards, 20cm, 11 frames, all, unmirrored")
        if not kwargs.get("target_crop") or kwargs.get("mask_others"):
            raise ValueError("Expected target crop with all vehicles")
        super().__init__(directory, count, resolution, frames, channels, mirror, **kwargs)
        seq = aligned([r["sample_id"] for r in self.rows], "X_sequence", split)
        self.v = torch.from_numpy(seq[:, -1, :, 2:4].copy()).reshape(-1, 4)
        if not torch.isfinite(self.v).all():
            raise ValueError("Nonfinite velocity")
        self.in_channels += 4

    def __getitem__(self, idx):
        views, *targets = super().__getitem__(idx)
        return (*views, self.v[idx]), *targets


def augment(x, z):
    # Current reference/target are channels 32,33 in the original stack.
    masks = x[:, 32:34].repeat_interleave(2, dim=1)
    return torch.cat((x, masks * z[:, :, None, None]), dim=1)


def scale(v, fit):
    values = v[fit]
    return values.mean(0), values.std(0, correction=0).clamp_min(1e-6)


def use_scaler(args, data, fit, name):
    """Standardize with fit-partition statistics only and route every forward pass through the velocity planes."""
    mean, std = scale(data.v, fit)
    original_save(args.out / f"scaler-{name}.json",
                  dict(fit_n=len(fit), mean=mean.tolist(), std=std.tolist()))

    def forward(model, images, target):
        full, crop, v = images
        z = ((v - mean) / std).to(target, non_blocking=True)
        def view(x):
            return augment(x.to(target, dtype=torch.float32, non_blocking=True), z)
        return model(view(full), view(crop))

    train.forward_batch = forward


def run(args, data, loader, fold, fit, monitor, outer, device):
    use_scaler(args, data, fit, fold)
    return original_run(args, data, loader, fold, fit, monitor, outer, device)


def run_final(args, data, loader, device):
    # Same split as train.run_final, so the scaler sees exactly its fit partition.
    fit, _ = next(StratifiedGroupKFold(5, shuffle=True, random_state=args.seed).split(data.y, data.y, data.groups))
    use_scaler(args, data, fit, "final")
    return original_final(args, data, loader, device)


def save(path, obj):
    if path.name == "run.json":
        obj["velocity_planes"] = ["ref_vx", "ref_vy", "target_vx", "target_vy"]
        obj["extra_sources"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in (Path(__file__), Path(__file__).with_name("train_inputs.py"))}
    original_save(path, obj)


if __name__ == "__main__":
    if any("--final".startswith(x) for x in sys.argv[1:] if x.startswith("--")):
        raise SystemExit("Train only")
    train.Sequences = Motion
    train.run_fold = run
    train.save_json = save
    train.main()
