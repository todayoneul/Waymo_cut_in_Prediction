"""Train one BEV configuration on Train-only grouped folds. Run from the repository root."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import sklearn
import torch
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler

CHANNELS = ["lane_center", "road_lines_and_edges", "reference", "target", "other_vehicles"]
# The two map layers do not change over time, so they enter the network once.
# Vehicle layers (reference, target, other vehicles) are stacked for every frame, oldest first.
MAP_LAYERS = {"all": [0, 1], "pair-map": [0, 1], "pair": []}
VEHICLE_LAYERS = {"all": [0, 1, 2], "pair-map": [0, 1], "pair": [0, 1]}


def load_repo_metrics(repo):
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from src.dataset import evaluate, validation_threshold
    return evaluate, validation_threshold


def load_repo_bootstrap(repo):
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from src.models import bootstrap_f1
    return bootstrap_f1


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")


def pick_device(name):
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class Sequences(Dataset):
    def __init__(self, directory, count, resolution, frames, channels, mirror=False, return_time=False,
                 target_crop=False, paths=None, expected_split="train", mask_others=False):
        self.mask_others = mask_others
        if mask_others and channels != "all":
            raise ValueError("mask_others requires all channels")
        self.mirror = mirror
        self.return_time = return_time
        self.target_crop = target_crop
        self.rows = []
        self.files = []
        self.handles = {}
        self.resolution = resolution
        self.frames = frames
        self.map_layers = np.array(MAP_LAYERS[channels], dtype=int)
        self.vehicle_layers = np.array(VEHICLE_LAYERS[channels], dtype=int)
        self.in_channels = len(self.map_layers) + frames * len(self.vehicle_layers)
        self.digests = {}
        shard_paths = list(paths) if paths is not None else [directory / f"train_{number:05d}.zip" for number in range(count)]
        for path in shard_paths:
            with ZipFile(path) as archive:
                raw = archive.read("manifest.json")
                manifest = json.loads(raw)
                if manifest["excerpt"] or manifest["channels"] != CHANNELS:
                    raise ValueError(f"Unexpected BEV schema in {path}")
                np.testing.assert_allclose(manifest["offsets_s"], np.arange(-10, 1) / 10)
                if manifest["resolutions"][resolution] != {"1m": 1, "20cm": .2}[resolution]:
                    raise ValueError(f"Unexpected resolution in {path}")
                if not manifest["samples"] or any(r["split"] != expected_split or str(r["label"]) not in {"0", "1"}
                                                  for r in manifest["samples"]):
                    raise ValueError(f"Invalid {expected_split} manifest in {path}")
                self.digests[path.name] = hashlib.sha256(raw).hexdigest()
                self.rows.extend(manifest["samples"])
                self.files.extend([path] * len(manifest["samples"]))
        if len({r["sample_id"] for r in self.rows}) != len(self.rows):
            raise ValueError(f"Duplicate {expected_split} sample_id")
        self.y = np.array([int(r["label"]) for r in self.rows])
        self.groups = np.array([r["segment_id"] for r in self.rows])
        self.time_targets = np.array(
            [float(r["time_target_s"]) if r.get("time_target_s") not in (None, "") else np.nan for r in self.rows],
            dtype=np.float32,
        )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        path = self.files[idx]
        if path not in self.handles:
            self.handles[path] = ZipFile(path)
        row = self.rows[idx]
        with np.load(io.BytesIO(self.handles[path].read(row["member"])), allow_pickle=False) as arrays:
            maps = np.unpackbits(arrays["map_" + self.resolution][self.map_layers], axis=-1)
            vehicles = np.unpackbits(arrays["cars_" + self.resolution][-self.frames:, self.vehicle_layers], axis=-1)
            target_xy = arrays["centers"][-1, 1]
            target_on_right = self.mirror and target_xy[1] < 0
        if self.mask_others:
            vehicles[:, 2] = 0  # mask all frames before generating either view
        planes = np.concatenate((maps, vehicles.reshape(-1, *vehicles.shape[-2:])))
        if target_on_right:
            # Mirror about the reference vehicle's row (row r <-> H - r) so the target is always on the left (+y),
            # the same convention src/features.py uses for the tabular features.
            planes = np.roll(planes[:, ::-1], 1, axis=1)
        if self.target_crop:
            tx = float(target_xy[0])
            ty = float(-target_xy[1] if target_on_right else target_xy[1])
            col = int(round((tx + 24.0) / 0.2))
            row_c = int(round((24.0 - ty) / 0.2))
            crop = np.zeros((planes.shape[0], 80, 200), dtype=planes.dtype)
            r0, r1 = row_c - 40, row_c + 40
            c0, c1 = col - 50, col + 150
            sr0, sr1 = max(0, r0), min(planes.shape[1], r1)
            sc0, sc1 = max(0, c0), min(planes.shape[2], c1)
            if sr0 < sr1 and sc0 < sc1:
                crop[:, sr0 - r0:sr1 - r0, sc0 - c0:sc1 - c0] = planes[:, sr0:sr1, sc0:sc1]
            inputs = (torch.from_numpy(planes), torch.from_numpy(crop))
        else:
            inputs = torch.from_numpy(planes)
        if self.return_time:
            return inputs, int(row["label"]), float(self.time_targets[idx])
        return inputs, int(row["label"])

    def __getstate__(self):
        return {**self.__dict__, "handles": {}}


class EpochSampler(Sampler):
    """Index list that can change between passes, so one DataLoader keeps its worker processes."""

    def __init__(self):
        self.indices = []

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)


def make_loader(data, batch, workers, device):
    return DataLoader(data, batch_size=batch, sampler=EpochSampler(), num_workers=workers,
                      persistent_workers=workers > 0, pin_memory=device == "cuda")


def activation(name):
    # Lec11 pp.12-15: leaky ReLU keeps a small gradient for negative inputs, so units cannot die.
    return nn.LeakyReLU(0.01) if name == "leaky" else nn.ReLU()


def conv_block(in_channels, out_channels, kernel, stride, padding, batchnorm, act="relu"):
    # Lec11 p.23: BN before the activation makes the convolution bias redundant.
    layers = [nn.Conv2d(in_channels, out_channels, kernel, stride=stride, padding=padding, bias=not batchnorm)]
    if batchnorm:
        layers.append(nn.BatchNorm2d(out_channels))
    layers.append(activation(act))
    return layers


class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dilation2, batchnorm, act="relu"):
        super().__init__()
        main = [
            nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1, bias=not batchnorm),
        ]
        if batchnorm:
            main.append(nn.BatchNorm2d(out_channels))
        main.append(activation(act))
        main.append(nn.Conv2d(out_channels, out_channels, 3, stride=1, padding=dilation2,
                              dilation=dilation2, bias=not batchnorm))
        if batchnorm:
            main.append(nn.BatchNorm2d(out_channels))
        self.main = nn.Sequential(*main)

        skip = [nn.Conv2d(in_channels, out_channels, 1, stride=2, padding=0, bias=not batchnorm)]
        if batchnorm:
            skip.append(nn.BatchNorm2d(out_channels))
        self.skip = nn.Sequential(*skip)
        self.act = activation(act)

    def forward(self, x):
        return self.act(self.main(x) + self.skip(x))


class ResNetBEV(nn.Module):
    """20 cm CoordConv + 3-stage residual backbone + Avg/Max pooling head."""

    def __init__(self, in_channels, width, dropout, batchnorm, act="relu", out_dim=1, target_crop=False,
                 time_detach=False):
        super().__init__()
        self.target_crop = target_crop
        self.time_detach = time_detach
        xs = torch.linspace(-1.0, 1.0, 480).view(1, 1, 1, 480).expand(1, 1, 240, 480)
        ys = torch.linspace(1.0, -1.0, 240).view(1, 1, 240, 1).expand(1, 1, 240, 480)
        self.register_buffer("coords", torch.cat((xs, ys), dim=1).contiguous(), persistent=False)
        self.stem = nn.Sequential(
            *conv_block(in_channels + 2, 32, 3, 2, 1, batchnorm, act),
            *conv_block(32, 32, 3, 1, 1, batchnorm, act),
            *conv_block(32, width, 3, 2, 1, batchnorm, act),
        )
        self.blocks = nn.Sequential(
            ResBlock(width, width, 1, batchnorm, act),
            ResBlock(width, 2 * width, 1, batchnorm, act),
            ResBlock(2 * width, 4 * width, 2, batchnorm, act),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d((3, 6))
        self.max_pool = nn.AdaptiveMaxPool2d((3, 6))
        self.reduce = nn.Sequential(*conv_block(8 * width, 64, 1, 1, 0, batchnorm, act))
        if target_crop:
            cxs = torch.linspace(-1.0, 1.0, 200).view(1, 1, 1, 200).expand(1, 1, 80, 200)
            cys = torch.linspace(1.0, -1.0, 80).view(1, 1, 80, 1).expand(1, 1, 80, 200)
            self.register_buffer("crop_coords", torch.cat((cxs, cys), dim=1).contiguous(), persistent=False)
            self.crop_net = nn.Sequential(
                *conv_block(in_channels + 2, 32, 3, 1, 1, batchnorm, act),
                *conv_block(32, 48, 3, 2, 1, batchnorm, act),
                *conv_block(48, 64, 3, 2, 1, batchnorm, act),
                *conv_block(64, 96, 3, 2, 1, batchnorm, act),
                nn.AdaptiveAvgPool2d((2, 5)),
                nn.Flatten(),
            )
            fc_in = 64 * 18 + 96 * 10
        else:
            self.crop_net = None
            fc_in = 64 * 18
        head = [nn.Linear(fc_in, 64, bias=not batchnorm)]
        if batchnorm:
            head.append(nn.BatchNorm1d(64))
        head.extend([activation(act), nn.Dropout(dropout)])
        self.head = nn.Sequential(*head)
        if out_dim == 2 and time_detach:
            self.out = nn.Linear(64, 1)
            self.time_out = nn.Linear(64, 1)
        else:
            self.out = nn.Linear(64, out_dim)
            self.time_out = None

    def forward(self, x, crop=None):
        h, w = x.shape[-2], x.shape[-1]
        if self.coords.shape[-2] == h and self.coords.shape[-1] == w:
            coords = self.coords.expand(x.shape[0], -1, -1, -1)
        else:
            xs = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype).view(1, 1, 1, w).expand(x.shape[0], 1, h, w)
            ys = torch.linspace(1.0, -1.0, h, device=x.device, dtype=x.dtype).view(1, 1, h, 1).expand(x.shape[0], 1, h, w)
            coords = torch.cat((xs, ys), dim=1)
        feat = self.blocks(self.stem(torch.cat((x, coords), dim=1)))
        pooled = torch.cat((self.avg_pool(feat), self.max_pool(feat)), dim=1)
        flat = torch.flatten(self.reduce(pooled), 1)
        if self.target_crop:
            if crop is None:
                raise ValueError("target_crop model requires crop tensor")
            crop_coords = self.crop_coords.expand(crop.shape[0], -1, -1, -1)
            crop_flat = self.crop_net(torch.cat((crop, crop_coords), dim=1))
            flat = torch.cat((flat, crop_flat), dim=1)
        h64 = self.head(flat)
        if self.time_out is not None:
            return torch.cat((self.out(h64), self.time_out(h64.detach())), dim=1)
        return self.out(h64)


class DetachedTimeWrapper(nn.Module):
    """Wrap a CNN backbone ending at 64-unit features with separate classification and detached time heads."""

    def __init__(self, features):
        super().__init__()
        self.features = features
        self.out = nn.Linear(64, 1)
        self.time_out = nn.Linear(64, 1)

    def forward(self, x):
        h64 = self.features(x)
        return torch.cat((self.out(h64), self.time_out(h64.detach())), dim=1)


def network(in_channels, resolution, width, dropout, batchnorm, act="relu", model_type="cnn", time_head=False,
            target_crop=False, time_detach=False):
    """Conv -> [BatchNorm] -> ReLU blocks, a 3x6 spatial grid and a small dense head.

    The 1 m input (48x96) passes three 3x3 stride-2 blocks and ends at 6x12 (receptive field 15 m).
    The 20 cm input (240x480) first passes a 5x5 stride-5 block that turns each 1 m cell's 25 sub-cells
    into learned features, then the same three blocks. Both resolutions therefore share the grid and
    receptive field, and a comparison isolates the effect of sub-metre detail.
    """
    out_dim = 2 if time_head else 1
    if model_type == "resnet":
        if resolution != "20cm":
            raise ValueError("--model resnet is only supported with --resolution 20cm")
        model = ResNetBEV(in_channels, width, dropout, batchnorm, act, out_dim=out_dim,
                          target_crop=target_crop, time_detach=time_detach)
        for module in model.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(module.weight, a=0.01 if act == "leaky" else 0, nonlinearity="leaky_relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.xavier_uniform_(model.out.weight)
        if model.time_out is not None:
            nn.init.xavier_uniform_(model.time_out.weight)
        return model
    if model_type != "cnn":
        raise ValueError(f"Unsupported model type: {model_type}")
    if target_crop:
        raise ValueError("--target-crop is only supported with --model resnet")
    layers = []
    if resolution == "20cm":
        layers += conv_block(in_channels, width, 5, 5, 0, batchnorm, act)
        in_channels = width
    for out_channels in (width, 2 * width, 4 * width):
        layers += conv_block(in_channels, out_channels, 3, 2, 1, batchnorm, act)
        in_channels = out_channels
    head = [nn.Linear(in_channels * 18, 64, bias=not batchnorm)]
    if batchnorm:
        head.append(nn.BatchNorm1d(64))
    head.extend([activation(act), nn.Dropout(dropout)])
    if time_head and time_detach:
        model = DetachedTimeWrapper(nn.Sequential(*layers, nn.AdaptiveAvgPool2d((3, 6)), nn.Flatten(), *head))
    else:
        head.append(nn.Linear(64, out_dim))
        model = nn.Sequential(*layers, nn.AdaptiveAvgPool2d((3, 6)), nn.Flatten(), *head)
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            # He initialization, Lec11 pp.9-11
            nn.init.kaiming_normal_(module.weight, a=0.01 if act == "leaky" else 0, nonlinearity="leaky_relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)
    if isinstance(model, DetachedTimeWrapper):
        nn.init.xavier_uniform_(model.out.weight)
        nn.init.xavier_uniform_(model.time_out.weight)
    else:
        nn.init.xavier_uniform_(model[-1].weight)  # sigmoid output layer
    return model


def fold_partitions(y, groups, seed):
    """Five outer folds by drive segment. Each outer training part is split again into fit and monitor segments."""
    for fold, (fit_pool, outer) in enumerate(GroupKFold(5).split(y, y, groups), 1):
        inner = StratifiedGroupKFold(4, shuffle=True, random_state=seed + fold)
        fit_idx, monitor_idx = next(inner.split(fit_pool, y[fit_pool], groups[fit_pool]))
        yield fold, fit_pool[fit_idx], fit_pool[monitor_idx], outer


def logit(p):
    return math.log(p / (1 - p))


def compute_time_mae(y, lead_time, time_pred):
    valid = (y == 1) & np.isfinite(lead_time)
    err = np.abs(time_pred - lead_time)
    result = {"overall": float(err[valid].mean()) if valid.any() else None, "n": int(valid.sum()), "by_lead_time": {}}
    for name, lo, hi in (("0-1s", 0.005, 1.005), ("1-2s", 1.005, 2.005), ("2-3s", 2.005, 3.005)):
        mask = valid & (lead_time > lo) & (lead_time <= hi)
        result["by_lead_time"][name] = {"mae": float(err[mask].mean()) if mask.any() else None, "n": int(mask.sum())}
    return result


def forward_batch(model, images, device):
    if isinstance(images, (tuple, list)):
        x = images[0].to(device, dtype=torch.float32, non_blocking=True)
        crop = images[1].to(device, dtype=torch.float32, non_blocking=True)
        return model(x, crop)
    return model(images.to(device, dtype=torch.float32, non_blocking=True))


@torch.inference_mode()
def predict(model, loader, indices, device, prior_shift, has_time=False):
    """Scores at the natural class ratio. prior_shift undoes the 1:neg-ratio resampling used in training."""
    model.eval()
    loader.sampler.indices = indices.tolist()
    logits = []
    labels = []
    time_preds = []
    for batch in loader:
        images, y = batch[0], batch[1]
        out = forward_batch(model, images, device)
        if has_time:
            logits.append(out[:, 0].cpu())
            time_preds.append((3.0 * torch.sigmoid(out[:, 1])).cpu())
        else:
            logits.append(out.flatten().cpu())
        labels.append(y)
    logits = torch.cat(logits) + prior_shift
    loss = nn.functional.binary_cross_entropy_with_logits(logits, torch.cat(labels).float()).item()
    if not math.isfinite(loss):
        raise ValueError("Nonfinite evaluation loss")
    if has_time:
        return logits.sigmoid().numpy(), loss, torch.cat(time_preds).numpy()
    return logits.sigmoid().numpy(), loss


def run_fold(args, data, loader, fold, fit, monitor, outer, device):
    out = args.out / f"fold-{fold}"
    out.mkdir()
    y, groups = data.y, data.groups
    seed = args.seed + fold
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    partitions = {"fit": fit, "monitor": monitor} if args.tune else {"fit": fit, "monitor": monitor, "outer": outer}
    with (out / "groups.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["partition", "segment_id"])
        for name, subset in partitions.items():
            if len(np.unique(y[subset])) != 2:
                raise ValueError(f"{name} lacks both classes. Include more Train shards.")
            w.writerows((name, g) for g in np.unique(groups[subset]))

    has_time = args.time_weight > 0
    model = network(data.in_channels, args.resolution, args.width, args.dropout, not args.no_batchnorm,
                    args.activation, model_type=args.model, time_head=has_time,
                    target_crop=args.target_crop, time_detach=args.time_detach).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    maximize = args.monitor == "ap"
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max" if maximize else "min", patience=args.lr_patience, factor=.5,
        threshold=args.min_delta, threshold_mode="abs")
    pos, neg = fit[y[fit] == 1], fit[y[fit] == 0]
    n_negatives = min(len(neg), args.neg_ratio * len(pos))
    prior_shift = logit(y[fit].mean()) - logit(len(pos) / (len(pos) + n_negatives))
    best = reference = -np.inf
    best_epoch = stale = 0
    fields = ["epoch", "fit_bce_sampled", "monitor_bce", "monitor_ap", "lr", "lr_next",
              "fit_n_sampled", "monitor_n", "monitor_pos", "stale_epochs", "elapsed_s"]
    checkpoint = out / "best.pt"
    with (out / "history.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=fields)
        w.writeheader()
        for epoch in range(1, args.epochs + 1):
            start = time.monotonic()
            sampled = rng.permutation(np.r_[pos, rng.choice(neg, n_negatives, replace=False)])
            if not args.no_batchnorm and len(sampled) > 1 and len(sampled) % args.batch == 1:
                sampled = sampled[:-1]
            loader.sampler.indices = sampled.tolist()
            model.train()
            total = 0.
            lr = optimizer.param_groups[0]["lr"]
            for batch in loader:
                images, labels = batch[0], batch[1]
                optimizer.zero_grad(set_to_none=True)
                out_t = forward_batch(model, images, device)
                labels_dev = labels.to(device).float()
                if has_time:
                    logits = out_t[:, 0]
                    time_pred = 3.0 * torch.sigmoid(out_t[:, 1])
                    bce_loss = nn.functional.binary_cross_entropy_with_logits(logits, labels_dev)
                    time_dev = batch[2].to(device, dtype=torch.float32, non_blocking=True)
                    valid_time = (labels_dev > 0.5) & torch.isfinite(time_dev)
                    if valid_time.any():
                        reg_loss = nn.functional.smooth_l1_loss(time_pred[valid_time], time_dev[valid_time])
                        loss = bce_loss + args.time_weight * reg_loss
                    else:
                        loss = bce_loss
                else:
                    logits = out_t.flatten()
                    loss = nn.functional.binary_cross_entropy_with_logits(logits, labels_dev)
                if not torch.isfinite(loss).item():
                    raise ValueError("Nonfinite training loss")
                loss.backward()
                if args.clip:
                    nn.utils.clip_grad_norm_(model.parameters(), args.clip, error_if_nonfinite=True)
                optimizer.step()
                total += loss.item() * len(labels)
            pred_out = predict(model, loader, monitor, device, prior_shift, has_time=has_time)
            scores, bce = pred_out[0], pred_out[1]
            ap = float(average_precision_score(y[monitor], scores))
            metric = ap if maximize else bce
            gain = metric if maximize else -metric
            if gain > best:
                best, best_epoch = gain, epoch
                torch.save(model.state_dict(), out / "pending.pt")
                os.replace(out / "pending.pt", checkpoint)
            if gain > reference + args.min_delta:
                reference, stale = gain, 0
            else:
                stale += 1
            if args.schedule == "plateau":
                scheduler.step(metric)
            w.writerow(dict(zip(fields, [epoch, total / len(sampled), bce, ap, lr,
                       optimizer.param_groups[0]["lr"], len(sampled), len(monitor),
                       int(y[monitor].sum()), stale, time.monotonic() - start])))
            fp.flush()
            print(f"fold {fold} epoch {epoch}: monitor AP {ap:.4f}, BCE {bce:.4f}, "
                  f"{time.monotonic() - start:.0f}s", flush=True)
            if args.patience and stale >= args.patience:
                break
    summary = dict(best_epoch=best_epoch, end_epoch=epoch, monitor=args.monitor,
                   best_monitor_value=float(abs(best)), prior_shift_logit=prior_shift,
                   stop_reason="patience" if args.patience and stale >= args.patience else "epoch_limit",
                   fit_n=len(fit), monitor_n=len(monitor), outer_n=None if args.tune else len(outer))
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    inner_out = predict(model, loader, monitor, device, prior_shift, has_time=has_time)
    inner_scores = inner_out[0]
    summary["best_monitor_ap"] = float(average_precision_score(y[monitor], inner_scores))
    if has_time:
        summary["monitor_time_mae"] = compute_time_mae(y[monitor], data.time_targets[monitor], inner_out[2])
    if args.tune:
        save_json(out / "summary.json", summary)
        return
    evaluate, validation_threshold = load_repo_metrics(args.repo)
    threshold = validation_threshold(y[monitor], inner_scores)
    outer_out = predict(model, loader, outer, device, prior_shift, has_time=has_time)
    scores = outer_out[0]
    time_preds = outer_out[2] if has_time else None
    summary["metrics"] = evaluate(y[outer], scores, threshold)
    if has_time:
        summary["time_mae"] = compute_time_mae(y[outer], data.time_targets[outer], time_preds)
    with (out / "predictions.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        if has_time:
            w.writerow(["sample_id", "segment_id", "label", "lead_time_s", "score", "threshold", "time_pred_s"])
            for idx, score, t_pred in zip(outer, scores, time_preds):
                row = data.rows[idx]
                w.writerow([row["sample_id"], row["segment_id"], y[idx], row["time_target_s"],
                            float(score), threshold, float(t_pred)])
        else:
            w.writerow(["sample_id", "segment_id", "label", "lead_time_s", "score", "threshold"])
            for idx, score in zip(outer, scores):
                row = data.rows[idx]
                w.writerow([row["sample_id"], row["segment_id"], y[idx], row["time_target_s"],
                            float(score), threshold])
    save_json(out / "summary.json", summary)


def load_reference_types(repo, expected_split="validation"):
    samples_csv = repo / "data/dataset/samples.csv"
    ref_map = {}
    with samples_csv.open(encoding="utf-8-sig", newline="") as fp:
        for row in csv.DictReader(fp):
            if row["split"] == expected_split:
                ref_map[row["sample_id"]] = row["reference_type"]
    return ref_map


def run_final(args, data, loader, device):
    """Train once on Train (80% fit / 20% monitor via StratifiedGroupKFold(5)) and evaluate Validation shards."""
    out = args.out
    y, groups = data.y, data.groups
    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=args.seed)
    fit, monitor = next(splitter.split(y, y, groups))
    seed = args.seed
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    with (out / "groups.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["partition", "segment_id"])
        for name, subset in (("fit", fit), ("monitor", monitor)):
            if len(np.unique(y[subset])) != 2:
                raise ValueError(f"{name} lacks both classes. Include more Train shards.")
            w.writerows((name, g) for g in np.unique(groups[subset]))

    has_time = args.time_weight > 0
    model = network(data.in_channels, args.resolution, args.width, args.dropout, not args.no_batchnorm,
                    args.activation, model_type=args.model, time_head=has_time,
                    target_crop=args.target_crop, time_detach=args.time_detach).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    maximize = args.monitor == "ap"
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max" if maximize else "min", patience=args.lr_patience, factor=.5,
        threshold=args.min_delta, threshold_mode="abs")
    pos, neg = fit[y[fit] == 1], fit[y[fit] == 0]
    n_negatives = min(len(neg), args.neg_ratio * len(pos))
    prior_shift = logit(y[fit].mean()) - logit(len(pos) / (len(pos) + n_negatives))
    best = reference = -np.inf
    best_epoch = stale = 0
    fields = ["epoch", "fit_bce_sampled", "monitor_bce", "monitor_ap", "lr", "lr_next",
              "fit_n_sampled", "monitor_n", "monitor_pos", "stale_epochs", "elapsed_s"]
    checkpoint = out / "best.pt"
    with (out / "history.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=fields)
        w.writeheader()
        for epoch in range(1, args.epochs + 1):
            start = time.monotonic()
            sampled = rng.permutation(np.r_[pos, rng.choice(neg, n_negatives, replace=False)])
            if not args.no_batchnorm and len(sampled) > 1 and len(sampled) % args.batch == 1:
                sampled = sampled[:-1]
            loader.sampler.indices = sampled.tolist()
            model.train()
            total = 0.
            lr = optimizer.param_groups[0]["lr"]
            for batch in loader:
                images, labels = batch[0], batch[1]
                optimizer.zero_grad(set_to_none=True)
                out_t = forward_batch(model, images, device)
                labels_dev = labels.to(device).float()
                if has_time:
                    logits = out_t[:, 0]
                    time_pred = 3.0 * torch.sigmoid(out_t[:, 1])
                    bce_loss = nn.functional.binary_cross_entropy_with_logits(logits, labels_dev)
                    time_dev = batch[2].to(device, dtype=torch.float32, non_blocking=True)
                    valid_time = (labels_dev > 0.5) & torch.isfinite(time_dev)
                    if valid_time.any():
                        reg_loss = nn.functional.smooth_l1_loss(time_pred[valid_time], time_dev[valid_time])
                        loss = bce_loss + args.time_weight * reg_loss
                    else:
                        loss = bce_loss
                else:
                    logits = out_t.flatten()
                    loss = nn.functional.binary_cross_entropy_with_logits(logits, labels_dev)
                if not torch.isfinite(loss).item():
                    raise ValueError("Nonfinite training loss")
                loss.backward()
                if args.clip:
                    nn.utils.clip_grad_norm_(model.parameters(), args.clip, error_if_nonfinite=True)
                optimizer.step()
                total += loss.item() * len(labels)
            pred_out = predict(model, loader, monitor, device, prior_shift, has_time=has_time)
            scores, bce = pred_out[0], pred_out[1]
            ap = float(average_precision_score(y[monitor], scores))
            metric = ap if maximize else bce
            gain = metric if maximize else -metric
            if gain > best:
                best, best_epoch = gain, epoch
                torch.save(model.state_dict(), out / "pending.pt")
                os.replace(out / "pending.pt", checkpoint)
            if gain > reference + args.min_delta:
                reference, stale = gain, 0
            else:
                stale += 1
            if args.schedule == "plateau":
                scheduler.step(metric)
            w.writerow(dict(zip(fields, [epoch, total / len(sampled), bce, ap, lr,
                       optimizer.param_groups[0]["lr"], len(sampled), len(monitor),
                       int(y[monitor].sum()), stale, time.monotonic() - start])))
            fp.flush()
            print(f"final epoch {epoch}: monitor AP {ap:.4f}, BCE {bce:.4f}, "
                  f"{time.monotonic() - start:.0f}s", flush=True)
            if args.patience and stale >= args.patience:
                break

    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    mon_out = predict(model, loader, monitor, device, prior_shift, has_time=has_time)
    mon_scores = mon_out[0]
    best_monitor_ap = float(average_precision_score(y[monitor], mon_scores))

    val_paths = [args.data / f"validation_{n:05d}.zip" for n in range(900, 912)]
    val_data = Sequences(args.data, len(val_paths), args.resolution, args.frames, args.channels, args.mirror,
                         return_time=has_time, target_crop=args.target_crop,
                         paths=val_paths, expected_split="validation")
    if set(groups) & set(val_data.groups):
        raise ValueError("Train and Validation share a segment_id")
    val_loader = make_loader(val_data, args.batch, args.workers, device)
    val_idx = np.arange(len(val_data))
    val_out = predict(model, val_loader, val_idx, device, prior_shift, has_time=has_time)
    val_scores = val_out[0]
    val_bce = val_out[1]
    val_time_preds = val_out[2] if has_time else None
    val_y = val_data.y

    evaluate, validation_threshold = load_repo_metrics(args.repo)
    bootstrap_f1 = load_repo_bootstrap(args.repo)
    # The decision threshold comes from the Train monitor partition and is applied to Validation unchanged.
    threshold = validation_threshold(y[monitor], mon_scores)
    metrics = evaluate(val_y, val_scores, threshold)
    metrics["bce"] = float(val_bce)
    metrics["f1_95pct_by_segment"] = bootstrap_f1(val_y, val_scores, threshold, val_data.groups)

    lead = val_data.time_targets
    recall_by_lead = {}
    for label, lo, hi in (("0-1s", 0.0, 1.005), ("1-2s", 1.005, 2.005), ("2-3s", 2.005, 9.0)):
        pick = (val_y == 1) & np.isfinite(lead) & (lead > lo) & (lead <= hi)
        found = int((val_scores[pick] >= threshold).sum())
        total_bin = int(pick.sum())
        recall_by_lead[label] = {
            "found": found,
            "total": total_bin,
            "recall": float(found / total_bin) if total_bin else None,
        }

    ref_map = load_reference_types(args.repo, expected_split="validation")
    val_ref_types = np.array([ref_map[r["sample_id"]] for r in val_data.rows])
    ap_by_ref = {}
    for ref_type in ("waymo_sdc", "other_vehicle"):
        sub = val_ref_types == ref_type
        if sub.any() and len(np.unique(val_y[sub])) == 2:
            ap_by_ref[ref_type] = {
                "average_precision": float(average_precision_score(val_y[sub], val_scores[sub])),
                "n": int(sub.sum()),
                "positives": int(val_y[sub].sum()),
                "positive_rate": float(val_y[sub].mean()),
            }

    summary = dict(
        mode="final_validation",
        best_epoch=best_epoch,
        end_epoch=epoch,
        monitor=args.monitor,
        best_monitor_value=float(abs(best)),
        best_monitor_ap=best_monitor_ap,
        prior_shift_logit=prior_shift,
        threshold=threshold,
        threshold_source="train_monitor",
        stop_reason="patience" if args.patience and stale >= args.patience else "epoch_limit",
        fit_n=int(len(fit)),
        monitor_n=int(len(monitor)),
        val_n=int(len(val_data)),
        val_positives=int(val_y.sum()),
        metrics=metrics,
        recall_by_lead_time=recall_by_lead,
        ap_by_reference_type=ap_by_ref,
        validation_manifests_sha256=val_data.digests,
    )
    if has_time:
        summary["monitor_time_mae"] = compute_time_mae(y[monitor], data.time_targets[monitor], mon_out[2])
        summary["time_mae"] = compute_time_mae(val_y, val_data.time_targets, val_time_preds)

    with (out / "predictions_validation.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        if has_time:
            w.writerow(["sample_id", "segment_id", "label", "lead_time_s", "score", "time_pred_s"])
            for i, (score, t_pred) in enumerate(zip(val_scores, val_time_preds)):
                row = val_data.rows[i]
                w.writerow([row["sample_id"], row["segment_id"], int(val_y[i]), row["time_target_s"],
                            float(score), float(t_pred)])
        else:
            w.writerow(["sample_id", "segment_id", "label", "lead_time_s", "score"])
            for i, score in enumerate(val_scores):
                row = val_data.rows[i]
                w.writerow([row["sample_id"], row["segment_id"], int(val_y[i]), row["time_target_s"],
                            float(score)])
    save_json(out / "summary.json", summary)
    print(f"VALIDATION DONE: AP {metrics['average_precision']:.4f}, F1 {metrics['f1']:.4f} "
          f"(P {metrics['precision']:.4f} / R {metrics['recall']:.4f}), thr {threshold:.4f}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=Path.cwd(), help="Waymo_cut_in_Prediction repository root")
    p.add_argument("--data", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--shards", type=int, default=40, choices=range(1, 41), metavar="1..40")
    p.add_argument("--fold", type=int, default=0, choices=range(6), help="1..5 or 0 for all")
    p.add_argument("--tune", action="store_true", help="Inner monitor only. Skips the outer fold (used by search.py)")
    p.add_argument("--final", action="store_true",
                   help="Train once on Train (80/20 StratifiedGroupKFold) and evaluate validation_00900..00911.zip")
    p.add_argument("--resolution", choices=["1m", "20cm"], default="1m")
    p.add_argument("--frames", choices=[1, 11], type=int, default=1)
    p.add_argument("--channels", choices=["all", "pair", "pair-map"], default="all")
    p.add_argument("--mask-others", action="store_true", help="Train-only ablation: keep other-vehicle planes but zero their contents")
    p.add_argument("--model", choices=["cnn", "resnet"], default="cnn")
    p.add_argument("--target-crop", action="store_true",
                   help="Add a 20 cm target-centered crop branch (80x200) fused into ResNet head")
    p.add_argument("--time-weight", type=float, default=0.0,
                   help="Positive-only SmoothL1 auxiliary time regression weight (0 = disabled)")
    p.add_argument("--time-detach", action="store_true",
                   help="Detach 64-unit features before the time head so time loss does not backprop into shared layers")
    p.add_argument("--width", type=int, default=32, help="Channels of the first 1 m block. Later blocks use 2x and 4x")
    p.add_argument("--no-batchnorm", action="store_true", help="Remove BatchNorm2d (ablation)")
    p.add_argument("--activation", choices=["relu", "leaky"], default="relu")
    p.add_argument("--mirror", action="store_true",
                   help="Flip rasters so the target is always on the reference vehicle's left, as in src/features.py")
    p.add_argument("--epochs", type=int, default=100, help="Upper bound. Early stopping usually ends earlier")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=.001)
    p.add_argument("--neg-ratio", type=int, default=4)
    p.add_argument("--monitor", choices=["ap", "bce"], default="ap")
    p.add_argument("--patience", type=int, default=8, help="0 = run all epochs, restore best for evaluation")
    p.add_argument("--min-delta", type=float, default=.001)
    p.add_argument("--schedule", choices=["plateau", "constant"], default="plateau")
    p.add_argument("--lr-patience", type=int, default=3)
    p.add_argument("--clip", type=float, default=0.)
    p.add_argument("--dropout", type=float, default=0.)
    p.add_argument("--weight-decay", type=float, default=0.)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    p.add_argument("--seed", type=int, default=1729)
    args = p.parse_args()
    args.repo = args.repo.resolve()
    if args.data is None:
        args.data = args.repo / "data/bev_sequences"
    load_repo_metrics(args.repo)
    if (min(args.epochs, args.batch, args.neg_ratio, args.width) < 1 or args.lr <= 0 or not 0 <= args.dropout < 1
            or min(args.min_delta, args.patience, args.lr_patience, args.workers, args.clip, args.weight_decay,
                   args.time_weight) < 0):
        p.error("Invalid training parameters")
    if args.model == "resnet" and args.resolution != "20cm":
        p.error("--model resnet requires --resolution 20cm")
    if args.target_crop and (args.resolution != "20cm" or args.model != "resnet"):
        p.error("--target-crop requires --resolution 20cm and --model resnet")
    if args.time_detach and args.time_weight <= 0:
        p.error("--time-detach requires --time-weight > 0")
    if not args.no_batchnorm and args.batch < 2:
        p.error("BatchNorm requires --batch >= 2")
    if args.tune and args.fold == 0:
        p.error("--tune needs a single --fold")
    if args.mask_others and (args.final or args.channels != "all"):
        p.error("--mask-others requires --channels all and Train-only mode")
    if args.final and args.tune:
        p.error("--final cannot be combined with --tune")
    has_time = args.time_weight > 0
    data = Sequences(args.data, args.shards, args.resolution, args.frames, args.channels, args.mirror,
                     return_time=has_time, target_crop=args.target_crop, mask_others=args.mask_others)
    device = pick_device(args.device)
    model = network(data.in_channels, args.resolution, args.width, args.dropout, not args.no_batchnorm,
                    args.activation, model_type=args.model, time_head=has_time,
                    target_crop=args.target_crop, time_detach=args.time_detach)
    args.out.mkdir(parents=True, exist_ok=False)
    commit = subprocess.run(["git", "-C", str(args.repo), "rev-parse", "HEAD"], capture_output=True, text=True)
    save_json(args.out / "run.json", dict(started=datetime.now(timezone.utc).isoformat(),
              args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              model=args.model, target_crop=args.target_crop, time_weight=args.time_weight,
              time_detach=args.time_detach, final=args.final,
              in_channels=data.in_channels, parameters=sum(t.numel() for t in model.parameters()),
              architecture=str(model),
              git=commit.stdout.strip(), script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              platform=platform.platform(), python=sys.version, torch=torch.__version__, numpy=np.__version__,
              sklearn=sklearn.__version__, cuda=torch.version.cuda, device=device,
              gpu=torch.cuda.get_device_name() if device == "cuda" else platform.machine(),
              manifests_sha256=data.digests))
    loader = make_loader(data, args.batch, args.workers, device)
    if args.final:
        run_final(args, data, loader, device)
    else:
        for fold, fit, monitor, outer in fold_partitions(data.y, data.groups, args.seed):
            if args.fold in (0, fold):
                run_fold(args, data, loader, fold, fit, monitor, outer, device)


if __name__ == "__main__":
    main()
