"""기본 MLP 학습 및 공통 조기 종료 루프."""
import argparse
import csv
import json
import platform
from datetime import datetime

import numpy as np
import sklearn
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .dataset import FEATURES, SEED, describe, load_train, partitions, preprocess
from .evaluate import evaluate_fold, summarize
from .models import MLP

from . import ROOT as HOME


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


@torch.no_grad()
def predict(model, X):
    model.eval()
    return torch.sigmoid(model(X)).numpy()


def fit_monitor(data, fit, monitor, fold, out, config, observer=None, batch_order=None, model_factory=MLP):
    """Fit으로 학습하고 Monitor AP가 가장 높았던 가중치를 복원한다."""
    out.mkdir()
    torch.manual_seed(config["seed"] + fold)
    scaler = preprocess(data.X, fit)

    def tensor(idx):
        return torch.tensor(scaler.transform(data.X[idx]), dtype=torch.float32)

    x_fit, x_monitor = tensor(fit), tensor(monitor)
    y_fit = torch.tensor(data.y[fit], dtype=torch.float32)
    loader = DataLoader(TensorDataset(x_fit, y_fit), batch_size=config["batch"], shuffle=True)
    model = model_factory(data.X.shape[1], config["hidden"], config["dropout"],
                config.get("activation", "relu"), config.get("batch_norm", False))
    opt = {"adamw": torch.optim.AdamW, "adam": torch.optim.Adam}[config.get("optimizer", "adamw")]
    optimizer = opt(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    weight = float(config.get("pos_weight", 1.0))
    if not np.isfinite(weight) or weight <= 0:
        raise ValueError("양성 가중치는 양의 유한값이어야 합니다.")
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=None if weight == 1 else torch.tensor(weight))
    best, reference, stale = -np.inf, -np.inf, 0
    with (out / "history.csv").open("w", newline="") as fp:
        history = csv.writer(fp)
        trace = config.get("trace_fit_ap", False)
        history.writerow(["epoch", "fit_bce", "monitor_ap"] + (["fit_ap"] if trace else []))
        for epoch in range(1, config["epochs"] + 1):
            model.train()
            total = 0.0
            if batch_order is None:
                batches = loader
            else:
                batches = ((x_fit.index_select(0, idx), y_fit.index_select(0, idx))
                           for idx in batch_order(epoch, len(fit), config["batch"]))
            for x, y in batches:
                optimizer.zero_grad()
                logits = model(x)
                loss = loss_fn(logits, y)
                if observer is not None:
                    observer.before(model, logits, y, weight, loss)
                loss.backward()
                if observer is not None:
                    observer.before_clip(model)
                nn.utils.clip_grad_norm_(model.parameters(), config["clip"], error_if_nonfinite=True)
                if observer is not None:
                    observer.after_clip(model)
                optimizer.step()
                if observer is not None:
                    observer.after_step(model)
                total += loss.item() * len(y)

            ap = float(average_precision_score(data.y[monitor], predict(model, x_monitor)))
            if observer is not None:
                observer.end_epoch(epoch, total / len(fit), ap)
            extra = [average_precision_score(data.y[fit], predict(model, x_fit))] if trace else []
            history.writerow([epoch, total / len(fit), ap] + extra)
            fp.flush()
            if not config.get("quiet"):
                print(f"Fold {fold} | epoch {epoch:2} | BCE {total/len(fit):.5f} | Monitor AP {ap:.4f}", flush=True)
            if ap > best:
                best, best_epoch = ap, epoch
                torch.save(model.state_dict(), out / "best.pt")
            if ap > reference + config["min_delta"]:
                reference, stale = ap, 0
            else:
                stale += 1
            if stale >= config["patience"]:
                break

    np.savez(out / "scaler.npz", median=scaler[0].statistics_, mean=scaler[1].mean_,
             scale=scaler[1].scale_, names=np.array(data.names))
    model.load_state_dict(torch.load(out / "best.pt", weights_only=True, map_location="cpu"))
    scores = predict(model, x_monitor)
    if not np.isclose(average_precision_score(data.y[monitor], scores), best, rtol=0, atol=1e-12):
        raise RuntimeError("저장한 최고 모델의 Monitor AP가 일치하지 않습니다.")
    stats = dict(fold=fold, fit=len(fit), monitor=len(monitor),
                 best_epoch=best_epoch, best_monitor_ap=best, end_epoch=epoch)
    if config.get("diagnose_fit"):
        stats["fit_ap"] = float(average_precision_score(data.y[fit], predict(model, x_fit)))
    return model, scaler, scores, stats


def train_fold(data, split, fold, out, config):
    fit, monitor, outer = split
    model, scaler, monitor_scores, stats = fit_monitor(data, fit, monitor, fold, out, config)
    scores = predict(model, torch.tensor(scaler.transform(data.X[outer]), dtype=torch.float32))
    metrics = evaluate_fold(data.y[monitor], monitor_scores, data.y[outer], scores)
    metrics.update(stats, outer=len(outer))
    save_json(out / "summary.json", metrics)
    print(f"Fold {fold} | Outer AP {metrics['average_precision']:.4f}", flush=True)
    return scores, metrics


def run(mode="smoke", features=76, epochs=None, hidden=64, batch=256, lr=0.001, dropout=0.0):
    if mode not in ("check", "smoke", "cv"):
        raise ValueError("check, smoke, cv 중 하나를 선택하세요.")
    epochs = (2 if mode == "smoke" else 100) if epochs is None else epochs
    if min(epochs, hidden, batch, lr) <= 0 or not 0 <= dropout < 1:
        raise ValueError("학습 설정을 확인하세요.")
    torch.set_num_threads(1)
    data = load_train(features)
    splits = list(partitions(data))
    info = describe(data, splits)
    print(info, flush=True)
    if mode == "check":
        return info
    config = dict(mode=mode, features=features, epochs=epochs, hidden=hidden, batch=batch,
                  lr=lr, dropout=dropout, seed=SEED, device="cpu", weight_decay=1e-4,
                  patience=8, min_delta=0.001, clip=1.0, loss="BCEWithLogitsLoss")
    tag = datetime.now().strftime("%Y%m%d-%H%M%S-%f") + f"-{mode}-{features}"
    folder = HOME / "runs" / tag
    folder.mkdir(parents=True)
    print("저장 위치", folder, flush=True)
    summary = dict(config=config, data=info, folds=[], versions=dict(
        python=platform.python_version(), numpy=np.__version__, sklearn=sklearn.__version__,
        torch=str(torch.__version__)))
    save_json(folder / "run.json", summary)
    oof = np.full(len(data.y), np.nan)
    assignment = np.zeros(len(data.y), dtype=int)
    for i, split in enumerate(splits[:1] if mode == "smoke" else splits, 1):
        outer = split[2]
        oof[outer], result = train_fold(data, split, i, folder / f"fold-{i}", config)
        assignment[outer] = i
        summary["folds"].append(result)
    done = assignment > 0
    np.savez_compressed(folder / "predictions.npz", ids=data.ids[done], y=data.y[done],
                        score=oof[done], fold=assignment[done])
    if mode == "cv":
        summary.update(summarize(data.y, oof, summary["folds"]))
        (HOME / "results").mkdir(exist_ok=True)
        save_json(HOME / "results" / f"{tag}.json", summary)
        print(f"Train OOF AP {summary['oof_ap']:.4f} | fold 평균 AP {summary['mean_fold_ap']:.4f}")
    else:
        print("단일 fold 동작 점검 완료")
    save_json(folder / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["check", "smoke", "cv"], nargs="?", default="smoke")
    parser.add_argument("--features", choices=list(FEATURES), type=int, default=76)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--dropout", type=float, default=0.0)
    run(**vars(parser.parse_args()))
