# 중단된 Train CV를 run.json에서 이어서 실행한다. 끝난 fold는 유지한다.
# train.py는 optimizer 상태를 저장하지 않아 중단된 fold는 같은 seed와 설정으로
# epoch 1부터 다시 학습한다.
# 사용법(저장소 루트): python scripts/bev/resume_cv.py data/training_runs/<run>
import argparse
import hashlib
import json
import sys
from pathlib import Path

import train


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--workers", type=int, help="DataLoader workers for the resumed folds (loading only)")
    cli = parser.parse_args()
    out = cli.run
    meta = json.loads((out / "run.json").read_text(encoding="utf8"))
    args = argparse.Namespace(**meta["args"])
    args.repo, args.data, args.out = Path.cwd(), Path(args.data), out
    if args.final or args.tune or args.fold != 0:
        parser.error("Train 5-fold runs only")
    here = Path(__file__).resolve().parent
    if digest(here / "train.py") != meta["script_sha256"]:
        raise RuntimeError("train.py changed since the run started")
    for name, value in meta.get("extra_sources", {}).items():
        if digest(here / name) != value:
            raise RuntimeError(f"{name} changed since the run started")
    sequences, run_fold = train.Sequences, train.run_fold
    if getattr(args, "pool", None):
        from train_pool import configure
        factory = train.network
        train.network = lambda *a, **k: configure(factory(*a, **k), args.pool)
    if meta.get("velocity_planes"):
        import train_velocity
        sequences, run_fold = train_velocity.Motion, train_velocity.run
    has_time = args.time_weight > 0
    data = sequences(args.data, args.shards, args.resolution, args.frames, args.channels, args.mirror,
                     return_time=has_time, target_crop=args.target_crop,
                     **({"mask_others": True} if getattr(args, "mask_others", False) else {}))
    if data.digests != meta["manifests_sha256"]:
        raise RuntimeError("Train manifests changed")
    if cli.workers is not None:
        # worker는 표본 읽기만 한다. 표본 순서는 main process의 seed로 고정된다.
        args.workers = cli.workers
    device = train.pick_device(args.device)
    loader = train.make_loader(data, args.batch, args.workers, device)
    for fold, fit, monitor, outer in train.fold_partitions(data.y, data.groups, args.seed):
        folder = out / f"fold-{fold}"
        if (folder / "summary.json").is_file() and (folder / "predictions.csv").is_file():
            print("Kept finished fold", fold, flush=True)
            continue
        if folder.exists():
            raise RuntimeError(f"Move the interrupted {folder} aside before resuming")
        record = out / "resume.json"
        log = json.loads(record.read_text(encoding="utf8")) if record.exists() else []
        log.append(dict(fold=fold, workers=args.workers))
        record.write_text(json.dumps(log, indent=2) + "\n", encoding="utf8")
        run_fold(args, data, loader, fold, fit, monitor, outer, device)


if __name__ == "__main__":
    sys.exit(main())
