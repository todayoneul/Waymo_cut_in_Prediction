from pathlib import Path
import argparse, hashlib, json
import train

def main():
    out = Path("data/training_runs/ab01-mask-others")
    meta = json.loads((out / "run.json").read_text(encoding="utf8"))
    args = argparse.Namespace(**meta["args"])
    args.repo, args.data, args.out = Path.cwd(), Path(args.data), out
    assert args.mask_others and not args.final and args.fold == 0
    assert hashlib.sha256(Path(train.__file__).read_bytes()).hexdigest() == meta["script_sha256"]
    data = train.Sequences(args.data, args.shards, args.resolution, args.frames, args.channels,
                           return_time=True, target_crop=True, mask_others=True)
    assert data.digests == meta["manifests_sha256"]
    device = train.pick_device(args.device)
    loader = train.make_loader(data, args.batch, args.workers, device)
    for fold, fit, monitor, outer in train.fold_partitions(data.y, data.groups, args.seed):
        folder = out / f"fold-{fold}"
        if (folder / "summary.json").is_file() and (folder / "predictions.csv").is_file():
            print("Preserved", fold)
            continue
        if folder.exists():
            raise RuntimeError(f"Archive incomplete fold before restart: {folder}")
        train.run_fold(args, data, loader, fold, fit, monitor, outer, device)

if __name__ == "__main__":
    main()
