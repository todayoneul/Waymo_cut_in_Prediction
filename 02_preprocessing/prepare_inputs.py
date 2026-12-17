# 제출본 전용으로 Train과 Validation만 별도 폴더에 준비한다.
import argparse
import csv
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "06_bev"))
from train_inputs import prefix

ROOT = Path(__file__).resolve().parents[1]
TRAIN, VAL = 117502, 29274
N = TRAIN + VAL


def copy_rows(src, dst):
    # 고정본의 앞 N행만 복사한다. 한 행은 한 줄이며 파일 순서는 Train, Validation이다.
    with src.open("rb", buffering=0) as stream, dst.open("xb") as out:
        out.write(stream.readline())
        remaining = N
        while remaining:
            chunk = stream.read(remaining)
            if not chunk:
                raise ValueError(f"{src.name} 행 수 부족")
            remaining -= chunk.count(b"\n")
            out.write(chunk)
    ids = []
    with dst.open(encoding="utf-8-sig", newline="") as stream:
        for i, row in enumerate(csv.DictReader(stream)):
            if row["split"] != ("train" if i < TRAIN else "validation"):
                raise ValueError(f"{src.name} 분할 순서 불일치")
            ids.append(row["sample_id"])
    if len(set(ids)) != N or len(ids) != N:
        raise ValueError(f"{src.name} ID 중복 또는 누락")
    return ids


def main():
    parser = argparse.ArgumentParser(description="고정본에서 Train과 Validation만 복사")
    parser.add_argument("source", type=Path, help="원본 dataset 폴더")
    parser.add_argument("--bev", type=Path, help="별도 원본 bev_sequences 폴더")
    args = parser.parse_args()
    data = ROOT / "data"
    data.mkdir(exist_ok=True)
    dest = data / "dataset"
    bev = data / "bev_sequences"
    if dest.exists() or (args.bev and bev.exists()):
        raise FileExistsError("기존 데이터를 보호하기 위해 중단합니다. 새 제출 폴더에서 실행하세요.")
    with TemporaryDirectory(dir=data) as temp:
        stage = Path(temp) / "dataset"
        stage.mkdir()
        ids = copy_rows(args.source / "labels.csv", stage / "labels.csv")
        other = copy_rows(args.source / "samples.csv", stage / "samples.csv")
        if set(ids) != set(other):
            raise ValueError("표본 ID 불일치")
        shutil.copyfile(args.source / "feature_names.json", stage / "feature_names.json")
        (stage / "dataset_info.json").write_text(
            json.dumps({"train": TRAIN, "validation": VAL}), encoding="utf-8")
        with ZipFile(args.source / "inputs.npz") as z:
            arrays = {k: prefix(z, k, N) for k in (
                "sample_id", "X_engineered", "X_sequence", "X_basic", "X_bev_packed")}
        if arrays["sample_id"].tolist() != ids:
            raise ValueError("배열의 표본 순서 불일치")
        np.savez(stage / "inputs.npz", **arrays)
        if args.bev:
            seq = Path(temp) / "bev_sequences"
            seq.mkdir()
            for split, numbers in (("train", range(40)), ("validation", range(900, 912))):
                for i in numbers:
                    name = f"{split}_{i:05d}.zip"
                    shutil.copyfile(args.bev / name, seq / name)
            seq.rename(bev)
        stage.rename(dest)
    print(f"Train {TRAIN:,}, Validation {VAL:,}")


if __name__ == "__main__":
    main()
