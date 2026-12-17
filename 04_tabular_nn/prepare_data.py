"""4장 MLP 학습에 쓰는 데이터 폴더를 만든다."""
# 4장 실험은 사람 검토 반영 전(11월 20일) 구축본에서 고른 76개 변수를 쓴다.
# 배포 데이터(11월 23일)의 선택 목록과는 4개가 다르고,
# 추가 변수 계산에 필요한 dvx가 빠져 있어 그대로는 학습할 수 없다.
# 데이터 파일은 그대로 연결하고 feature_names.json의 선택 목록만
# results/final_model.json에 기록된 76개로 바꾼 폴더를 만든다.
#
# 사용법 (04_tabular_nn 폴더에서 실행)
#   python prepare_data.py
#   $env:WAYMO_DATA_DIR = "..\data\dataset_mlp"      (PowerShell)
#   export WAYMO_DATA_DIR=../data/dataset_mlp         (bash)
#   python -m mlp.final_fit
#   python -m mlp.final_validation <final_fit이 출력한 실행 ID>
import argparse
import json
import os
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEAM = HERE.parent
FEATURES = 76


def selected_names():
    # 최종 모델 기록의 앞 76개가 4장의 기본 입력이다.
    record = json.loads((HERE / "results" / "final_model.json").read_text(encoding="utf-8"))
    names = record["names"][:FEATURES]
    if len(set(names)) != FEATURES:
        raise ValueError("final_model.json의 변수 목록을 확인하세요.")
    return names


def link_or_copy(source, target):
    # 같은 디스크면 하드 링크로 용량을 아끼고, 안 되면 복사한다.
    if target.exists():
        target.unlink()
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def prepare(source, target):
    source = Path(source).expanduser().resolve()
    target = Path(target).expanduser().resolve()
    if source == target:
        raise ValueError("원본과 다른 폴더를 지정하세요.")
    if not (source / "inputs.npz").is_file():
        raise FileNotFoundError(f"{source}에 inputs.npz가 없습니다.")
    meta = json.loads((source / "feature_names.json").read_text(encoding="utf-8"))
    names = selected_names()
    missing = [n for n in names if n not in meta["X_engineered"]]
    if missing:
        raise ValueError(f"데이터에 없는 변수: {missing}")
    target.mkdir(parents=True, exist_ok=True)
    for path in source.iterdir():
        if path.is_file() and path.name != "feature_names.json":
            link_or_copy(path, target / path.name)
    before = meta["selected_engineered"]
    meta["selected_engineered"] = names
    (target / "feature_names.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                               encoding="utf-8")
    print("4장 목록에만 있음:", [n for n in names if n not in before])
    print("배포 목록에만 있음:", [n for n in before if n not in names])
    print("완성:", target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=os.environ.get("WAYMO_DATA_DIR") or TEAM / "data" / "dataset",
                        help="배포 데이터 폴더 (기본: data/dataset)")
    parser.add_argument("--target", default=TEAM / "data" / "dataset_mlp",
                        help="만들 폴더 (기본: data/dataset_mlp)")
    args = parser.parse_args()
    prepare(args.source, args.target)

