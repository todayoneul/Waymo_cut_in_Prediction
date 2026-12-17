# 실험 6: 현재 속도 plane과 global average pooling을 한 모델에 적용한다.
# train_velocity.py(속도 plane, fold별 표준화)와 train_pool.py(average pooling)를 그대로 불러 쓴다.
# channel width는 --width 옵션으로 정한다.
# --fold 0이면 Train 5-fold, --final이면 Train 전체로 학습한 뒤 Validation 12개 shard를 평가한다(Test는 읽지 않음).
# 사용법: python scripts/bev/train_combo.py <train.py 옵션>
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
