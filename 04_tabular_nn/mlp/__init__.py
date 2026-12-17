"""정형 특징을 이용한 끼어들기 예측 모델."""

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
team = Path(os.getenv("WAYMO_TEAM_REPO", ROOT.parent)).expanduser().resolve()
if not (team / "src" / "dataset.py").is_file():
    raise ImportError("팀 저장소의 04_tabular_nn에서 실행하거나 WAYMO_TEAM_REPO를 설정하세요.")
sys.path.insert(0, str(team))
