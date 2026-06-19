"""
latency_logger_module.py
------------------------
탐지 파이프라인의 처리 시간과 FPS를 CSV 파일로 기록하는 모듈이다.

전체 흐름
1. pipeline_module에서 각 단계별 처리 시간을 ms 단위로 전달받는다.
2. 전체 처리 시간으로 FPS를 계산한다.
3. outputs/logs/latency_log_날짜시간.csv 파일에 한 줄씩 누적 저장한다.

이 모듈이 필요한 이유
- 시뮬레이션 연동에서는 정확도뿐 아니라 실시간성이 중요하다.
- detection / crop / classification / visualization 중 어느 단계가 느린지 확인할 수 있다.
- 이미지별 total_time_ms와 fps를 기록하여 모델 크기 또는 imgsz 비교 근거로 사용할 수 있다.
"""

import csv
from datetime import datetime
from pathlib import Path

# detecting.config:
# 기본 로그 저장 폴더(outputs/logs)를 가져오기 위해 사용
from detecting import config


# latency_log.csv에 저장할 컬럼 이름 목록
FIELDNAMES = [
    "image_name",
    "detection_time_ms",
    "crop_time_ms",
    "classification_time_ms",
    "visualization_time_ms",
    "total_time_ms",
    "fps",
    "tank_count",
]

_current_log_path: Path | None = None


def _build_default_log_path(created_at: datetime) -> Path:
    """현재 실행 시각을 이용해 이번 시뮬레이션에서 사용할 새 CSV 경로를 만든다."""
    timestamp = created_at.strftime("%Y%m%d_%H%M%S")
    csv_path = config.LOG_OUTPUT_DIR / f"latency_log_{timestamp}.csv"

    # 같은 초 안에서 restart가 여러 번 눌려도 기존 CSV를 덮어쓰지 않도록 번호를 붙임.
    if not csv_path.exists():
        return csv_path

    index = 1
    while True:
        candidate_path = config.LOG_OUTPUT_DIR / f"latency_log_{timestamp}_{index}.csv"
        if not candidate_path.exists():
            return candidate_path
        index += 1


def _build_run_info(created_at: datetime) -> str:
    """CSV 첫 번째 칸에 넣을 실행 정보 문자열을 만듦"""
    return (
        f"기록시작={created_at.strftime('%Y-%m-%d %H:%M:%S')}, "
        f"탐지모델={Path(config.MODEL1_PATH).name}, "
        f"분류모델={Path(config.MODEL2_PATH).name}"
    )


def _write_csv_start_rows(csv_path: Path, created_at: datetime) -> None:
    """새 CSV 파일의 첫 줄에는 실행 정보, 둘째 줄에는 latency 컬럼명을 기록"""
    with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow([_build_run_info(created_at)])

        dict_writer = csv.DictWriter(file, fieldnames=FIELDNAMES)
        dict_writer.writeheader()


def start_new_latency_log(log_path: str | Path | None = None) -> Path:
    """
    새 latency CSV 파일을 시작하는 함수
    시뮬레이션에서 restart가 눌릴 때 이 함수를 호출하면 이후 latency 기록은 새 CSV로 저장
    """
    global _current_log_path

    config.LOG_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    created_at = datetime.now()
    csv_path = Path(log_path) if log_path else _build_default_log_path(created_at)

    if csv_path.parent:
        csv_path.parent.mkdir(parents=True, exist_ok=True)

    _write_csv_start_rows(csv_path, created_at)
    _current_log_path = csv_path
    return csv_path


def log_latency(
    image_name: str,
    detection_time_ms: float,
    crop_time_ms: float,
    classification_time_ms: float,
    visualization_time_ms: float,
    total_time_ms: float,
    tank_count: int,
    log_path: str | Path | None = None,
) -> Path:
    """
    한 이미지 또는 한 프레임의 처리 시간 정보를 CSV에 기록하는 함수

    Parameters
    ----------
    image_name
        처리한 이미지 이름 또는 프레임 이름
    detection_time_ms
        Model1 객체 탐지에 걸린 시간(ms)
    crop_time_ms
        Tank crop 생성에 걸린 시간(ms)
    classification_time_ms
        Model2 위험도 분류에 걸린 시간(ms)
    visualization_time_ms
        bbox 시각화에 걸린 시간(ms)
    total_time_ms
        전체 파이프라인 처리 시간(ms)
    tank_count
        해당 이미지에서 crop된 Tank 개수
    log_path
        직접 지정할 CSV 경로이다. None이면 이번 시뮬레이션용으로 생성된 새 CSV를 사용

    Returns
    -------
    Path
        저장된 CSV 파일 경로
    """
    global _current_log_path

    # 로그 폴더가 없으면 생성
    config.LOG_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # log_path가 직접 들어오면 해당 경로를 사용하고, 아니면 현재 시뮬레이션용 CSV를 사용한다.
    # 아직 CSV가 시작되지 않았다면 첫 latency 기록 시점에 새 CSV를 자동 생성한다.
    if log_path is not None:
        csv_path = Path(log_path)
        if not csv_path.exists() or csv_path.stat().st_size == 0:
            start_new_latency_log(csv_path)
    else:
        if _current_log_path is None:
            start_new_latency_log()
        csv_path = _current_log_path

    # FPS 계산식이다.
    # total_time_ms는 1프레임 처리 시간(ms)이므로 1000 / ms로 초당 프레임 수를 계산
    fps = 1000.0 / total_time_ms if total_time_ms > 0 else 0.0

    # CSV에 저장할 한 행(row)을 구성
    # round를 적용하여 소수점이 너무 길게 저장되지 않도록 함
    row = {
        "image_name": image_name,
        "detection_time_ms": round(detection_time_ms, 3),
        "crop_time_ms": round(crop_time_ms, 3),
        "classification_time_ms": round(classification_time_ms, 3),
        "visualization_time_ms": round(visualization_time_ms, 3),
        "total_time_ms": round(total_time_ms, 3),
        "fps": round(fps, 3),
        "tank_count": tank_count,
    }

    # append 모드로 열어 기존 로그 뒤에 계속 누적 저장
    with csv_path.open("a", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDNAMES)
        writer.writerow(row)

    return csv_path
