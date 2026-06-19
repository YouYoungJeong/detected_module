from pathlib import Path


# detecting 폴더 기준 경로입니다.
BASE_DIR = Path(__file__).resolve().parent

# Model1 객체 탐지 모델 경로입니다.
# 시뮬레이션 이미지에서 House, Human, Tank, car를 탐지
MODEL1_PATH = BASE_DIR / "weights" / "model1" / "model1_yolo26n_640_hardcase_ft20_best.pt"

# Model2 위험도 분류 모델 경로입니다.
# Model1이 찾은 Tank 영역을 crop한 뒤 risk_0_safe, risk_1_low, risk_2_high로 분류
MODEL2_PATH = BASE_DIR / "weights" / "model2" / "model2_v2_yolo26n_cls_imgsz224_best.pt"

# 각 모델 추론에 사용할 입력 이미지 크기입니다.
MODEL1_IMGSZ = 320
MODEL2_IMGSZ = 320

# confidence threshold입니다.
# 이 값보다 낮은 탐지/분류 결과는 신뢰도가 낮은 것으로 처리
MODEL1_CONF_THRESHOLD = 0.25
MODEL2_CONF_THRESHOLD = 0.25

# 탱크 위험 분류보다 시뮬레이션 FPS가 더 중요한 경우 False로 설정
ENABLE_RISK_CLASSIFICATION = True

# Model1에서 최종 응답에 포함할 클래스 목록
TARGET_CLASSES = {
    "House",
    "Human",
    "Tank",
    "car",
}

# 위험도 분류를 적용할 대상 클래스 이름
TANK_CLASS_NAME = "Tank"

# Model2 위험도 클래스 이름과 각 위험도별 bbox 색상
RISK_CLASSES = ("risk_0_safe", "risk_1_low", "risk_2_high")
RISK_COLORS = {
    "risk_0_safe": "#00FF00",
    "risk_1_low": "#FFFF00",
    "risk_2_high": "#FF0000",
}

# 위험도 정보가 없거나 Tank가 아닌 객체에 사용할 기본 bbox 색상
DEFAULT_COLOR = "#808080"

# 실시간 시뮬레이션 중에는 디버그 파일 생성을 줄이기 위해 기본값을 False로 둠
# crop 또는 시각화 결과를 파일로 확인하고 싶을 때만 True로 바꿈
SAVE_CROP = False
SAVE_VISUALIZED = False

# latency와 FPS를 CSV로 기록할지 여부
SAVE_LOG = True

# 시뮬레이션 화면 라벨에 클래스명, confidence, 위험도, 거리 정보를 함께 표시할지 여부입니다.
# True이면 className은 화면 표시용 문구가 되고, 원래 클래스명은 rawClassName에 유지됩니다.
SHOW_SIM_DEBUG_LABEL = True

# 출력 폴더 경로
OUTPUT_DIR = BASE_DIR / "outputs"
CROP_OUTPUT_DIR = OUTPUT_DIR / "crops"
VISUALIZED_OUTPUT_DIR = OUTPUT_DIR / "visualized"
LOG_OUTPUT_DIR = OUTPUT_DIR / "logs"

# run_detecting_test.py에서 사용할 테스트 이미지 폴더입니다.
TEST_IMAGES_DIR = BASE_DIR / "test_images"


def ensure_output_dirs() -> None:
    """결과 저장에 필요한 outputs 하위 폴더들을 생성."""
    for path in (OUTPUT_DIR, CROP_OUTPUT_DIR, VISUALIZED_OUTPUT_DIR, LOG_OUTPUT_DIR):
        path.mkdir(parents=True, exist_ok=True)
