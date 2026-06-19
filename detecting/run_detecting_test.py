"""
run_detecting_test.py
---------------------
로컬에서 detecting 파이프라인이 정상 동작하는지 테스트하는 실행 파일이다.

전체 흐름
1. config.TEST_IMAGES_DIR 폴더에서 테스트 이미지를 찾는다.
2. DetectingPipeline 객체를 생성한다.
3. 각 이미지에 대해 pipeline.run()을 실행한다.
4. 탐지 클래스, confidence, bbox, center 좌표, Tank 위험도 결과를 콘솔에 출력한다.
5. config 설정에 따라 crop / 시각화 이미지 / latency log가 저장된다.

사용 목적
- Flask 또는 시뮬레이션에 붙이기 전에 단독으로 탐지 파이프라인을 검증한다.
- 모델 경로, 이미지 크기, 저장 옵션, 결과 포맷이 정상인지 확인한다.

실행 예시
    python run_detecting_test.py
"""

# pathlib.Path:
# 테스트 이미지 폴더 경로를 다루고, 파일 확장자와 파일명을 확인하기 위해 사용한다.
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# detecting.config:
# 테스트 이미지 폴더, crop 저장 여부, 시각화 저장 여부, 로그 저장 여부 같은 설정값을 사용하기 위해 불러온다.
from detecting import config

# DetectingPipeline:
# Model1 탐지 → Tank crop → Model2 위험도 분류 → 시각화/로그 저장 전체 흐름을 실행하기 위해 사용한다.
from detecting.modules.pipeline_module import DetectingPipeline


# 테스트 이미지로 인정할 확장자 목록이다.
# test_images 폴더 안에서 이 확장자를 가진 파일만 파이프라인에 입력한다.
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_test_images(test_dir: Path) -> list[Path]:
    """
    테스트 이미지 폴더에서 이미지 파일 목록을 찾는 함수이다.

    Parameters
    ----------
    test_dir
        테스트 이미지가 들어있는 폴더 경로이다.

    Returns
    -------
    list[Path]
        이미지 확장자를 가진 파일 경로 리스트이다.
        파일명 기준으로 정렬하여 반환한다.

    역할
    - 폴더가 없으면 빈 리스트를 반환한다.
    - jpg, jpeg, png, bmp, webp 파일만 테스트 대상으로 사용한다.
    """
    # 테스트 폴더가 없으면 실행할 이미지가 없으므로 빈 리스트를 반환한다.
    if not test_dir.exists():
        return []

    # test_dir 바로 아래 파일 중 이미지 확장자에 해당하는 파일만 골라 정렬한다.
    return sorted(path for path in test_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)


def main() -> None:
    """
    테스트 실행의 시작점이 되는 함수이다.

    처리 순서
    1. test_images 폴더에서 이미지 목록을 가져온다.
    2. 이미지가 없으면 안내 메시지를 출력하고 종료한다.
    3. DetectingPipeline을 생성한다.
    4. 이미지마다 pipeline.run()을 실행한다.
    5. 결과를 콘솔에 보기 쉽게 출력한다.
    """
    # config.py에 설정된 test_images 폴더에서 테스트 이미지 목록을 찾는다.
    images = find_test_images(config.TEST_IMAGES_DIR)

    # 테스트 이미지가 없으면 안내 메시지를 출력하고 종료한다.
    if not images:
        print(f"No test images found: {config.TEST_IMAGES_DIR}")
        return

    # 전체 탐지 파이프라인 객체를 생성한다.
    # 내부에서 ObjectDetector(Model1)와 RiskClassifier(Model2)를 생성하고 재사용한다.
    pipeline = DetectingPipeline()

    # 테스트 이미지들을 한 장씩 처리한다.
    for image_path in images:
        print(f"\nimage: {image_path.name}")

        # 현재 이미지에 대해 전체 파이프라인을 실행한다.
        results = pipeline.run(
            image_path,
            save_crop=config.SAVE_CROP,
            save_visualized=config.SAVE_VISUALIZED,
            save_log=config.SAVE_LOG,
        )

        # 탐지 결과가 없으면 none을 출력하고 다음 이미지로 넘어간다.
        if not results:
            print("detections: none")
            continue

        # 탐지 결과를 하나씩 콘솔에 출력한다.
        for item in results:
            print(f"class: {item['className']}")
            print(f"confidence: {item['confidence']:.4f}")
            print(f"bbox: {item['bbox']}")
            print(f"center: ({item['centerX']:.1f}, {item['centerY']:.1f})")

            # Tank 객체처럼 위험도 분류 결과가 있는 경우에만 출력한다.
            if item.get("riskLabel") is not None:
                print(f"risk: {item['riskLabel']} ({item['riskConfidence']:.4f})")


# 이 파일을 직접 실행했을 때만 main()을 실행한다.
# 다른 파일에서 import될 때는 테스트가 자동 실행되지 않도록 하기 위한 Python 표준 패턴이다.
if __name__ == "__main__":
    main()
