"""
crop_module.py
--------------
Model1 객체 탐지 결과 중 Tank 객체만 잘라내는 모듈이다.

전체 흐름
1. 원본 이미지를 RGB 이미지로 연다.
2. detection 결과 리스트에서 className이 Tank인 객체만 찾는다.
3. Tank bbox 좌표를 이미지 범위 안으로 보정한다.
4. bbox 영역을 crop하여 PIL Image 객체로 만든다.
5. 필요하면 crop 이미지를 outputs/crops 폴더에 저장한다.
6. crop 이미지와 원래 detection index, bbox, center 좌표 등을 함께 반환한다.

이 모듈이 필요한 이유
- Model2 위험도 분류 모델은 전체 이미지가 아니라 Tank 부분 이미지만 입력으로 사용한다.
- 따라서 Model1이 찾은 Tank bbox를 기준으로 crop 이미지를 만들어 Model2에 전달해야 한다.
"""

from __future__ import annotations
from pathlib import Path

# typing.Any:
# detection 결과 dict 안에는 문자열, 숫자, 리스트, 이미지 객체 등 여러 타입이 섞일 수 있으므로 사용한다.
from typing import Any

# PIL.Image:
# 이미지 파일을 열고, RGB 변환을 하고, bbox 영역을 crop하기 위해 사용한다.
from PIL import Image

# detecting.config:
# Tank 클래스명, crop 저장 여부, crop 저장 폴더 같은 공통 설정값을 사용하기 위해 불러온다.
from detecting import config


def _open_image(image: str | Path | Image.Image) -> Image.Image:
    """
    입력 이미지를 PIL RGB 이미지로 변환하는 내부 함수이다.

    Parameters
    ----------
    image
        이미지 파일 경로(str 또는 Path) 또는 이미 열린 PIL Image 객체이다.

    Returns
    -------
    Image.Image
        RGB 형식으로 변환된 PIL 이미지이다.

    역할
    - 이미지가 이미 PIL Image이면 RGB로 변환해서 반환한다.
    - 이미지가 파일 경로이면 파일을 열고 RGB로 변환해서 반환한다.

    RGB로 변환하는 이유
    - grayscale, RGBA 등 이미지 형식이 달라도 이후 crop / 저장 과정에서 일관되게 처리하기 위해서이다.
    """
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    return Image.open(image).convert("RGB")


def crop_tanks(
    image: str | Path | Image.Image,
    detections: list[dict[str, Any]],
    save_crop: bool = config.SAVE_CROP,
    output_dir: str | Path = config.CROP_OUTPUT_DIR,
    image_name: str | None = None,
) -> list[dict[str, Any]]:
    """
    탐지 결과 중 Tank 객체만 crop해서 반환하는 함수이다.

    Parameters
    ----------
    image
        원본 이미지 경로 또는 PIL Image 객체이다.
    detections
        detection_module.ObjectDetector.detect()가 반환한 객체 탐지 결과 리스트이다.
    save_crop
        crop 이미지를 파일로 저장할지 여부이다.
    output_dir
        crop 이미지를 저장할 폴더 경로이다.
    image_name
        저장 파일명에 사용할 원본 이미지 이름이다. None이면 이미지 경로의 stem을 사용한다.

    Returns
    -------
    list[dict[str, Any]]
        Tank crop 결과 리스트이다.
        각 원소에는 crop_image, crop_path, bbox_xyxy, center_x, center_y 등이 들어간다.

    반환 dict 주요 값
    - detection_index: 원본 detections 리스트에서 해당 Tank가 몇 번째 detection인지 나타낸다.
      이후 pipeline_module에서 crop 결과와 원래 detection 결과를 다시 연결할 때 사용한다.
    - crop_image: Model2에 입력할 Tank crop 이미지이다.
    - crop_path: save_crop=True일 때 저장된 crop 이미지 경로이다.
    - bbox_xyxy: 원본 이미지 기준 Tank bbox 좌표이다.
    - center_x, center_y: 원본 이미지 기준 bbox 중심 좌표이다.
      LiDAR 거리 융합 시 2D bbox 중심점으로 사용할 수 있다.
    - detection_confidence: Model1이 Tank라고 판단한 confidence이다.
    """
    # 원본 이미지를 PIL RGB 이미지로 통일한다.
    source_image = _open_image(image)

    # 이미지 크기를 가져와 bbox 좌표가 이미지 범위를 벗어나지 않도록 보정할 때 사용한다.
    width, height = source_image.size

    # crop 저장 경로를 Path 객체로 변환한다.
    output_path = Path(output_dir)

    # crop 이미지를 저장하는 옵션이면 저장 폴더를 미리 생성한다.
    if save_crop:
        output_path.mkdir(parents=True, exist_ok=True)

    # crop 이미지 파일명 앞부분에 사용할 이름을 정한다.
    # image_name이 직접 들어오면 그것을 사용하고, 아니면 이미지 파일명에서 확장자를 제외한 stem을 사용한다.
    stem = image_name or (Path(image).stem if isinstance(image, (str, Path)) else "image")

    # 최종 crop 결과를 담을 리스트이다.
    crops: list[dict[str, Any]] = []

    # 전체 detection 결과를 순회하면서 Tank 객체만 처리한다.
    for detection_index, detection in enumerate(detections):
        # Tank가 아닌 객체는 Model2 위험도 분류 대상이 아니므로 건너뛴다.
        if detection.get("className") != config.TANK_CLASS_NAME:
            continue

        # bbox_xyxy는 [x1, y1, x2, y2] 형식의 좌표이다.
        x1, y1, x2, y2 = detection["bbox_xyxy"]

        # bbox 좌표를 이미지 범위 안으로 제한한다.
        # round 후 int로 바꾸는 이유는 PIL crop 함수가 정수 좌표를 사용하기 때문이다.
        left = max(0, min(width, int(round(x1))))
        top = max(0, min(height, int(round(y1))))
        right = max(0, min(width, int(round(x2))))
        bottom = max(0, min(height, int(round(y2))))

        # 좌표가 잘못되어 너비 또는 높이가 0 이하이면 crop할 수 없으므로 건너뛴다.
        if right <= left or bottom <= top:
            continue

        # 원본 이미지에서 Tank bbox 영역만 잘라낸다.
        crop_image = source_image.crop((left, top, right, bottom))

        # crop 저장 옵션이 꺼져 있으면 crop_path는 None으로 유지한다.
        crop_path = None

        # crop 저장 옵션이 켜져 있으면 outputs/crops에 jpg 파일로 저장한다.
        if save_crop:
            crop_path = output_path / f"{stem}_tank{len(crops)}.jpg"
            crop_image.save(crop_path)

        # crop 이미지와 원본 detection 연결에 필요한 정보를 함께 저장한다.
        crops.append(
            {
                "detection_index": detection_index,
                "crop_image": crop_image,
                "crop_path": str(crop_path) if crop_path else None,
                "bbox_xyxy": detection["bbox_xyxy"],
                "center_x": detection["center_x"],
                "center_y": detection["center_y"],
                "detection_confidence": detection["confidence"],
            }
        )

    return crops