"""
visualization_module.py
-----------------------
탐지 결과를 이미지 위에 bbox와 텍스트로 시각화하는 모듈이다.

전체 흐름
1. 원본 이미지를 RGB 이미지로 연다.
2. detection / pipeline 결과 리스트를 순회한다.
3. bbox 좌표를 기준으로 사각형을 그린다.
4. className, confidence, riskLabel, distance 정보를 텍스트로 표시한다.
5. 필요하면 outputs/visualized 폴더에 결과 이미지를 저장한다.

이 모듈이 필요한 이유
- Model1 탐지 결과와 Model2 위험도 분류 결과가 제대로 연결되었는지 눈으로 확인할 수 있다.
- 이후 LiDAR 거리값이 들어오면 bbox 위에 거리까지 함께 표시할 수 있다.
"""

from __future__ import annotations
from pathlib import Path
from typing import Any

# PIL.Image:
# 이미지를 열고 RGB 변환을 하기 위해 사용한다.
# PIL.ImageDraw:
# bbox 사각형과 텍스트 배경/글자를 이미지 위에 그리기 위해 사용한다.
# PIL.ImageFont:
# 텍스트 표시용 폰트를 불러오기 위해 사용한다.
from PIL import Image, ImageDraw, ImageFont

# detecting.config:
# 기본 색상, 시각화 저장 여부, 저장 폴더 경로를 사용하기 위해 불러온다.
from detecting import config


def _open_image(image: str | Path | Image.Image) -> Image.Image:
    """
    입력 이미지를 PIL RGB 이미지로 변환하는 내부 함수

    Parameters
    ----------
    image
        이미지 파일 경로 또는 PIL Image 객체

    Returns
    -------
    Image.Image
        RGB 형식으로 변환된 PIL 이미지
    """
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    return Image.open(image).convert("RGB")


COLOR_NAME_TO_RGB = {
    "green": (0, 255, 0),
    "yellow": (255, 255, 0),
    "red": (255, 0, 0),
}


def _color_to_rgb(color: str) -> tuple[int, int, int]:
    """
    HEX 또는 색상 이름을 RGB 튜플로 변환하는 내부 함수

    Parameters
    ----------
    color
        '#00FF00' 같은 HEX 색상 문자열 또는 'green' 같은 색상 이름

    Returns
    -------
    tuple[int, int, int]
        (R, G, B) 형태의 정수 튜플

    사용 이유
    - 시뮬레이터 응답 color는 색상 이름을 사용할 수 있고, config.RISK_COLORS는 HEX 문자열로 관리
    - PIL ImageDraw는 RGB 튜플을 사용할 수 있으므로 변환이 필요
    """
    color_text = str(color).strip()
    color_name = color_text.lower()
    if color_name in COLOR_NAME_TO_RGB:
        return COLOR_NAME_TO_RGB[color_name]

    color_text = color_text.lstrip("#")
    return tuple(int(color_text[i : i + 2], 16) for i in (0, 2, 4))


def _get_font(size: int = 16) -> ImageFont.ImageFont:
    """
    bbox 라벨 텍스트에 사용할 폰트를 가져오는 내부 함수

    Parameters
    ----------
    size
        폰트 크기

    Returns
    -------
    ImageFont.ImageFont
        사용 가능한 PIL 폰트 객체

    처리 방식
    - Windows 환경에서는 malgun.ttf 또는 arial.ttf를 우선 사용
    - Linux 환경에서는 DejaVuSans.ttf를 사용
    - 위 폰트가 없으면 PIL 기본 폰트를 사용
    """
    for font_path in (
        "C:/Windows/Fonts/malgun.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(font_path).exists():
            return ImageFont.truetype(font_path, size=size)
    return ImageFont.load_default()


def visualize_detections(
    image: str | Path | Image.Image,
    results: list[dict[str, Any]],
    save_visualized: bool = config.SAVE_VISUALIZED,
    output_dir: str | Path = config.VISUALIZED_OUTPUT_DIR,
    image_name: str | None = None,
) -> tuple[Image.Image, str | None]:
    """
    탐지 결과를 원본 이미지 위에 그리는 함수

    Parameters
    ----------
    image
        원본 이미지 경로 또는 PIL Image 객체
    results
        pipeline_module.DetectingPipeline.run()이 반환한 결과 리스트
    save_visualized
        시각화 이미지를 파일로 저장할지 여부
    output_dir
        시각화 이미지 저장 폴더
    image_name
        저장 파일명에 사용할 이미지 이름이다. None이면 원본 이미지 stem을 사용

    Returns
    -------
    tuple[Image.Image, str | None]
        - 첫 번째 값: bbox가 그려진 PIL Image 객체
        - 두 번째 값: 저장된 이미지 경로. 저장하지 않으면 None
    """
    # 원본 이미지를 RGB 이미지로 연 뒤, 그 위에 그림을 그릴 canvas로 사용
    canvas = _open_image(image)

    # ImageDraw 객체는 사각형과 텍스트를 그리는 데 사용
    draw = ImageDraw.Draw(canvas)

    # bbox 라벨 텍스트에 사용할 폰트를 가져옴
    font = _get_font(16)

    # 각 탐지 결과를 순회하면서 bbox와 라벨을 그림
    for item in results:
        # bbox 키는 응답용 bbox 또는 내부용 bbox_xyxy 둘 중 하나를 사용할 수 있도록 처리
        bbox = item.get("bbox") or item.get("bbox_xyxy")
        if not bbox:
            continue

        # bbox 색상은 위험도 분류 결과에 따라 pipeline_module에서 설정
        # 값이 없으면 config.DEFAULT_COLOR를 사용
        color = item.get("colorHex") or item.get("color", config.DEFAULT_COLOR)
        rgb = _color_to_rgb(color)

        # bbox 좌표를 float로 변환
        x1, y1, x2, y2 = [float(v) for v in bbox]

        # 원본 이미지 위에 bbox 사각형을 그림
        draw.rectangle((x1, y1, x2, y2), outline=rgb, width=3)

        # bbox 위에 표시할 텍스트 조각을 구성
        # 기본적으로 className과 confidence를 표시
        label_parts = [
            item.get("className", item.get("class_name", "object")),
            f"{float(item.get('confidence', 0.0)):.2f}",
        ]

        # Tank 위험도 분류 결과가 있으면 라벨에 추가
        if item.get("riskLabel"):
            label_parts.append(str(item["riskLabel"]))

        # LiDAR 등에서 계산된 거리값이 있으면 라벨에 추가
        if item.get("distance") is not None:
            label_parts.append(f"{float(item['distance']):.1f}m")

        # 최종 표시 문자열
        label = " ".join(label_parts)

        # 텍스트 영역 크기를 계산해서 배경 사각형을 그릴 위치를 정함
        text_bbox = draw.textbbox((x1, y1), label, font=font)
        text_h = text_bbox[3] - text_bbox[1]
        text_w = text_bbox[2] - text_bbox[0]

        # 텍스트가 이미지 위쪽 밖으로 나가지 않도록 y 좌표를 보정
        text_y = max(0, y1 - text_h - 4)

        # 텍스트 가독성을 위해 bbox 색상과 같은 배경 사각형을 먼저 그림
        draw.rectangle((x1, text_y, x1 + text_w + 6, text_y + text_h + 4), fill=rgb)

        # 배경 위에 검정색 텍스트를 그림
        draw.text((x1 + 3, text_y + 2), label, fill=(0, 0, 0), font=font)

    # 저장하지 않는 경우 saved_path는 None으로 유지
    saved_path = None

    # 시각화 저장 옵션이 켜져 있으면 outputs/visualized에 jpg 파일로 저장
    if save_visualized:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        stem = image_name or (Path(image).stem if isinstance(image, (str, Path)) else "image")
        saved_path = output_path / f"{stem}_visualized.jpg"
        canvas.save(saved_path)

    return canvas, str(saved_path) if saved_path else None
