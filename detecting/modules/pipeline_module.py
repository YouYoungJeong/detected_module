from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from detecting import config
from detecting.modules.crop_module import crop_tanks
from detecting.modules.detection_module import ObjectDetector
from detecting.modules.latency_logger_module import log_latency
from detecting.modules.risk_classification_module import RiskClassifier
from detecting.modules.visualization_module import visualize_detections

class DetectingPipeline:
    """
    통합 탐지 파이프라인이다.

    실행 흐름:
    1. Model1 객체 탐지를 실행한다.
    2. 탐지된 객체 중 Tank 바운딩 박스만 crop한다.
    3. Tank crop 이미지에 대해 Model2 위험도 분류를 실행한다.
    4. 결과를 Flask/시뮬레이션에서 사용할 JSON 형식으로 변환한다.
    5. 필요하면 디버깅용 시각화 이미지를 저장한다.
    6. 필요하면 latency와 FPS를 기록한다.
    """

    def __init__(
        self,
        detector: ObjectDetector | None = None,
        risk_classifier: RiskClassifier | None = None,
    ) -> None:
        # 서버가 매 프레임마다 모델을 다시 불러오지 않도록 모델 인스턴스를 유지한다.
        self.detector = detector or ObjectDetector()
        self.risk_classifier = risk_classifier or RiskClassifier()

    def run(
        self,
        image: str | Path | Any,
        save_crop: bool = config.SAVE_CROP,
        save_visualized: bool = config.SAVE_VISUALIZED,
        save_log: bool = config.SAVE_LOG,
    ) -> list[dict[str, Any]]:
        """
        하나의 이미지에 대해 전체 탐지 파이프라인을 실행한다.

        반환되는 리스트는 Flask jsonify()에 바로 사용할 수 있는 형식이다.
        시뮬레이션에서 bbox를 표시할 때는 보통 className, bbox, color 값을 사용한다.
        """
        config.ensure_output_dirs()
        image_name = Path(image).stem if isinstance(image, (str, Path)) else "frame"
        total_start = time.perf_counter()

        # Step 1: Model1 객체 탐지를 실행한다.
        detection_start = time.perf_counter()
        detections = self.detector.detect(image)
        detection_time_ms = (time.perf_counter() - detection_start) * 1000.0

        # Step 2: Model2 입력으로 사용할 Tank 탐지 결과만 crop한다.
        crop_start = time.perf_counter()
        if config.ENABLE_RISK_CLASSIFICATION:
            crops = crop_tanks(
                image=image,
                detections=detections,
                save_crop=save_crop,
                image_name=image_name,
            )
        else:
            crops = []
        crop_time_ms = (time.perf_counter() - crop_start) * 1000.0

        # 거리 연동 전이라도 모든 탐지 결과가 distance 필드를 갖도록 기본값을 넣어둔다.
        for detection in detections:
            detection["distance"] = None

        # Step 3: Tank crop 이미지에 대해 위험도 분류를 실행한다.
        classification_start = time.perf_counter()
        if config.ENABLE_RISK_CLASSIFICATION:
            for crop in crops:
                risk_result = self.risk_classifier.classify(crop["crop_image"])
                detection = detections[crop["detection_index"]]

                risk_label = risk_result.get("risk_label")
                risk_confidence = risk_result.get("risk_confidence")

                detection["risk_label"] = risk_label
                detection["risk_confidence"] = risk_confidence
                detection["riskLabel"] = self._format_risk_label(risk_label)
                detection["riskConfidence"] = risk_confidence
                detection["color"] = config.RISK_COLORS.get(risk_label, config.DEFAULT_COLOR)

        classification_time_ms = (time.perf_counter() - classification_start) * 1000.0

        # Step 4: 내부 탐지 딕셔너리를 시뮬레이션 응답용 딕셔너리로 변환한다.
        results = [self._to_response_item(detection) for detection in detections]

        # Step 5: 설정이 켜져 있으면 로컬 디버깅용 시각화 이미지를 저장한다.
        visualization_start = time.perf_counter()
        if save_visualized:
            visualize_detections(
                image=image,
                results=results,
                save_visualized=True,
                image_name=image_name,
            )
        visualization_time_ms = (time.perf_counter() - visualization_start) * 1000.0

        total_time_ms = (time.perf_counter() - total_start) * 1000.0

        # Step 6: latency와 FPS를 로그로 기록한다.
        if save_log:
            log_latency(
                image_name=image_name,
                detection_time_ms=detection_time_ms,
                crop_time_ms=crop_time_ms,
                classification_time_ms=classification_time_ms,
                visualization_time_ms=visualization_time_ms,
                total_time_ms=total_time_ms,
                tank_count=len(crops),
            )

        return results

    @staticmethod
    def _to_response_item(detection: dict[str, Any]) -> dict[str, Any]:
        """
        내부 탐지 딕셔너리를 /detect 응답 형식으로 변환한다.
        rawClassName에는 원래 모델 클래스 이름을 유지한다.
        className은 시뮬레이터가 색상과 객체 종류를 판단할 때 사용할 수 있으므로 원래 클래스 이름을 유지한다.
        """
        raw_class_name = detection["className"]
        distance = detection.get("distance")
        color_hex = DetectingPipeline._normalize_hex_color(detection.get("color", config.DEFAULT_COLOR))

        item: dict[str, Any] = {
            "rawClassName": raw_class_name,
            "className": raw_class_name,
            "bbox": detection["bbox"],
            "confidence": detection["confidence"],
            # bbox 테두리 색상으로 사용할 HEX 색상 코드이다.
            "color": color_hex,
            # 채움 박스가 아니라 테두리 박스로 표시하기 위해 False로 둔다.
            "filled": False,
            "updateBoxWhileMoving": detection.get("updateBoxWhileMoving", False),
            "centerX": detection["center_x"],
            "centerY": detection["center_y"],
            "distance": distance,
        }

        if raw_class_name == config.TANK_CLASS_NAME:
            item["riskLabel"] = detection.get("riskLabel")
            item["riskConfidence"] = detection.get("riskConfidence")

        if config.SHOW_SIM_DEBUG_LABEL:
            # 시뮬레이터 화면에는 className 값이 표시되므로 필요한 정보만 짧게 붙인다.
            # 원본 클래스 이름은 rawClassName에 따로 유지한다.
            item["className"] = DetectingPipeline._build_sim_label(item)

        return item

    @staticmethod
    def _normalize_hex_color(color: str) -> str:
        """'#00FF00' 또는 '00ff00' 같은 값을 시뮬레이터용 HEX 표기로 통일한다."""
        color_text = str(color).strip()
        if not color_text:
            return str(config.DEFAULT_COLOR).upper()
        if not color_text.startswith("#"):
            color_text = f"#{color_text}"
        return color_text.upper()

    @staticmethod
    def _format_risk_label(risk_label: str | None) -> str | None:
        risk_label_map = {
            "risk_0_safe": "safe",
            "risk_0_low": "low",
            "risk_1_low": "low",
            "risk_2_high": "high",
        }
        return risk_label_map.get(risk_label, risk_label)

    @staticmethod
    def _build_sim_label(item: dict[str, Any]) -> str:
        """
        시뮬레이션 bbox 위에 표시할 텍스트를 만든다.
        실제 거리 데이터가 연결되기 전까지 거리는 N/A로 표시한다.
        """
        distance = item.get("distance")
        distance_text = f"{float(distance):.1f}m" if distance is not None else "N/A"

        label_parts = [
            str(item["rawClassName"]),
            f"conf={float(item['confidence']):.2f}",
        ]

        if item.get("riskLabel"):
            label_parts.append(f"risk={item['riskLabel']}")

        label_parts.append(f"dist={distance_text}")

        return " ".join(label_parts)
