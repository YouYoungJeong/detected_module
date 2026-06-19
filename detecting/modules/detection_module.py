"""
detection_module.py
-------------------
Model1 객체 탐지 모델을 불러와 이미지 안의 객체를 탐지하는 모듈이다.

전체 흐름
1. ObjectDetector 객체를 생성한다.
2. YOLO 모델 가중치(.pt)를 필요할 때 한 번만 로드한다.
3. 입력 이미지에 대해 객체 탐지를 수행한다.
4. bbox, confidence, class name, center 좌표를 dict 형태로 정리한다.
5. Tank / House / Human / car 등 TARGET_CLASSES에 포함된 클래스만 반환한다.

이 모듈이 필요한 이유
- 시뮬레이션 프레임에서 객체 위치를 찾는 첫 번째 단계이다.
- 반환되는 bbox와 center 좌표는 이후 crop, 위험도 분류, LiDAR 거리 융합에 사용된다.
"""

from __future__ import annotations
import os

# typing.Any:
# YOLO 모델 객체, 이미지 입력, 결과 dict 등 타입이 다양하게 들어올 수 있어 사용한다.
from typing import Any

# detecting.config:
# Model1 경로, 이미지 크기, confidence threshold, 대상 클래스 목록을 가져오기 위해 사용한다.
from detecting import config


# Windows / Anaconda / PyTorch / Ultralytics 조합에서 libiomp5md.dll 중복 초기화 오류가 발생할 수 있다.
# 이 환경변수는 해당 오류를 우회하기 위한 설정
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


def _display_class_name(class_name: str) -> str:
    """
    화면 또는 시뮬레이션 응답에 표시할 클래스 이름을 반환하는 내부 함수
    현재는 원래 class_name을 그대로 반환
    추후 클래스 이름을 한글로 바꾸거나, 시뮬레이터가 요구하는 이름으로 매핑해야 할 때
    이 함수만 수정하면 됨
    """
    return class_name


class ObjectDetector:
    """
    Model1 YOLO 객체 탐지 모델을 관리하는 클래스

    주요 역할
    - YOLO Detection 모델 가중치 로드
    - 이미지 추론 실행
    - 탐지 결과를 pipeline에서 사용하기 쉬운 dict 형태로 변환

    객체로 만든 이유
    - 모델을 매번 새로 로드하면 시간이 오래 걸린다.
    - ObjectDetector 인스턴스 안에 self._model을 저장해두면 최초 1회만 로드하고 재사용할 수 있다.
    """

    def __init__(
        self,
        model_path: str | os.PathLike[str] = config.MODEL1_PATH,
        imgsz: int = config.MODEL1_IMGSZ,
        conf_threshold: float = config.MODEL1_CONF_THRESHOLD,
        target_classes: set[str] | None = None,
    ) -> None:
        """
        ObjectDetector 초기화 함수

        Parameters
        ----------
        model_path
            Model1 YOLO Detection 모델 가중치(.pt) 경로
        imgsz
            YOLO 추론 입력 이미지 크기
        conf_threshold
            객체 탐지 confidence threshold.
        target_classes
            최종 결과로 유지할 클래스 이름 집합. None이면 config.TARGET_CLASSES를 사용.
        """
        # YOLO에 전달하기 쉽도록 모델 경로를 문자열로 변환한다.
        self.model_path = str(model_path)

        # 추론 이미지 크기와 confidence threshold를 저장한다.
        self.imgsz = imgsz
        self.conf_threshold = conf_threshold

        # 사용할 클래스 목록이다. None이면 config.py에 정의된 기본 대상 클래스를 사용한다.
        self.target_classes = target_classes or config.TARGET_CLASSES

        # 실제 YOLO 모델 객체를 저장할 변수이다.
        # 처음에는 None이고, _load_model()이 호출될 때 실제 모델을 로드한다.
        self._model = None

    def _load_model(self) -> Any:
        """
        YOLO 모델을 지연 로딩(lazy loading)하는 내부 함수

        Returns
        -------
        Any
            ultralytics.YOLO 모델 객체

        지연 로딩을 사용하는 이유
        - 프로그램 시작과 동시에 모델을 로드하지 않고, 실제 detect가 필요할 때 로드한다.
        - 한 번 로드한 모델은 self._model에 저장하여 다음 추론부터 재사용한다.
        """
        if self._model is None:
            # ultralytics.YOLO:
            # YOLO .pt 가중치를 로드하고 predict를 수행하기 위해 사용한다.
            # import를 함수 내부에 둔 이유는 모듈 import 시점의 무거운 로딩을 줄이기 위해서이다.
            from ultralytics import YOLO

            self._model = YOLO(self.model_path)
        return self._model

    def detect(self, image: str | os.PathLike[str] | Any) -> list[dict[str, Any]]:
        """
        입력 이미지에서 객체를 탐지하는 함수

        Parameters
        ----------
        image
            이미지 파일 경로, PIL Image, numpy array 등 Ultralytics YOLO가 받을 수 있는 입력이다.

        Returns
        -------
        list[dict[str, Any]]
            탐지 결과 리스트이다.

        반환 dict 주요 값
        - class_id: 모델 내부 클래스 번호
        - class_name: 모델이 예측한 원본 클래스 이름
        - confidence: 탐지 confidence
        - bbox_xyxy: [x1, y1, x2, y2] 형식 bbox
        - center_x, center_y: bbox 중심 좌표
        - className: 시뮬레이터 응답용 클래스 이름
        - bbox: 시뮬레이터 응답용 bbox
        - color: 시각화 bbox 기본 색상
        """
        # 모델이 아직 로드되지 않았다면 로드하고, 이미 로드되었다면 재사용한다.
        model = self._load_model()

        # YOLO 객체 탐지를 실행한다.
        # [0]을 붙이는 이유는 predict 결과가 이미지별 리스트 형태로 반환되기 때문이다.
        result = model.predict(
            source=image,
            imgsz=self.imgsz,
            conf=self.conf_threshold,
            verbose=False,
        )[0]

        # 클래스 이름 매핑 정보이다.
        # result.names가 있으면 그것을 사용하고, 없으면 model.names를 사용한다.
        names = result.names or model.names

        # YOLO가 반환한 bbox 결과이다.
        boxes = result.boxes

        # 탐지된 박스가 없으면 빈 리스트를 반환한다.
        if boxes is None or boxes.data is None:
            return []

        # 최종 탐지 결과를 담을 리스트이다.
        detections: list[dict[str, Any]] = []

        # boxes.data는 보통 [x1, y1, x2, y2, confidence, class_id] 구조이다.
        # cpu().numpy()를 사용하는 이유는 GPU tensor를 Python/numpy에서 다루기 쉽게 바꾸기 위해서이다.
        for raw_box in boxes.data.cpu().numpy():
            x1, y1, x2, y2, confidence, class_id = raw_box[:6]

            # class_id는 float 형태로 들어올 수 있으므로 int로 변환한다.
            class_id_int = int(class_id)

            # names가 dict인 경우와 list인 경우를 모두 처리한다.
            class_name = names[class_id_int] if isinstance(names, dict) else names[class_id_int]

            # 최종 사용 대상 클래스가 아니면 결과에서 제외한다.
            if self.target_classes and class_name not in self.target_classes:
                continue

            # bbox 좌표를 float 리스트로 정리한다.
            bbox = [float(x1), float(y1), float(x2), float(y2)]

            # bbox 중심 좌표를 계산한다.
            # 이 값은 LiDAR 거리값과 연결할 때 기준점으로 사용할 수 있다.
            center_x = (bbox[0] + bbox[2]) / 2.0
            center_y = (bbox[1] + bbox[3]) / 2.0

            # 시뮬레이션 응답이나 표시용 클래스 이름이다.
            display_name = _display_class_name(str(class_name))

            # 후속 모듈에서 사용하기 쉬운 dict 형태로 탐지 결과를 저장한다.
            detections.append(
                {
                    "class_id": class_id_int,
                    "class_name": str(class_name),
                    "confidence": float(confidence),
                    "bbox_xyxy": bbox,
                    "center_x": center_x,
                    "center_y": center_y,
                    "className": display_name,
                    "bbox": bbox,
                    "color": config.DEFAULT_COLOR,
                    "filled": False,
                    "updateBoxWhileMoving": False,
                }
            )

        return detections


# 기본 ObjectDetector 인스턴스를 저장하는 전역 변수
# detect_objects 함수를 여러 번 호출해도 모델을 한 번만 로드하기 위해 사용
_default_detector: ObjectDetector | None = None


def detect_objects(image: str | os.PathLike[str] | Any) -> list[dict[str, Any]]:
    """
    간단하게 Model1 객체 탐지를 실행할 수 있는 편의 함수

    Parameters
    ----------
    image
        탐지할 이미지 입력

    Returns
    -------
    list[dict[str, Any]]
        ObjectDetector.detect()와 동일한 탐지 결과 리스트

    사용 예시
    - detector 객체를 직접 만들지 않고 detect_objects(image_path)만 호출하고 싶을 때 사용
    """
    global _default_detector

    # 최초 호출 시 기본 detector를 생성
    if _default_detector is None:
        _default_detector = ObjectDetector()

    # 이후 호출부터는 같은 detector와 같은 YOLO 모델을 재사용
    return _default_detector.detect(image)
