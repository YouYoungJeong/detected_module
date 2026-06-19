"""
risk_classification_module.py
-----------------------------
Model2 위험도 분류 모델을 불러와 Tank crop 이미지의 위험도를 분류하는 모듈이다.

전체 흐름
1. RiskClassifier 객체를 생성한다.
2. YOLO Classification 모델 가중치(.pt)를 필요할 때 한 번만 로드한다.
3. crop_module에서 만든 Tank crop 이미지를 입력으로 받는다.
4. risk_0_safe / risk_1_low / risk_2_high 중 하나로 분류한다.
5. confidence가 기준값보다 낮으면 risk_label을 None으로 처리한다.

이 모듈이 필요한 이유
- Model1은 객체의 위치만 탐지한다.
- Tank가 실제로 위험한 방향인지 판단하려면 포신 방향과 차체 방향을 보는 Model2 분류가 필요하다.
"""

from __future__ import annotations
import os
from pathlib import Path
from typing import Any

# detecting.config:
# Model2 경로, 이미지 크기, confidence threshold 등 공통 설정을 사용하기 위해 불러옴
from detecting import config


# Windows / Anaconda / PyTorch / Ultralytics 조합에서 libiomp5md.dll 중복 초기화 오류가 발생할 수 있다.
# 이 환경변수는 해당 오류를 우회하기 위한 설정이다.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


class RiskClassifier:
    """
    Model2 YOLO Classification 위험도 분류 모델을 관리하는 클래스이다.

    주요 역할
    - 위험도 분류 모델 가중치 로드
    - Tank crop 이미지 추론 실행
    - 분류 결과를 risk_label / risk_confidence 형태로 반환

    객체로 만든 이유
    - 모델을 매번 새로 로드하지 않고 한 번 로드한 뒤 재사용하기 위해서이다.
    - 시뮬레이션에서는 프레임마다 반복 호출되므로 모델 재사용이 실시간성에 중요하다.
    """

    def __init__(
        self,
        model_path: str | os.PathLike[str] = config.MODEL2_PATH,
        imgsz: int = config.MODEL2_IMGSZ,
        conf_threshold: float = config.MODEL2_CONF_THRESHOLD,
    ) -> None:
        """
        RiskClassifier 초기화 함수

        Parameters
        ----------
        model_path
            Model2 YOLO Classification 모델 가중치(.pt) 경로
        imgsz
            위험도 분류 모델 입력 이미지 크기
        conf_threshold
            분류 confidence threshold
        """
        # YOLO에 전달하기 쉽도록 모델 경로를 문자열로 변환
        self.model_path = str(model_path)

        # Model2 입력 이미지 크기와 confidence threshold를 저장
        self.imgsz = imgsz
        self.conf_threshold = conf_threshold

        # 실제 YOLO 모델 객체를 저장하는 변수
        # 최초 classify 호출 전까지는 None으로 둠
        self._model = None

    def _load_model(self) -> Any:
        """
        YOLO Classification 모델을 지연 로딩하는 내부 함수

        Returns
        -------
        Any
            ultralytics.YOLO 모델 객체

        지연 로딩을 사용하는 이유
        - 프로그램 시작 시점의 부담을 줄임
        - 실제 위험도 분류가 필요할 때 모델을 로드
        - 한 번 로드한 모델은 self._model에 저장하여 재사용
        """
        if self._model is None:
            # ultralytics.YOLO:
            # YOLO classification .pt 가중치를 로드하고 predict를 수행하기 위해 사용
            # 함수 내부 import를 사용하여 모듈 import 시점의 무거운 로딩을 피함
            from ultralytics import YOLO

            self._model = YOLO(self.model_path)
        return self._model

    def classify(self, crop_image: str | Path | Any) -> dict[str, Any]:
        """
        Tank crop 이미지의 위험도를 분류하는 함수

        Parameters
        ----------
        crop_image
            Tank 영역만 잘라낸 이미지. PIL Image, 파일 경로 등 YOLO가 받을 수 있는 입력

        Returns
        -------
        dict[str, Any]
            위험도 분류 결과

        반환 dict 구조
        - risk_label: 예측 위험도 클래스명.  confidence가 낮으면 None
        - risk_confidence: 예측 confidence

        예시
        - {"risk_label": "risk_2_high", "risk_confidence": 0.91}
        """
        # 모델을 로드하거나 이미 로드된 모델을 가져옴
        model = self._load_model()

        # YOLO Classification 추론을 실행
        # [0]은 단일 이미지 결과만 꺼내기 위한 처리
        result = model.predict(source=crop_image, imgsz=self.imgsz, verbose=False)[0]

        # Classification 결과 확률 정보
        probs = result.probs

        # 확률 정보가 없으면 분류 실패로 보고 None을 반환
        if probs is None:
            return {"risk_label": None, "risk_confidence": None}

        # 클래스 이름 매핑 정보
        names = result.names or model.names

        # top1은 가장 높은 확률을 가진 클래스 인덱스
        pred_idx = int(probs.top1)

        # top1conf는 top1 클래스의 confidence
        confidence = float(probs.top1conf)

        # names가 dict인 경우와 list인 경우를 모두 처리
        label = names[pred_idx] if isinstance(names, dict) else names[pred_idx]

        # confidence가 기준값보다 낮으면 위험도 라벨을 확정하지 않음
        if confidence < self.conf_threshold:
            return {"risk_label": None, "risk_confidence": confidence}

        # 최종 위험도 라벨과 confidence를 반환
        return {"risk_label": str(label), "risk_confidence": confidence}


# 기본 RiskClassifier 인스턴스를 저장하는 전역 변수
# classify_risk 함수를 여러 번 호출해도 모델을 한 번만 로드하기 위해 사용
_default_classifier: RiskClassifier | None = None


def classify_risk(crop_image: str | Path | Any) -> dict[str, Any]:
    """
    간단하게 Model2 위험도 분류를 실행할 수 있는 편의 함수

    Parameters
    ----------
    crop_image
        Tank crop 이미지 입력

    Returns
    -------
    dict[str, Any]
        RiskClassifier.classify()와 동일한 위험도 분류 결과
    """
    global _default_classifier

    # 최초 호출 시 기본 classifier를 생성
    if _default_classifier is None:
        _default_classifier = RiskClassifier()

    # 이후 호출부터는 같은 classifier와 같은 YOLO 모델을 재사용
    return _default_classifier.classify(crop_image)
