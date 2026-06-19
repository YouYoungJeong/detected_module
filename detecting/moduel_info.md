# detecting 모듈 생성 순서 정리

## 0. 전체 목표

현재 Flask 서버 코드의 `/detect` 함수 안에 직접 들어가 있던 YOLO 추론 코드를 분리하여,
아래 `detecting` 폴더 구조에 맞는 모듈형 추론 파이프라인을 구성한다.

최종 목표는 다음과 같다.

- 서베일런스 프레임 이미지 입력
- Model1 객체 탐지
- Tank bbox crop
- Model2 위험도 분류
- bbox + class + confidence + center + risk 결과 통합
- Flask 서버에서 JSON으로 반환

---

## 1. 1순위: config.py 생성

### 생성 파일

`detecting/config.py`

### 생성 이유

모든 모듈에서 공통으로 사용할 설정값을 한 곳에서 관리하기 위함이다.
모델 경로, 이미지 크기, confidence threshold, 저장 여부, 출력 폴더 경로 등을 `config.py`에서 관리한다.

### 포함할 주요 설정값

- BASE_DIR
- MODEL1_PATH
- MODEL2_PATH
- MODEL1_IMGSZ
- MODEL2_IMGSZ
- MODEL1_CONF_THRESHOLD
- MODEL2_CONF_THRESHOLD
- TARGET_CLASSES
- TANK_CLASS_NAME
- SAVE_CROP
- SAVE_VISUALIZED
- OUTPUT_DIR
- CROP_OUTPUT_DIR
- VISUALIZED_OUTPUT_DIR
- LOG_OUTPUT_DIR

### 이유

`detection_module.py`, `crop_module.py`, `risk_classification_module.py`, `pipeline_module.py`가 모두
`config.py`의 값을 사용하게 되므로 가장 먼저 작성해야 한다.

---

## 2. 2순위: detection_module.py 생성

### 생성 파일

`detecting/modules/detection_module.py`

### 역할

Model1 객체 탐지 모델을 사용하여 서베일런스 프레임 이미지에서 객체를 탐지한다.

### 입력

- 원본 이미지 경로
- 또는 원본 이미지 배열

### 처리

- YOLO26n Model1 가중치 로드
- 이미지 추론 수행
- bbox, class_id, confidence 추출
- class_id를 class_name으로 변환
- bbox 중심점 center_x, center_y 계산

### 출력

탐지 결과 list

예시:

```python
[
    {
        "class_id": 2,
        "class_name": "Tank",
        "confidence": 0.87,
        "bbox_xyxy": [x1, y1, x2, y2],
        "center_x": 170.0,
        "center_y": 210.0,

        "className": "Tank",
        "bbox": [x1, y1, x2, y2],
        "color": "#00FF00",
        "filled": False,
        "updateBoxWhileMoving": False
    }
]
```

### 중요 사항

- 기존 Flask 코드의 `model = YOLO("best.pt")` 부분을 이 모듈로 이동한다.
- 기존 `/detect` 함수 안의 `results = model(image_path)` 부분도 이 모듈로 이동한다.
- bbox는 xyxy 형식으로 유지한다.
- center_x, center_y는 이후 거리 연결 또는 타격 보정 등에 사용할 수 있으므로 반드시 포함한다.
- Flask 서버와 호환되도록 `className`, `bbox`, `color`, `filled`, `updateBoxWhileMoving` 필드도 함께 반환한다.

### 생성 이유

전체 파이프라인의 첫 단계가 Model1 객체 탐지이므로 기능 모듈 중 가장 먼저 만들어야 한다.

---

## 3. 3순위: run_detecting_test.py 1차 작성

### 생성 파일

`detecting/run_detecting_test.py`

### 역할

서베일런스 없이 `detection_module.py`가 정상 동작하는지 단독 테스트한다.

### 입력

`detecting/test_images/` 폴더의 jpg, jpeg, png 이미지

### 처리

- `test_images` 폴더에서 이미지 목록 읽기
- `detection_module.py` 호출
- Model1 탐지 결과 출력

### 출력

콘솔에 탐지 결과 출력

예시:

```text
image: test_001.jpg
class: Tank
confidence: 0.87
bbox: [100.0, 120.0, 240.0, 300.0]
center: (170.0, 210.0)
```

### 생성 이유

`detection_module.py`가 완성되면 바로 검증할 수 있어야 한다.
아직 crop, risk classification, visualization이 없어도 Model1 탐지 결과가 정상인지 먼저 확인해야 한다.

---

## 4. 4순위: crop_module.py 생성

### 생성 파일

`detecting/modules/crop_module.py`

### 역할

Model1 탐지 결과 중 `class_name`이 `Tank`인 bbox만 골라 원본 이미지에서 crop한다.

### 입력

- 원본 이미지
- `detection_module.py`의 탐지 결과 list

### 처리

- detection 결과 중 Tank만 필터링
- Tank bbox 좌표를 기준으로 원본 이미지 crop
- crop 이미지를 메모리상에서 반환
- 옵션에 따라 `outputs/crops/`에 crop 이미지 저장

### 출력

Tank crop 결과 list

예시:

```python
[
    {
        "crop_image": crop_image,
        "crop_path": "outputs/crops/frame001_tank0.jpg",
        "bbox_xyxy": [x1, y1, x2, y2],
        "center_x": 170.0,
        "center_y": 210.0,
        "detection_confidence": 0.87
    }
]
```

### 중요 사항

- `save_crop=False`가 기본값이어야 한다.
- 실시간 서베일런스에서는 crop 이미지를 저장하지 않는 것이 좋다.
- crop 이후에도 원본 `bbox_xyxy`, `center_x`, `center_y` 정보는 반드시 유지해야 한다.
- bbox 정보가 사라지면 이후 시각화, 거리 연결, 타격 보정 등에 사용할 수 없다.

---

## 5. 5순위: risk_classification_module.py 생성

### 생성 파일

`detecting/modules/risk_classification_module.py`

### 역할

Tank crop 이미지를 Model2 위험도 분류 모델에 입력하여 위험도를 분류한다.

### 입력

- Tank crop 이미지
- 또는 Tank crop 이미지 경로

### 처리

- YOLO Classification Model2 가중치 로드
- crop 이미지 위험도 분류
- 가장 높은 확률의 class label과 confidence 추출

### 출력

위험도 분류 결과 dict

예시:

```python
{
    "risk_label": "risk_2_high",
    "risk_confidence": 0.93
}
```

### 위험도 클래스

- risk_0_safe
- risk_1_low
- risk_2_high

### 중요 사항

- Model2는 객체 탐지 모델이 아니라 이미지 분류 모델이다.
- Model2는 bbox를 반환하지 않는다.
- bbox는 Model1 탐지 결과에서 유지하고, Model2는 `risk_label`과 `risk_confidence`만 추가한다.

---

## 6. 6순위: pipeline_module.py 1차 생성

### 생성 파일

`detecting/modules/pipeline_module.py`

### 역할

Model1 탐지, Tank crop, Model2 위험도 분류를 하나의 흐름으로 연결한다.

### 입력

- 서베일런스에서 받은 현재 프레임 이미지

### 처리 순서

1. `detection_module.py`로 Model1 객체 탐지 수행
2. 탐지 결과 중 Tank bbox 확인
3. `crop_module.py`로 Tank crop 생성
4. `risk_classification_module.py`로 Tank 위험도 분류
5. 기존 detection 결과에 `risk_label`, `risk_confidence` 추가
6. Flask 서버 응답용 list로 변환

### 출력

Flask `/detect`에서 바로 `jsonify`할 수 있는 list

예시:

```python
[
    {
        "className": "Tank",
        "bbox": [100.0, 120.0, 240.0, 300.0],
        "confidence": 0.87,
        "color": "#FF0000",
        "filled": False,
        "updateBoxWhileMoving": False,
        "centerX": 170.0,
        "centerY": 210.0,
        "riskLabel": "risk_2_high",
        "riskConfidence": 0.93,
        "distance": None
    },
    {
        "className": "House",
        "bbox": [300.0, 150.0, 500.0, 350.0],
        "confidence": 0.82,
        "color": "#00FF00",
        "filled": False,
        "updateBoxWhileMoving": False,
        "centerX": 400.0,
        "centerY": 250.0
    }
]
```

### 위험도 단계 색상 기준

- risk_0_safe: `#00FF00`
- risk_1_low: `#FFFF00`
- risk_2_high: `#FF0000`
- 위험도 없음: `#00FF00`

### 중요 사항

- Tank가 아닌 객체에는 위험도 분류를 하지 않는다.
- Tank 객체에만 `riskLabel`, `riskConfidence`를 추가한다.
- `distance`는 현재 `None`으로 두고, 이후 라이다 거리값을 연결할 때 추가한다.
- Flask 서버는 `pipeline.run(image_path)`만 호출하도록 단순화한다.

---

## 7. 7순위: visualization_module.py 생성

### 생성 파일

`detecting/modules/visualization_module.py`

### 역할

원본 이미지 위에 탐지 결과를 시각화한다.

### 입력

- 원본 이미지
- pipeline 결과 list

### 처리

- bbox 그리기
- class name 표시
- confidence 표시
- Tank인 경우 risk_label 표시
- distance 값이 있으면 distance 표시

### 출력

- 시각화 이미지
- 또는 `outputs/visualized/`에 저장된 이미지 경로

### 표시 예시

```text
Tank 0.87 risk_2_high 35.2m
House 0.82
```

### 중요 사항

- 현재 단계에서는 distance가 없어도 동작해야 한다.
- distance가 `None`이면 표시하지 않는다.
- 실시간 실행에서는 `SAVE_VISUALIZED=False`로 두는 것이 좋다.
- 디버깅이 필요하거나 보고서 이미지 생성 시에만 저장 옵션을 켠다.

---

## 8. 8순위: latency_logger_module.py 생성

### 생성 파일

`detecting/modules/latency_logger_module.py`

### 역할

프레임별 처리 시간과 FPS를 기록한다.

### 입력

- image_name
- detection_time_ms
- crop_time_ms
- classification_time_ms
- visualization_time_ms
- total_time_ms
- tank_count

### 처리

- `total_time_ms` 기준 FPS 계산
- `outputs/logs/latency_log.csv`에 기록

### 출력 CSV 컬럼

```text
image_name,
detection_time_ms,
crop_time_ms,
classification_time_ms,
visualization_time_ms,
total_time_ms,
fps,
tank_count
```

### FPS 계산식

```python
fps = 1000 / total_time_ms
```

### 중요 사항

- 실시간성 검증을 위해 반드시 필요하다.
- Model1, Model2 각각의 처리 시간을 분리해야 병목 구간을 확인할 수 있다.
- 최종 보고서에서 latency와 FPS 근거 자료로 사용할 수 있다.

---

## 9. 9순위: pipeline_module.py 2차 수정

### 수정 파일

`detecting/modules/pipeline_module.py`

### 수정 내용

기존 pipeline 흐름에 `visualization_module.py`와 `latency_logger_module.py`를 추가한다.

### 최종 처리 순서

1. 이미지 입력
2. Model1 객체 탐지 시간 측정
3. Tank crop 시간 측정
4. Model2 위험도 분류 시간 측정
5. 결과 병합
6. 시각화 저장 여부 확인
7. latency 로그 저장 여부 확인
8. 최종 결과 반환

### 최종 출력

Flask 서버 응답용 list

---

## 10. 10순위: run_detecting_test.py 2차 수정

### 수정 파일

`detecting/run_detecting_test.py`

### 수정 내용

`detection_module.py`만 테스트하던 구조에서 전체 `pipeline_module.py`를 테스트하는 구조로 변경한다.

### 처리

- `test_images` 폴더의 이미지 읽기
- `pipeline.run(image_path)` 실행
- 결과 출력
- `SAVE_VISUALIZED=True`이면 `outputs/visualized/`에 이미지 저장
- `SAVE_CROP=True`이면 `outputs/crops/`에 crop 저장
- `SAVE_LOG=True`이면 `outputs/logs/`에 latency 기록

### 목적

서베일런스 서버 없이 전체 탐지 파이프라인이 정상 동작하는지 확인한다.

---

## 11. 11순위: 기존 Flask 서버 코드 수정

### 수정 대상

`server_samplev2.3.8.py` 또는 현재 Flask 서버 코드

### 기존 구조

Flask 코드 안에서 직접 YOLO 모델을 로드하고 `/detect` 함수 안에서 직접 추론한다.

기존 핵심 코드:

```python
model = YOLO("best.pt")

@app.route("/detect", methods=["POST"])
def detect():
    image = request.files.get("image")
    image_path = "temp_image.jpg"
    image.save(image_path)

    results = model(image_path)
    detections = results[0].boxes.data.cpu().numpy()

    ...
    return jsonify(filtered_results)
```

### 변경할 구조

Flask 서버에서는 pipeline만 호출한다.

변경 예시:

```python
from detecting.modules.pipeline_module import DetectingPipeline

pipeline = DetectingPipeline()

@app.route("/detect", methods=["POST"])
def detect():
    image = request.files.get("image")
    if not image:
        return jsonify({"error": "No image received"}), 400

    image_path = "temp_image.jpg"
    image.save(image_path)

    results = pipeline.run(image_path)

    return jsonify(results)
```

### 변경 이유

- Flask 서버는 이미지 수신과 JSON 응답만 담당한다.
- YOLO 추론, crop, 위험도 분류, latency 기록은 detecting 모듈에서 담당한다.
- 코드 유지보수가 쉬워진다.
- 서베일런스 연동 코드와 모델 추론 코드를 분리할 수 있다.

---

## 최종 구현 순서 요약

1. `config.py` 생성
2. `detection_module.py` 생성
3. `run_detecting_test.py` 1차 작성
4. Model1 탐지 단독 테스트
5. `crop_module.py` 생성
6. `risk_classification_module.py` 생성
7. `pipeline_module.py` 1차 생성
8. Model1 + crop + Model2 연결 테스트
9. `visualization_module.py` 생성
10. `latency_logger_module.py` 생성
11. `pipeline_module.py` 2차 수정
12. `run_detecting_test.py` 2차 수정
13. 전체 파이프라인 단독 테스트
14. 기존 Flask 서버 `/detect` 함수 수정
15. 서베일런스 연동 테스트

---

## 각 모듈별 의존 관계

`config.py`
- 모든 모듈에서 사용

`detection_module.py`
- `config.py` 사용

`crop_module.py`
- `detection_module.py` 결과 사용

`risk_classification_module.py`
- `crop_module.py` 결과 사용

`visualization_module.py`
- `pipeline_module.py` 결과 사용

`latency_logger_module.py`
- `pipeline_module.py`에서 시간 기록용으로 사용

`pipeline_module.py`
- `detection_module.py`
- `crop_module.py`
- `risk_classification_module.py`
- `visualization_module.py`
- `latency_logger_module.py`

`run_detecting_test.py`
- `pipeline_module.py` 사용

Flask server `/detect`
- `pipeline_module.py` 사용

---

## 핵심 정리

가장 먼저 만들어야 하는 것은 `config.py`와 `detection_module.py`이다.

이유는 전체 파이프라인의 시작이 Model1 객체 탐지이기 때문이다.

현재 서베일런스에서 프레임당 받아오는 이미지는 Flask `/detect` 함수의
`request.files["image"]`로 들어오는 현재 카메라 프레임 이미지이다.

따라서 기존 `/detect` 함수 안에 있던 YOLO 추론 코드를 `detection_module.py`로 분리하고,
그 결과를 기준으로 `crop_module.py`, `risk_classification_module.py`, `pipeline_module.py`를
순서대로 확장하면 된다.
