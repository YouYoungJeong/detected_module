"""
detecting.modules 패키지 초기화 파일이다.

modules 폴더에는 탐지 파이프라인을 구성하는 기능별 모듈이 들어있다.

구성
- detection_module.py: Model1 객체 탐지
- crop_module.py: Tank bbox 기준 crop 생성
- risk_classification_module.py: Model2 위험도 분류
- visualization_module.py: bbox와 위험도 시각화
- latency_logger_module.py: latency / FPS 기록
- pipeline_module.py: 위 모듈들을 순서대로 연결하는 통합 파이프라인

현재 파일 안에 별도의 실행 코드는 없고, modules 폴더를 패키지로 인식시키는 역할을 한다.
"""
