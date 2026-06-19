"""
detecting 패키지 초기화 파일이다.

이 파일이 있으면 detecting 폴더를 Python 패키지로 인식할 수 있다.
따라서 다른 파일에서 아래와 같이 모듈을 불러올 수 있다.

예시
- from detecting import config
- from detecting.modules.pipeline_module import DetectingPipeline

현재 파일 안에 별도의 실행 코드는 없고, 패키지 인식 목적이 크다.
"""
