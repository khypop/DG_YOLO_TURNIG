"""
대시보드(dashboard.py) 경로 설정
- 상대 경로는 이 파일이 있는 폴더를 기준으로 한다.
- 바꾼 뒤에는 대시보드를 다시 실행한다.
"""
import os

#주석으로 처리
#윗 부분 안전모 모델 분석 결과
#아랫 부분 드론, 비행기, 헬기 등 구분 모델 분석 결과
#RUN_DATA = "runs"
#DATASET = os.path.join("dataset_helmet", "construction-ppe-a1315850")
RUN_DATA = "run_data"
DATASET = "dataset_drone"

BASE = os.path.dirname(os.path.abspath(__file__))

# 학습 결과 상위 폴더. 이 아래에서 weights/best.pt 나 last.pt 가 있는 실험 폴더를 모두 찾는다
RESULTS_DIR = os.path.join(BASE, RUN_DATA)

# 검증에 쓸 데이터 (data.yaml 또는 분류 데이터 폴더).
# "" 로 두면 각 실험의 args.yaml 에 적힌 data 경로를 쓴다
DATA_PATH = os.path.join(BASE, DATASET, "data.yaml")

# '학습 설정' 표에 `이름=값,  # 설명` 주석을 보여 줄 학습 코드. 필요 없으면 None
TRAIN_SCRIPT = os.path.join(BASE, "turning.py")

# 대시보드 주소 http://127.0.0.1:PORT
PORT = 8050
