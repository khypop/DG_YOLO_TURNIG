# YOLO 학습과 결과 대시보드

Ultralytics YOLO로 객체 탐지 모델을 전이학습한다. 학습하는 동안 정해진 epoch마다 모델을 저장하고, 학습 결과를 Dash 대시보드 한 화면에서 확인하고 비교한다.

- 학습: `turning.py`. epoch `SAVE_EVERY`번마다 `run_횟수` 폴더로 저장한다.
- 결과 보기: `dashboard.py`. 실험 하나를 자세히 보는 **상세 보기**와, 저장 시점끼리 비교하는 **epoch 비교** 화면이 있다.
- 경로 설정: `config.py`. 데이터셋, 결과 폴더, 포트를 정한다.

---

## 1. 폴더 구성

| 경로 | 내용 |
|---|---|
| `config.py` | 결과 폴더, 데이터 경로, 포트 설정 (대시보드와 `turning.py`가 함께 읽음) |
| `turning.py` | 학습 코드. `SAVE_EVERY`마다 `run_횟수` 폴더 저장 |
| `dashboard.py` | 결과 대시보드 (Dash) |
| `load.py` | Ultralytics Platform에서 받은 `.ndjson` 파일을 YOLO 형식으로 변환 |
| `dataset_helmet/` | Construction-PPE 데이터셋 (12 클래스, train 800 / val 200) |
| `dataset_drone/` | Roboflow military drone detection 데이터셋 (5 클래스, train 5,472 / valid 517 / test 283) |
| `run_data/`, `runs/` | 학습 결과 폴더 |

## 2. 실행 환경

conda 환경 `C:\Users\Admin\.conda\envs\.envv`

| 패키지 | 버전 |
|---|---|
| ultralytics | 8.4.225 |
| torch / torchvision | 2.15.0+cu134 / 0.29.2+cu134 (GPU) |
| dash / plotly | 4.5.1 / 7.1.0 |
| pandas, PyYAML | 3.1.1, 6.0.4 |

GPU 확인:

```powershell
C:\Users\Admin\.conda\envs\.envv\python.exe -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

`True`와 GPU 이름이 나오면 GPU로 학습한다. CPU 전용 torch가 깔려 있으면 아래처럼 다시 설치한다.

```powershell
C:\Users\Admin\.conda\envs\.envv\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu134
```

---

## 3. config.py 설정

```python
RUN_DATA = "runs"                                                  # 결과 폴더 이름
DATASET = os.path.join("dataset_helmet", "construction-ppe-a1315850")   # 데이터셋 폴더
#RUN_DATA = "run_data"
#DATASET = "dataset_drone"
```

| 이름 | 의미 |
|---|---|
| `RUN_DATA` | 학습 결과 상위 폴더 이름. `config.py`가 있는 폴더 기준 |
| `DATASET` | `data.yaml`이 들어 있는 데이터셋 폴더 |
| `RESULTS_DIR` | 대시보드가 실험을 찾는 폴더 (`BASE/RUN_DATA`) |
| `DATA_PATH` | 학습과 검증에 쓰는 `data.yaml` (`BASE/DATASET/data.yaml`). `""`로 두면 대시보드가 각 실험의 `args.yaml`에 적힌 data 경로를 쓴다 |
| `TRAIN_SCRIPT` | 대시보드 '학습 설정' 표에 주석을 '설명'으로 보여 줄 학습 코드. 필요 없으면 `None` |
| `PORT` | 대시보드 주소 `http://127.0.0.1:PORT` |

**데이터셋을 바꾸는 방법**: 위의 두 줄과 주석 처리한 두 줄을 서로 바꾼다. 변수 이름은 반드시 `RUN_DATA`, `DATASET` 그대로 써야 한다.

주의할 점:
- `DATA_PATH`는 **모든 실험에 똑같이** 적용된다. 헬멧 데이터로 학습한 실험을 드론 데이터로 검증하면 클래스 수가 달라 결과가 엉터리가 된다. 대시보드에서 보는 실험과 같은 데이터셋을 지정한다.
- 탐지 모델은 폴더가 아니라 **`data.yaml` 파일**을 가리켜야 한다. 분류(classify) 모델만 데이터 폴더를 쓴다.
- 값을 바꾼 뒤에는 대시보드를 다시 실행한다.

---

## 4. 데이터 준비

### Construction-PPE (`dataset_helmet`)
Ultralytics Platform에서 받은 `construction-ppe.ndjson`을 `load.py`로 변환한다. ndjson 파일에는 이미지 URL만 있어서, 변환할 때 인터넷으로 이미지를 내려받는다.
`load.py`의 입력 경로(`data/construction-ppe.ndjson`)와 출력 경로(`dataset`)는 지금 폴더 이름에 맞게 고쳐서 쓴다.

### Military drone detection (`dataset_drone`)
Roboflow Universe에서 **YOLOv11 형식**, **Download zip to computer**로 받는다.
- 파일 이름이 최대 206자라서, 탐색기로 긴 폴더 이름 아래에 풀면 Windows 경로 길이 제한(260자)에 걸린다. `find_obj\dataset_drone`처럼 **짧은 폴더 이름**에 푼다.
- `data.yaml`의 `../train/images` 같은 경로는 ultralytics가 자동으로 찾기 때문에 고칠 필요가 없다.

---

## 5. 학습 (`turning.py`)

```powershell
C:\Users\Admin\.conda\envs\.envv\python.exe turning.py
```

### 주요 설정 (파일 위쪽)

| 이름 | 의미 |
|---|---|
| `PROJECT` | 결과를 저장할 폴더 |
| `EPOCHS` | 전체 학습 횟수 |
| `SAVE_EVERY` | 몇 epoch마다 `run_횟수` 폴더로 저장할지 |
| `WORK_NAME` | 학습 중에만 쓰는 작업 폴더 (`run_train`) |

`model.train(...)` 안의 `imgsz`, `batch`, `freeze` 같은 값 옆에 `# 설명`을 달아 두면, 대시보드의 '학습 설정' 표에 그 설명이 함께 표시된다.

### 결과 폴더 구조

```
PROJECT/
├─ run_10/    weights/last.pt, results.csv(1~10 epoch), args.yaml, snapshot.json
├─ run_20/
├─ ...
└─ run_50/    마지막 epoch. ultralytics 결과 전체 (best.pt, last.pt, 그래프 등)
```

- 학습하는 동안에는 `run_train`에 저장하다가, 끝나면 `run_마지막횟수`로 이름을 바꾼다. 조기 종료되면 실제로 멈춘 횟수로 저장된다.
- 중간 저장 폴더의 `last.pt`는 **그 epoch 시점의 모델**이다. optimizer 정보를 빼고 저장해서 용량이 작다.
- `snapshot.json`에는 학습 ID(시작 시각), epoch, 마지막 폴더 여부가 들어 있다. 대시보드는 이걸 보고 같은 학습에서 나온 폴더끼리 묶는다.

### 주의
- 같은 `PROJECT`에서 다시 학습하면 **같은 이름의 `run_횟수` 폴더를 덮어쓴다.** 데이터셋이나 설정을 바꿔 학습할 때는 `PROJECT`를 다른 폴더로 정한다.
- 대시보드에서 실험을 보려면 `PROJECT`가 `config.py`의 `RESULTS_DIR` 아래에 있어야 한다.
- Windows에서 GPU로 학습할 때는 `if __name__ == "__main__":` 안에서 `model.train()`을 호출해야 한다. 보호문이 없으면 데이터로더 워커 때문에 `RuntimeError(freeze_support)`가 난다.
- 학습 중에는 대시보드에서 `run_train`을 열지 않는다. 학습이 끝나 폴더 이름을 바꿀 때 파일이 잠겨 있으면 실패할 수 있다. 실패하면 `run_train` 폴더 이름을 직접 `run_마지막횟수`로 바꾼다.

---

## 6. 대시보드 (`dashboard.py`)

```powershell
C:\Users\Admin\.conda\envs\.envv\python.exe dashboard.py
```

브라우저에서 `http://127.0.0.1:8050` (`config.py`의 `PORT`)을 연다.

### 실험 목록에 나오는 조건
`RESULTS_DIR` 아래에서(하위 폴더 5단계까지) 아래 두 가지를 모두 갖춘 폴더는 **이름과 상관없이** 실험으로 인식한다.
1. `weights/best.pt` 또는 `weights/last.pt`
2. `args.yaml`

하위 폴더 안에 있으면 `drone\run_10`처럼 경로가 함께 표시된다.

### 화면 위쪽

| 항목 | 설명 |
|---|---|
| 상세 보기 / epoch 비교 | 화면 전환 |
| 결과 폴더, 데이터 | `config.py` 값을 보여 주기만 한다 (바꾸려면 `config.py` 수정) |
| 실험 | 상세 보기에서 볼 실험 하나 |
| 비교할 실험 | epoch 비교에서 비교할 실험 여러 개 |
| 지표 | segment는 Box/Mask, pose는 Box/Pose 중 선택 (detect는 숨김) |
| 목록 새로고침 | 대시보드를 켜 둔 채 학습이 끝났을 때 새 폴더를 목록에 불러옴 |
| 검증 다시 실행 | 캐시를 무시하고 다시 검증 |

### 상세 보기

| # | 항목 | 내용 |
|---|---|---|
| 1 | 데이터셋 | 이름, 출처 링크, task, 클래스 목록, split별 이미지 수와 라벨 수, 클래스별 라벨 수 그래프 |
| 2 | 학습 설정 | `args.yaml`의 주요 설정과 학습 코드 주석, 실제 학습한 epoch, 조기 종료 여부, 사용한 가중치, 학습 시간 |
| 3 | 전체 성능 | Precision, Recall, mAP50, mAP50-95 (분류는 Top-1, Top-5) |
| 4 | 클래스별 성능 | 클래스별 표와 막대 그래프. 가장 잘된 클래스는 초록, 가장 안 된 클래스는 빨강 |
| 5 | 혼동행렬 | 열 기준 비율 히트맵, 서로 헷갈린 클래스 상위 8개, 배경으로 놓친 비율(미탐지), 배경을 물체로 잡은 수(오탐지), 원본 그림 |
| 6 | 학습 곡선 | loss 종류별 train/val 그래프, 검증 지표 그래프, 과적합 자동 판정, `results.png` |
| 7 | conf 비교 | conf 3개를 직접 입력해 P/R/F1 표와 곡선 비교. 클래스를 골라 평균을 볼 수 있음. F1이 가장 높은 conf 표시 |

### epoch 비교
가장 최근 학습(같은 학습 ID)의 `run_횟수` 폴더들이 자동으로 선택된다. 다른 실험을 직접 고를 수도 있다.

| # | 항목 | 내용 |
|---|---|---|
| 1 | 요약 비교 | 시점별 P, R, mAP50, mAP50-95와 이전 시점 대비 변화량, 가장 좋은 시점 |
| 2 | epoch에 따른 변화 | 지표 4개를 epoch 순서로 그린 그래프 |
| 3 | 클래스별 변화 | 클래스 × 시점 히트맵, 가장 많이 오른 클래스와 떨어진 클래스 |
| 4 | 학습 곡선과 저장 시점 | 가장 긴 학습의 loss와 지표 곡선 위에 저장 시점을 점선으로 표시, 과적합 판정 |

### 계산 기준
- **검증 데이터**: 항상 val을 쓴다 (`dashboard.py`의 `SPLIT`).
- **가중치**: 상세 보기는 `best.pt`가 있으면 그것을, 없으면 `last.pt`를 쓴다. epoch 비교는 각 폴더의 `last.pt`(그 시점의 모델)를 쓴다.
- **혼동행렬**: ultralytics가 저장하는 혼동행렬은 conf 0.001 기준이라 오탐지가 부풀려진다. 대시보드는 **conf 0.25** 기준으로 한 번 더 검증해서 만든다 (`CM_CONF`).
- **과적합 판정**: train loss는 계속 줄어드는데 val loss가 최저점보다 3% 넘게 오르면 "과적합 의심"으로 판정한다.

### 검증 캐시
클래스별 수치, 혼동행렬, conf 곡선은 `results.csv`에 저장되지 않는다. 그래서 대시보드가 가중치로 검증을 한 번 돌려서 계산하고, 그 결과를 저장해 둔다. **처음 열 때 data.yaml과 이미지가 필요한 이유가 이것이다.**

```
실험폴더/
├─ dash_val/metrics_val_best.json   검증 결과 캐시
├─ dash_val/dataset_val.json        데이터셋 통계 캐시
├─ dash_val_best/                   검증 그림
└─ dash_val_cm_best/                conf 0.25 혼동행렬 그림
```

가중치 파일이 바뀌면 자동으로 다시 검증한다. 처음 열 때는 실험 하나에 20초 정도 걸린다.

### 자주 나는 문제

| 증상 | 해결 |
|---|---|
| "데이터 yaml 을 찾을 수 없습니다" | `config.py`의 `DATA_PATH`가 실제 `data.yaml`을 가리키는지 확인. 데이터 폴더 이름을 바꾸면 기존 실험의 `args.yaml` 경로도 틀어진다 |
| 실험 목록이 비어 있음 | `RESULTS_DIR` 아래에 `weights/*.pt`와 `args.yaml`이 있는 폴더가 있는지 확인. 학습이 끝났으면 "목록 새로고침" |
| 포트 사용 중 오류 | 이미 켜 둔 대시보드를 종료하거나 `config.py`의 `PORT`를 바꿈 |
| 결과가 이상하게 낮음 | 다른 데이터셋으로 검증하고 있지 않은지 확인 (클래스 목록 비교) |

---

## 7. 보고서 요구사항 (대시보드 상세 보기 1~7과 대응)

| # | 항목 | 내용 |
|---|---|---|
| 1 | 데이터셋 소개 | 이름, 출처 링크, 클래스 목록, train/val 장수, 현장에서 어디에 쓸 수 있는지 |
| 2 | 학습 설정 | epochs, imgsz, batch 등 사용한 값과 그렇게 정한 이유 |
| 3 | 전체 성능 | Precision, Recall, mAP50, mAP50-95를 표로 |
| 4 | 클래스별 성능 | 클래스마다 위 4개 수치 표. 가장 잘된 클래스와 가장 안 된 클래스 |
| 5 | 혼동행렬 | 그림을 넣고, 어떤 클래스끼리 헷갈렸는지, 배경으로 놓친 게 많은지 해석 |
| 6 | 손실 곡선 | results.png를 넣고, 과적합이 있었는지 판단 |
| 7 | conf 기준 비교 | conf 3가지에서 P와 R 표. 우리 데이터 용도라면 어떤 값을 고를지와 이유 |
