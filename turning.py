from ultralytics import YOLO
from ultralytics.utils.torch_utils import strip_optimizer
import json
import os
import shutil
import time
from config import *

PATH = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.join(PATH, "run_data")      # 결과를 저장할 큰 폴더
EPOCHS = 50                                  # 전체 학습 횟수
SAVE_EVERY = 10                               # 이 횟수마다 run_횟수 폴더로 저장
WORK_NAME = "run_train"                       # 학습 중에만 쓰는 폴더. 끝나면 run_횟수 로 바뀐다
TRAIN_ID = time.strftime("%Y%m%d_%H%M%S")     # 같은 학습에서 나온 폴더끼리 묶는 표시


def write_info(folder, epoch, final):
    """대시보드가 어느 학습의 몇 번째 epoch 인지 알 수 있게 남긴다"""
    with open(os.path.join(folder, "snapshot.json"), "w", encoding="utf-8") as f:
        json.dump({"train_id": TRAIN_ID, "epoch": epoch, "final": final}, f)


def save_snapshot(trainer):
    """last.pt 가 저장된 직후 호출. SAVE_EVERY 번째 epoch 이면 run_횟수 폴더로 복사"""
    epoch = trainer.epoch + 1
    if epoch % SAVE_EVERY:
        return
    folder = os.path.join(PROJECT, f"run_{epoch}")
    if os.path.isdir(folder):
        shutil.rmtree(folder)
    os.makedirs(os.path.join(folder, "weights"))
    strip_optimizer(trainer.last, os.path.join(folder, "weights", "last.pt"))   # 이 시점의 모델
    shutil.copy(os.path.join(trainer.save_dir, "args.yaml"), folder)
    shutil.copy(trainer.csv, folder)                                             # 여기까지의 results.csv
    write_info(folder, epoch, final=False)


def finish(trainer):
    """학습이 끝나면 작업 폴더를 run_마지막횟수 로 옮긴다 (조기 종료돼도 실제 횟수로)"""
    epoch = trainer.epoch + 1
    folder = os.path.join(PROJECT, f"run_{epoch}")
    if os.path.isdir(folder):
        shutil.rmtree(folder)
    shutil.move(str(trainer.save_dir), folder)
    write_info(folder, epoch, final=True)
    print(f"결과 저장: {folder}")


if __name__ == "__main__":
    model = YOLO("yolo11n.pt")
    model.add_callback("on_model_save", save_snapshot)
    results = model.train(
        data=DATA_PATH,
        epochs=EPOCHS,          # 전체 학습 횟수
        imgsz=960,              # 학습할 때 사진 크기
        batch=32,                # 한 번에 묶어 계산할 사진 수
        freeze=10,              # 앞쪽 10개 층 고정
        project=PROJECT,        # 결과를 저장할 큰 폴더
        name=WORK_NAME,         # 학습 중 작업 폴더 (끝나면 run_횟수 로 바뀜)
        exist_ok=True,          # 같은 이름이 있으면 덮어쓴다
        verbose=False,
        device = 0
    )
    finish(model.trainer)
