import asyncio
from pathlib import Path
from ultralytics.data.converter import convert_ndjson_to_yolo
import os

PATH = os.path.dirname(os.path.abspath(__file__))

yaml_path = asyncio.run(convert_ndjson_to_yolo(os.path.join(PATH, "data", "construction-ppe.ndjson"), output_path=os.path.join(PATH, "dataset")))
print(yaml_path)   # 생성된 data.yaml 경로, 이후 학습에 이 경로를 사용