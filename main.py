from ultralytics import YOLO
import os, glob, json
from collections import defaultdict
import torch
import cv2
from dotenv import load_dotenv

load_dotenv()

# ====== 설정 ======
MODEL_PATH  = "yolov8n.pt"   
SOURCE_DIR = os.getenv('MY_DIR')
OUT_ROOT    = "runs/test"
CONF        = 0.25            # 높일수록(0.4~0.6) 속도↑/중복↓ 가능(미검출↑)
VID_STRIDE  = 2              # 1=모든 프레임, 2~5로 올리면 빨라짐
IMGSZ       = 640           # 이미지 스케일링
CLASSES     = None           # None이면 모든 클래스
# ==================

os.makedirs(OUT_ROOT, exist_ok=True)

# 디바이스 선택
if torch.cuda.is_available():
    DEVICE = "cuda"
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"

model = YOLO(MODEL_PATH)

def count_unique_objects(video_path: str):
    vname = os.path.splitext(os.path.basename(video_path))[0]
    out_dir = os.path.join(OUT_ROOT, vname)
    os.makedirs(out_dir, exist_ok=True)

    # 클래스별 고유 track_id 집합
    class_to_ids = defaultdict(set)

    results = model.track(
        source=video_path,
        stream=True,
        conf=CONF,
        device=DEVICE,
        imgsz=IMGSZ,
        vid_stride=VID_STRIDE,
        tracker="bytetrack.yaml",
        persist=True,
        verbose=False,
        classes=CLASSES
    )

    for r in results:
        if r.boxes is None: 
            continue
        ids_t = r.boxes.id
        if ids_t is None:
            # 추적이 실패한 프레임은 스킵(중복 방지 목적)
            continue

        clss = r.boxes.cls.cpu().tolist()
        ids  = ids_t.cpu().tolist()

        for cls_id, tid in zip(clss, ids):
            if tid is None:
                continue
            cls_id = int(cls_id)
            tid = int(tid)
            class_name = model.names[cls_id]
            class_to_ids[class_name].add(tid)

    # 합계 딕셔너리
    summary = {k: len(v) for k, v in sorted(class_to_ids.items())}

    # TXT 출력 (원하는 형식 그대로)
    txt_path = os.path.join(out_dir, f"{vname}_counts.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        # 한 줄 JSON 스타일이 좋다면 아래 한 줄만 남겨도 됨
        # f.write(json.dumps(summary, ensure_ascii=False) + "\n")
        for k, cnt in summary.items():
            f.write(f"{k} : {cnt}\n")

    # JSON도 같이 저장
    json_path = os.path.join(out_dir, f"{vname}_counts.json")
    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump({"video": vname, "counts": summary}, jf, ensure_ascii=False, indent=2)

    print(f"[OK] {video_path} →")
    print(f"  TXT : {txt_path}")
    print(f"  JSON: {json_path}")

if __name__ == "__main__":
    video_paths = sorted(glob.glob(os.path.join(SOURCE_DIR, "*.*")))
    for vp in video_paths:
        count_unique_objects(vp)
