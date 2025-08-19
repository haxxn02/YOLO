import os, glob, json
import cv2
import torch
from ultralytics import YOLO
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

# ===== 사용자 설정 =====
MODEL_PATH   = "yolov8n.pt"
SOURCE_DIR   = "/Users/haxxn/Desktop/YOLO/data/test"   # 영상 폴더
SUMMARY_DIR  = "runs/summary"                         # main.py 결과(JSON) 폴더
OUT_ROOT     = "runs/validate"                        # 검토 산출 폴더
CONF         = 0.30
VID_STRIDE   = 1
IMGSZ        = 640
SEC_INTERVAL = 1.5          # 1~2초 권장
CLASSES      = None         # 예: [0,2] => person, car
# ======================

DEVICE = ("cuda" if torch.cuda.is_available() else
          ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu"))
model = YOLO(MODEL_PATH)

def safe_min_conf(r):
    if r.boxes is None or r.boxes.conf is None:
        return None
    confs = r.boxes.conf
    if hasattr(confs, "numel"):
        return float(confs.min().item()) if confs.numel() > 0 else None
    try:
        lst = list(confs)
    except Exception:
        return None
    return min(lst) if lst else None

def review_video(video_path: str):
    vname   = os.path.splitext(os.path.basename(video_path))[0]
    vdir    = os.path.join(OUT_ROOT, vname)
    img_dir = os.path.join(vdir, "images")
    os.makedirs(img_dir, exist_ok=True)

    # (핵심) main.py가 만든 요약 카운트 읽어오기
    target_counts = {}
    sjson = os.path.join(SUMMARY_DIR, vname, f"{vname}_counts.json")
    if os.path.exists(sjson):
        try:
            with open(sjson, "r", encoding="utf-8") as f:
                target_counts = json.load(f).get("counts", {})
        except Exception:
            target_counts = {}

    # FPS→샘플링 스텝 계산(초 단위 → 프레임 단위)
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    step = max(1, int(round((fps * SEC_INTERVAL) / max(VID_STRIDE, 1))))

    # 추적 스트림(박스/클래스/ID 오버레이를 위해 추적 사용)
    results = model.track(
        source=video_path, stream=True, conf=CONF, device=DEVICE,
        imgsz=IMGSZ, vid_stride=VID_STRIDE, tracker="bytetrack.yaml",
        persist=True, verbose=False, classes=CLASSES
    )

    # ---- 엑셀 워크북 구성 ----
    wb = Workbook()
    ws = wb.active
    ws.title = "samples"
    headers = [
        "video","frame","image_path","open_image","min_conf",
        "classes_present","ids_present","ok?","issue","notes","target_counts"
    ]
    ws.append(headers)

    # 숨김 시트에 드롭다운 목록 정의(로캘 독립)
    lists = wb.create_sheet("lists")
    lists["A1"].value = "y"; lists["A2"].value = "n"
    for i, v in enumerate(["FP","FN","ID-switch","overlap","other"], start=1):
        lists[f"B{i}"].value = v
    lists.sheet_state = "hidden"
    dv_ok    = DataValidation(type="list", formula1="=lists!$A$1:$A$2", allow_blank=True, showDropDown=True)
    dv_issue = DataValidation(type="list", formula1="=lists!$B$1:$B$5", allow_blank=True, showDropDown=True)
    ws.add_data_validation(dv_ok); ws.add_data_validation(dv_issue)

    # ---- 프레임 순회: 일정 간격마다 1장 저장 + 엑셀 행 추가 ----
    frame_idx = -1
    for r in results:
        frame_idx += 1
        if frame_idx % step != 0:
            continue

        try:
            vis = r.plot()  # 박스/클래스/ID가 그려진 프레임
        except Exception:
            continue

        out_path = os.path.join(img_dir, f"{vname}_f{frame_idx:06d}.png")
        cv2.imwrite(out_path, vis)

        ids_present, classes_present = [], []
        if r.boxes is not None:
            if r.boxes.id is not None:
                ids_present = [int(t) for t in r.boxes.id.cpu().tolist() if t is not None]
            if r.boxes.cls is not None:
                clss = [int(c) for c in r.boxes.cls.cpu().tolist()]
                classes_present = sorted({model.names[c] for c in clss})
        mconf = safe_min_conf(r)

        # 클릭 가능한 하이퍼링크
        path_str = out_path.replace("\\", "/")
        link = f'=HYPERLINK("file:///{path_str}", "open")'

        ws.append([
            vname,
            frame_idx,
            path_str,
            link,
            "" if mconf is None else round(mconf, 4),
            ",".join(classes_present),
            ",".join(map(str, sorted(set(ids_present)))) if ids_present else "",
            "", "", "",  # ok?, issue, notes
            json.dumps(target_counts, ensure_ascii=False) if target_counts else ""
        ])

    # ---- 서식 ----
    header_fill = PatternFill("solid", fgColor="F2F2F2")
    for cell in ws[1]:
        cell.font = Font(bold=True); cell.fill = header_fill
        cell.alignment = Alignment(vertical="center")
    ws.freeze_panes = "A2"
    last_row = ws.max_row
    last_col_letter = ws.cell(row=1, column=len(headers)).column_letter
    ws.auto_filter.ref = f"A1:{last_col_letter}{last_row}"
    widths = {"A":12,"B":10,"C":60,"D":12,"E":10,"F":24,"G":18,"H":8,"I":16,"J":40,"K":28}
    for col, w in widths.items():
        ws.column_dimensions[col].width = w
    if last_row >= 2:
        dv_ok.add(f"H2:H{last_row}")
        dv_issue.add(f"I2:I{last_row}")

    os.makedirs(vdir, exist_ok=True)
    xlsx_path = os.path.join(vdir, f"{vname}_samples.xlsx")
    wb.save(xlsx_path)

    print(f"[REVIEW OK] {video_path}")
    print(f"  Images: {img_dir}")
    print(f"  XLSX  : {xlsx_path}")

if __name__ == "__main__":
    os.makedirs(OUT_ROOT, exist_ok=True)
    exts = (".mp4", ".avi", ".mov", ".mkv")
    videos = sorted(p for p in glob.glob(os.path.join(SOURCE_DIR, "*.*")) if p.lower().endswith(exts))
    for vp in videos:
        review_video(vp)
