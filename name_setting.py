import os, glob, json
from collections import defaultdict

# ================== 폴더 설정 ==================
SOURCE_DIR   = "/Users/haxxn/Desktop/YOLO/data/video"          # 영상 폴더
# =========================================

#파일명 변경(1번만 실행)
file_names = os.listdir(SOURCE_DIR)
i = 1
for name in file_names:
    src = os.path.join(SOURCE_DIR, name)
    dst = str(i) + '.mp4'
    dst = os.path.join(SOURCE_DIR, dst)
    os.rename(src, dst)
    i += 1
file_names = os.listdir(SOURCE_DIR)