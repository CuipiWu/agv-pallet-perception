#!/usr/bin/env python3
"""给每张图打"质量分",生成 filter_report.csv 供你人工复核。**不会删除任何文件。**

指标:
  blur      拉普拉斯方差,越小越糊。注意:暗图天然偏低,请只在同类亮度内比较;
            绝对阈值因相机而异,看排序即可。翻拍屏幕/带鼠标箭头的图本脚本检测不出,需人工看
  bright    平均亮度 0-255(过暗/过曝)
  clip_hi   接近纯白像素比例(过曝)
  clip_lo   接近纯黑像素比例(欠曝)
  dup_of    与哪张图几乎一样(感知哈希汉明距离 <= --dup-thr),只列出较晚的那张
  flags     自动提示:BLUR / DARK / BRIGHT / CLIP / DUP / SMALL
用法:
  python filter_report.py --images imgs --out filter_report.csv
然后按 blur 升序打开 csv,从最糊的开始人工看图决定删不删。
"""
import argparse, csv, sys
from pathlib import Path
import cv2
import numpy as np

EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def dhash(gray, size=16):
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    return (small[:, 1:] > small[:, :-1]).flatten()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", default="filter_report.csv")
    ap.add_argument("--dup-thr", type=int, default=6, help="dHash 汉明距离阈值(256位)")
    ap.add_argument("--blur-thr", type=float, default=None, help="低于此值标 BLUR;默认取分布最低 10%")
    ap.add_argument("--min-side", type=int, default=480)
    a = ap.parse_args()

    files = sorted(p for p in Path(a.images).rglob("*") if p.suffix.lower() in EXT)
    if not files:
        sys.exit("没找到图片")
    rows, hashes = [], []
    for p in files:
        im = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            rows.append(dict(file=str(p), flags="UNREADABLE"))
            hashes.append(None)
            continue
        h, w = im.shape[:2]
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        rows.append(dict(
            file=str(p), w=w, h=h,
            blur=round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2),
            bright=round(float(gray.mean()), 2),
            clip_hi=round(float((gray >= 250).mean()), 4),
            clip_lo=round(float((gray <= 5).mean()), 4),
            dup_of="", flags=""))
        hashes.append(dhash(gray))

    blurs = np.array([r["blur"] for r in rows if "blur" in r])
    thr = a.blur_thr if a.blur_thr is not None else float(np.percentile(blurs, 10))

    for i, r in enumerate(rows):
        if "blur" not in r:
            continue
        fl = []
        if r["blur"] < thr: fl.append("BLUR")
        if r["bright"] < 50: fl.append("DARK")      # 暗光场景是你要的,仅提示
        if r["bright"] > 200: fl.append("BRIGHT")
        if r["clip_hi"] > 0.25 or r["clip_lo"] > 0.4: fl.append("CLIP")
        if min(r["w"], r["h"]) < a.min_side: fl.append("SMALL")
        for j in range(i):
            if hashes[j] is not None and int((hashes[i] != hashes[j]).sum()) <= a.dup_thr:
                r["dup_of"] = Path(rows[j]["file"]).name
                fl.append("DUP")
                break
        r["flags"] = " ".join(fl)

    cols = ["file", "w", "h", "blur", "bright", "clip_hi", "clip_lo", "dup_of", "flags"]
    rows.sort(key=lambda r: r.get("blur", -1))
    with open(a.out, "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        wr.writerows(rows)
    flagged = sum(1 for r in rows if r.get("flags"))
    print(f"共 {len(rows)} 张,自动提示 {flagged} 张;模糊阈值={thr:.2f}(最低10%分位)")
    print(f"报告: {a.out}(按 blur 升序;请人工看图后再删)")


if __name__ == "__main__":
    main()
