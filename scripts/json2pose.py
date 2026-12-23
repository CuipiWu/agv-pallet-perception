#!/usr/bin/env python3
"""把标注软件保存的 JSON(labelme 风格)转成 YOLO-Pose txt,**框由关键点自动算出**,不需要手标框。

约定:
  - 每个 point 形状的 label 以数字结尾,0~11 对应 12 个关键点(kp0 / 0 / kp_0 都行);
    若你的编号从 1 开始,加 --one-based
  - 同一个托盘的 12 个点用同一个 group_id;不同托盘不同 group_id
  - 没点的关键点 -> 写 0 0 0(即 v=0)
  - 勾了"困难标志"(difficult) 的点 -> v=1(推算/看不清),否则 v=2
  - 框 = 已标关键点的外接矩形 + 少量边距,并裁到画面内
    (只用外轮廓 kp0-3 + 孔角点,都在叉孔所在的正面平面上,所以框 = 托盘正面的范围)
  - 可见点少于 --min-points(默认 4)的托盘被跳过并警告

用法:
  python json2pose.py --src batch01_boot40 --out batch01_boot40/labels_yolo
输出:每张图一个同名 txt;并打印统计与警告(请认真看警告)。
"""
import argparse, json, re, sys
from collections import defaultdict
from pathlib import Path

NK = 12


def kp_index(label: str, one_based: bool):
    m = re.search(r"(\d+)\s*$", str(label))
    if not m:
        return None
    i = int(m.group(1)) - (1 if one_based else 0)
    return i if 0 <= i < NK else None


def image_size(js, jpath: Path):
    w, h = js.get("imageWidth"), js.get("imageHeight")
    if w and h:
        return int(w), int(h)
    for ext in (".jpg", ".jpeg", ".png", ".bmp"):
        p = jpath.with_suffix(ext)
        if p.exists():
            import cv2, numpy as np
            im = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
            if im is not None:
                return im.shape[1], im.shape[0]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="放 JSON 的目录")
    ap.add_argument("--out", required=True)
    ap.add_argument("--one-based", action="store_true")
    ap.add_argument("--min-points", type=int, default=4)
    ap.add_argument("--pad", type=float, default=0.004, help="框边距(占图像宽高的比例)")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    nimg = nobj = nskip = 0
    warns = []
    for jp in sorted(Path(a.src).glob("*.json")):
        try:
            js = json.loads(jp.read_text(encoding="utf-8"))
        except Exception as e:
            warns.append(f"{jp.name}: 读取失败 {e}")
            continue
        size = image_size(js, jp)
        if size is None:
            warns.append(f"{jp.name}: 取不到图像尺寸,跳过")
            continue
        W, H = size
        groups = defaultdict(dict)
        for s in js.get("shapes", []):
            if s.get("shape_type") != "point":
                continue
            idx = kp_index(s.get("label", ""), a.one_based)
            if idx is None:
                warns.append(f"{jp.name}: 点标签「{s.get('label')}」不是 0~{NK-1} 的编号,已忽略")
                continue
            gid = s.get("group_id")
            if gid is None:
                warns.append(f"{jp.name}: 点 {s.get('label')} 没有群组编号,已忽略")
                continue
            x, y = s["points"][0]
            v = 1 if s.get("difficult") else 2
            if idx in groups[gid]:
                warns.append(f"{jp.name}: 群组{gid} 的 kp{idx} 重复标注,取最后一个")
            groups[gid][idx] = (x, y, v)

        lines = []
        for gid, pts in sorted(groups.items(), key=lambda kv: str(kv[0])):
            if len(pts) < a.min_points:
                warns.append(f"{jp.name}: 群组{gid} 只有 {len(pts)} 个点(<{a.min_points}),整个托盘跳过")
                nskip += 1
                continue
            xs = [p[0] for p in pts.values()]
            ys = [p[1] for p in pts.values()]
            if min(xs) < -1 or max(xs) > W + 1 or min(ys) < -1 or max(ys) > H + 1:
                warns.append(f"{jp.name}: 群组{gid} 有点超出画面,已裁到边缘")
            x0 = max(0.0, min(xs) / W - a.pad); x1 = min(1.0, max(xs) / W + a.pad)
            y0 = max(0.0, min(ys) / H - a.pad); y1 = min(1.0, max(ys) / H + a.pad)
            cx, cy, bw, bh = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
            parts = ["0", f"{cx:.6f}", f"{cy:.6f}", f"{bw:.6f}", f"{bh:.6f}"]
            for i in range(NK):
                if i in pts:
                    x, y, v = pts[i]
                    parts += [f"{min(max(x / W, 0), 1):.6f}", f"{min(max(y / H, 0), 1):.6f}", str(v)]
                else:
                    parts += ["0", "0", "0"]
            lines.append(" ".join(parts))
            nobj += 1
        (out / (jp.stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
        nimg += 1

    print(f"处理 {nimg} 张图,生成 {nobj} 个托盘标注,跳过 {nskip} 个")
    for w in warns:
        print("[警告]", w, file=sys.stderr)
    print(f"输出目录: {out}")


if __name__ == "__main__":
    main()
