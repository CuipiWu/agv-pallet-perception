#!/usr/bin/env python3
"""对 YOLO-Pose 标注做质检,并派生检测数据集。

输入:split_dataset.py 产出的目录(images/{train,val,test}, labels/{train,val,test}),
      标注为 Ultralytics pose 格式:
        cls cx cy w h  x0 y0 v0  x1 y1 v1 ... x11 y11 v11     (全部归一化,12 个关键点)
关键点顺序(固定):
  0 外轮廓左上 1 右上 2 右下 3 左下
  4-7  左叉孔 左上/右上/右下/左下
  8-11 右叉孔 左上/右上/右下/左下
输出:
  <out>/pallet_det   单类检测(pallet)             -> 工单基线
  <out>/hole_det     两类检测(0 pallet, 1 fork_hole;孔框由孔角点外接得到)
  QC 报告 qc_report.csv:列出违反几何常识的标注,**务必逐条人工复查**

注意:本脚本不改动原 pose 数据集,pose 训练直接用原目录。
用法:
  python derive_datasets.py --src dataset --out derived
"""
import argparse, csv, shutil, sys
from pathlib import Path

NK = 12
HOLES = {"left": range(4, 8), "right": range(8, 12)}
SPLITS = ["train", "val", "test"]


def parse(line):
    t = line.split()
    if len(t) != 5 + NK * 3:
        raise ValueError(f"字段数 {len(t)} != {5 + NK * 3}(是否 12 个关键点?)")
    v = list(map(float, t))
    box = v[1:5]
    kp = [(v[5 + 3 * i], v[6 + 3 * i], int(v[7 + 3 * i])) for i in range(NK)]
    return int(v[0]), box, kp


def qc(box, kp):
    """返回问题列表。坐标均为归一化。"""
    issues = []
    cx, cy, w, h = box
    x0, x1, y0, y1 = cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2
    tol = 0.01
    for i, (x, y, v) in enumerate(kp):
        if v == 0:
            continue
        if not (x0 - tol <= x <= x1 + tol and y0 - tol <= y <= y1 + tol):
            issues.append(f"kp{i} 在托盘框外")
    def pt(i): return kp[i]
    def ok(*ids): return all(kp[i][2] > 0 for i in ids)
    if ok(0, 1) and pt(0)[0] >= pt(1)[0]: issues.append("外轮廓 左上x>=右上x(左右标反?)")
    if ok(3, 2) and pt(3)[0] >= pt(2)[0]: issues.append("外轮廓 左下x>=右下x")
    if ok(0, 3) and pt(0)[1] >= pt(3)[1]: issues.append("外轮廓 左上y>=左下y(上下标反?)")
    if ok(1, 2) and pt(1)[1] >= pt(2)[1]: issues.append("外轮廓 右上y>=右下y")
    for name, ids in HOLES.items():
        a, b, c, d = ids
        if ok(a, b) and pt(a)[0] >= pt(b)[0]: issues.append(f"{name}孔 左上x>=右上x")
        if ok(a, d) and pt(a)[1] >= pt(d)[1]: issues.append(f"{name}孔 左上y>=左下y")
    # 左孔应在右孔左边
    if ok(4, 5, 8, 9):
        if max(pt(4)[0], pt(5)[0]) >= min(pt(8)[0], pt(9)[0]):
            issues.append("左孔与右孔 x 范围重叠/颠倒")
    # 框宽与外轮廓角点跨度大致一致
    if ok(0, 1):
        span = pt(1)[0] - pt(0)[0]
        if span > 0 and (span < 0.6 * w or span > 1.2 * w):
            issues.append(f"外轮廓上边宽度{span:.3f}与框宽{w:.3f}差异大")
    return issues


def hole_box(kp, ids):
    pts = [(kp[i][0], kp[i][1]) for i in ids if kp[i][2] > 0]
    if len(pts) < 4:        # 四角必须都标了才生成孔框,避免不准的框
        return None
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    return ((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0)


def link(src: Path, dst: Path, copy: bool):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if copy:
        shutil.copy2(src, dst)
    else:
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        dst.symlink_to(src.resolve())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--copy", action="store_true", help="复制图片(默认用软链接省空间)")
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} 非空,请换一个目录")

    qc_rows, stats = [], {s: dict(img=0, pallet=0, hole=0, skip_hole=0) for s in SPLITS}
    for s in SPLITS:
        for lab in sorted((src / "labels" / s).glob("*.txt")):
            imgs = [p for p in (src / "images" / s).glob(lab.stem + ".*")]
            if not imgs:
                qc_rows.append((s, lab.name, "找不到同名图片"))
                continue
            img = imgs[0]
            pal_lines, hole_lines = [], []
            for ln, line in enumerate(lab.read_text().splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    cls, box, kp = parse(line)
                except ValueError as e:
                    qc_rows.append((s, lab.name, f"第{ln}行: {e}"))
                    continue
                for msg in qc(box, kp):
                    qc_rows.append((s, lab.name, f"第{ln}行: {msg}"))
                f = lambda b: " ".join(f"{x:.6f}" for x in b)
                pal_lines.append(f"0 {f(box)}")
                hole_lines.append(f"0 {f(box)}")
                stats[s]["pallet"] += 1
                for ids in HOLES.values():
                    hb = hole_box(kp, ids)
                    if hb is None:
                        stats[s]["skip_hole"] += 1
                    else:
                        hole_lines.append(f"1 {f(hb)}")
                        stats[s]["hole"] += 1
            stats[s]["img"] += 1
            for name, lines in (("pallet_det", pal_lines), ("hole_det", hole_lines)):
                link(img, out / name / "images" / s / img.name, a.copy)
                p = out / name / "labels" / s / lab.name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("\n".join(lines) + ("\n" if lines else ""))

    for name, names in (("pallet_det", ["pallet"]), ("hole_det", ["pallet", "fork_hole"])):
        y = f"path: {(out / name).resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n"
        y += "".join(f"  {i}: {n}\n" for i, n in enumerate(names))
        (out / name / "data.yaml").write_text(y, encoding="utf-8")
    with open(out / "qc_report.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["split", "label_file", "issue"])
        w.writerows(qc_rows)

    for s in SPLITS:
        print(s, stats[s])
    print(f"质检问题 {len(qc_rows)} 条 -> {out/'qc_report.csv'}(请逐条回到标注软件复查)")


if __name__ == "__main__":
    main()
