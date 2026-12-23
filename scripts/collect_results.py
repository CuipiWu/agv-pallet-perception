#!/usr/bin/env python3
"""把工单里要填的训练/评测数值从训练输出里直接导出来(不手抄、不修约)。

1) 训练参数与验证集结果(基线/对照实验各一个 run 目录):
   python3 collect_results.py runs --run 基线=/path/runs/pose/boot200 --run 对照一=/path/runs/pose/ctrl1 --run 对照二=/path/runs/pose/ctrl2
   读取 <run>/args.yaml 与 <run>/results.csv, 输出模型、epochs、imgsz、batch、
   与默认值不同的增强参数、训练耗时(results.csv 的 time 列最后一行, 秒)、best epoch、验证集 mAP50。
   best epoch 按 ultralytics 的 fitness(框与关键点各 0.1*mAP50+0.9*mAP50-95 相加)取最大的那一轮。

2) 测试集指标 + 帧率(用 best.pt 在 test 子集上评测):
   python3 collect_results.py test --model /path/best.pt --data /path/data.yaml --imgsz 640 --device 0
   输出框与关键点的 Precision/Recall/mAP50/mAP50-95, 以及单张推理耗时与 FPS。
   FPS 是在 test 图片上逐张 predict、预热后取平均, 不含图片读取与画图之外的外部流程。
"""
import argparse
import csv
import glob
import os
import time

DEFAULT_AUG = {"hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4, "degrees": 0.0, "translate": 0.1,
               "scale": 0.5, "shear": 0.0, "perspective": 0.0, "flipud": 0.0, "fliplr": 0.5,
               "mosaic": 1.0, "mixup": 0.0, "close_mosaic": 10, "erasing": 0.4}


def load_args(path):
    out = {}
    if not os.path.exists(path):
        return out
    for line in open(path, encoding="utf-8"):
        if ":" in line and not line.startswith((" ", "-", "#")):
            k, v = line.split(":", 1)
            out[k.strip()] = v.strip().strip("'\"")
    return out


def load_results(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    head = [h.strip() for h in rows[0]]
    data = [[c.strip() for c in r] for r in rows[1:] if r]
    return head, data


def col(head, data, name):
    if name not in head:
        return None
    i = head.index(name)
    return [float(r[i]) for r in data]


def fitness(head, data):
    def part(m50, m5095):
        a, b = col(head, data, m50), col(head, data, m5095)
        return [0.1 * x + 0.9 * y for x, y in zip(a, b)] if a and b else None
    fb = part("metrics/mAP50(B)", "metrics/mAP50-95(B)")
    fp = part("metrics/mAP50(P)", "metrics/mAP50-95(P)")
    if fb and fp:
        return [x + y for x, y in zip(fb, fp)]
    return fb or fp


def cmd_runs(a):
    for item in a.run:
        name, path = item.split("=", 1)
        ar = load_args(os.path.join(path, "args.yaml"))
        head, data = load_results(os.path.join(path, "results.csv"))
        fit = fitness(head, data)
        k = max(range(len(fit)), key=fit.__getitem__)
        ep = col(head, data, "epoch")
        t = col(head, data, "time")
        diff = {x: ar[x] for x in DEFAULT_AUG if x in ar and float(ar[x]) != DEFAULT_AUG[x]}
        print(f"==== {name}  ({path})")
        print("模型:", ar.get("model"), "| epochs:", ar.get("epochs"), "| imgsz:", ar.get("imgsz"),
              "| batch:", ar.get("batch"), "| seed:", ar.get("seed"))
        print("与 ultralytics 默认值不同的增强参数:", diff or "无(全部为默认)")
        print("results.csv 共", len(data), "轮; 训练耗时(最后一行 time 列, 秒):", t[-1] if t else "n/a")
        print("best epoch:", int(ep[k]) if ep else k + 1, "(按框+关键点 fitness)")
        for n in ("metrics/mAP50(B)", "metrics/mAP50-95(B)", "metrics/mAP50(P)", "metrics/mAP50-95(P)"):
            c = col(head, data, n)
            if c:
                print(f"  验证集 {n} @best epoch = {c[k]}")
        print("  注意: 这是验证集数值; 工单要的最终指标请用 test 子命令在测试集上测。")


def cmd_test(a):
    from ultralytics import YOLO
    m = YOLO(a.model)
    r = m.val(data=a.data, split="test", imgsz=a.imgsz, device=a.device, plots=True, verbose=False)
    b = r.box
    print("测试集 框:  P=%r R=%r mAP50=%r mAP50-95=%r" % (b.mp, b.mr, b.map50, b.map))
    p = getattr(r, "pose", None)
    if p is not None:
        print("测试集 关键点: P=%r R=%r mAP50=%r mAP50-95=%r" % (p.mp, p.mr, p.map50, p.map))
    # FPS: 在 test 图片上逐张推理
    import yaml
    d = yaml.safe_load(open(a.data))
    root = d.get("path", os.path.dirname(a.data))
    rel = d.get("test")
    imgs = []
    for e in (("jpg", "jpeg", "png")):
        imgs += glob.glob(os.path.join(root, rel, "*." + e))
    imgs = sorted(imgs)[: a.fps_n]
    if not imgs:
        print("找不到 test 图片, 跳过 FPS"); return
    for im in imgs[:5]:
        m.predict(im, imgsz=a.imgsz, device=a.device, verbose=False)   # 预热
    t0 = time.perf_counter()
    for im in imgs:
        m.predict(im, imgsz=a.imgsz, device=a.device, verbose=False)
    dt = (time.perf_counter() - t0) / len(imgs)
    print(f"推理(含前后处理): {dt*1000:.3f} ms/张, FPS={1.0/dt:.3f} (n={len(imgs)}, imgsz={a.imgsz}, device={a.device})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("runs"); r.add_argument("--run", action="append", required=True)
    t = sp.add_parser("test")
    t.add_argument("--model", required=True); t.add_argument("--data", required=True)
    t.add_argument("--imgsz", type=int, default=640); t.add_argument("--device", default="0")
    t.add_argument("--fps-n", dest="fps_n", type=int, default=100)
    a = ap.parse_args()
    cmd_runs(a) if a.cmd == "runs" else cmd_test(a)
