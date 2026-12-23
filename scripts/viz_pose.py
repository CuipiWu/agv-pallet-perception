#!/usr/bin/env python3
"""加载训练好的 pose 模型,把 12 个关键点连成 3 个框并画出来。

三个框:
  外轮廓  kp0-1-2-3     (绿色)
  左叉孔  kp4-5-6-7     (橙色)
  右叉孔  kp8-9-10-11   (青色)
点的颜色:置信度 >= kp-thr 实心,低于的画成灰色空心圈(表示"不确定/可能被遮挡")。
某个框 4 个点都够置信才画闭合框;否则只在相邻的可信点之间连线。

用法示例:
  # 一个文件夹的图片 -> 输出到 viz_out/
  python viz_pose.py --model runs/pose/boot1/weights/best.pt --source pre_src --out viz_out
  # 单张图
  python viz_pose.py --model best.pt --source img.jpg --out viz_out
  # USB 相机实时(0 = /dev/video0),按 q 退出
  python viz_pose.py --model best.pt --source 0 --show
  # 视频文件
  python viz_pose.py --model best.pt --source test.mp4 --out viz_out --show
"""
import argparse, sys, time
from pathlib import Path
import cv2
import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
VID_EXT = {".mp4", ".avi", ".mov", ".mkv"}
# (名称, 关键点索引, BGR 颜色)
QUADS = [
    ("outer", [0, 1, 2, 3], (0, 220, 0)),
    ("holeL", [4, 5, 6, 7], (0, 140, 255)),
    ("holeR", [8, 9, 10, 11], (255, 200, 0)),
]


def draw_instance(img, kxy, kconf, box_xyxy=None, box_conf=None, kp_thr=0.5, label_idx=True):
    """在 img 上原地画一个托盘:kxy (12,2) 像素坐标,kconf (12,) 置信度。"""
    n = len(kxy)
    ok = [(kconf[i] >= kp_thr) and not (kxy[i][0] == 0 and kxy[i][1] == 0) for i in range(n)]
    if box_xyxy is not None:
        x0, y0, x1, y1 = [int(round(v)) for v in box_xyxy]
        cv2.rectangle(img, (x0, y0), (x1, y1), (160, 160, 160), 1)
        if box_conf is not None:
            cv2.putText(img, f"pallet {box_conf:.2f}", (x0, max(12, y0 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    for name, idx, color in QUADS:
        pts = [(int(round(kxy[i][0])), int(round(kxy[i][1]))) for i in idx]
        if all(ok[i] for i in idx):
            cv2.polylines(img, [np.array(pts, np.int32)], True, color, 2, cv2.LINE_AA)
        else:  # 只连相邻且都可信的点
            for a, b in zip(range(4), [1, 2, 3, 0]):
                if ok[idx[a]] and ok[idx[b]]:
                    cv2.line(img, pts[a], pts[b], color, 2, cv2.LINE_AA)
    for i in range(n):
        p = (int(round(kxy[i][0])), int(round(kxy[i][1])))
        if kxy[i][0] == 0 and kxy[i][1] == 0:
            continue
        color = next(c for _, idx, c in QUADS if i in idx)
        if ok[i]:
            cv2.circle(img, p, 4, color, -1, cv2.LINE_AA)
            cv2.circle(img, p, 5, (0, 0, 0), 1, cv2.LINE_AA)
        else:
            cv2.circle(img, p, 5, (150, 150, 150), 1, cv2.LINE_AA)
        if label_idx:
            cv2.putText(img, str(i), (p[0] + 5, p[1] - 5), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def dedup_keep(bxy, bc, iou_thr):
    """按框置信度从高到低,去掉与已保留框 IoU > iou_thr 的重复检测。返回保留的下标列表。"""
    order = sorted(range(len(bc)), key=lambda i: -float(bc[i]))
    keep = []
    for i in order:
        x0, y0, x1, y1 = [float(v) for v in bxy[i]]
        ai = max(0.0, x1 - x0) * max(0.0, y1 - y0)
        dup = False
        for j in keep:
            u0, v0, u1, v1 = [float(v) for v in bxy[j]]
            iw = max(0.0, min(x1, u1) - max(x0, u0))
            ih = max(0.0, min(y1, v1) - max(y0, v0))
            inter = iw * ih
            aj = max(0.0, u1 - u0) * max(0.0, v1 - v0)
            union = ai + aj - inter
            if union > 0 and inter / union > iou_thr:
                dup = True
                break
        if not dup:
            keep.append(i)
    return sorted(keep)


def annotate(model, frame, conf, kp_thr, imgsz, dedup_iou=0.6):
    res = model.predict(frame, conf=conf, imgsz=imgsz, verbose=False)[0]
    out = frame.copy()
    info = []
    if res.keypoints is not None and len(res.boxes):
        kxy = res.keypoints.xy.cpu().numpy()                  # (N,12,2)
        kc = res.keypoints.conf
        kc = kc.cpu().numpy() if kc is not None else np.ones(kxy.shape[:2])
        bxy = res.boxes.xyxy.cpu().numpy()
        bc = res.boxes.conf.cpu().numpy()
        for j in dedup_keep(bxy, bc, dedup_iou):
            draw_instance(out, kxy[j], kc[j], bxy[j], bc[j], kp_thr)
            info.append((float(bc[j]), kc[j].round(2).tolist()))
    return out, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--source", required=True, help="图片/文件夹/视频/相机编号")
    ap.add_argument("--out", default=None, help="保存目录;相机/视频不填则只显示")
    ap.add_argument("--conf", type=float, default=0.25, help="框置信度阈值")
    ap.add_argument("--kp-thr", type=float, default=0.5, help="关键点置信度阈值")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--dedup-iou", type=float, default=0.6, help="框 IoU 高于此值视为重复检测;设 1 关闭")
    ap.add_argument("--show", action="store_true", help="弹窗显示(按 q 退出,图片模式按任意键下一张)")
    ap.add_argument("--verbose-kp", action="store_true", help="终端打印每个点的置信度")
    a = ap.parse_args()

    from ultralytics import YOLO  # 延迟导入,便于单独测试画图函数
    model = YOLO(a.model)
    out = Path(a.out) if a.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)

    src = a.source
    if src.isdigit():
        cap = cv2.VideoCapture(int(src))
        mode = "stream"
    else:
        p = Path(src)
        if p.is_dir():
            files = sorted(f for f in p.iterdir() if f.suffix.lower() in IMG_EXT)
            mode = "images"
        elif p.suffix.lower() in IMG_EXT:
            files, mode = [p], "images"
        elif p.suffix.lower() in VID_EXT:
            cap, mode = cv2.VideoCapture(str(p)), "stream"
        else:
            sys.exit(f"无法识别的 source: {src}")

    if mode == "images":
        if not files:
            sys.exit("没找到图片")
        for f in files:
            frame = cv2.imdecode(np.fromfile(str(f), dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                print("读取失败", f); continue
            vis, info = annotate(model, frame, a.conf, a.kp_thr, a.imgsz, a.dedup_iou)
            print(f"{f.name}: 检测到 {len(info)} 个托盘", [round(c, 2) for c, _ in info])
            if a.verbose_kp:
                for c, k in info: print("   kp conf:", k)
            if out:
                cv2.imencode(".jpg", vis)[1].tofile(str(out / (f.stem + "_viz.jpg")))
            if a.show:
                cv2.imshow("pallet pose", vis)
                if cv2.waitKey(0) & 0xFF == ord("q"):
                    break
        cv2.destroyAllWindows()
        return

    # 视频 / 相机
    if not cap.isOpened():
        sys.exit("打不开相机/视频")
    writer, t0, n = None, time.time(), 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = time.time()
        vis, info = annotate(model, frame, a.conf, a.kp_thr, a.imgsz, a.dedup_iou)
        fps = 1.0 / max(time.time() - t, 1e-6)
        cv2.putText(vis, f"FPS {fps:.1f}  pallets {len(info)}", (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
        if out and writer is None:
            h, w = vis.shape[:2]
            writer = cv2.VideoWriter(str(out / "viz.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (w, h))
        if writer:
            writer.write(vis)
        if a.show or not out:
            cv2.imshow("pallet pose", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        n += 1
    cap.release()
    if writer: writer.release()
    cv2.destroyAllWindows()
    print(f"共 {n} 帧")


if __name__ == "__main__":
    main()
