#!/usr/bin/env python3
"""用训练好的 pose 模型预标注,直接生成标注软件能打开的 JSON(与你已有的 JSON 同格式)。

做法:以你手标的某个 JSON 作模板(--template),复制它的全部顶层字段和一个"点"的字段结构,
      只替换 label / points / group_id / 图片尺寸,因此不需要我预先知道软件的 JSON 细节。
点的处理:
  置信度 >= --kp-thr           -> 正常点(difficult=False)
  --soft-thr <= 置信度 < kp-thr -> 也画出来,但勾上"困难标志"(difficult=True),提醒你重点检查
  置信度 <  --soft-thr          -> 不生成(你自己补)
安全:默认输出到单独目录 --out,绝不覆盖你已标好的 JSON;若 --labeled-dir 里已有同名 JSON,则该图跳过。

用法:
  python pred2json.py --model runs/pose/boot1-2/weights/best.pt \
      --images pre_src --template batch01_boot40/img_0001_20261214_094048.json \
      --out prelabel_json [--labeled-dir batch01_boot40]
然后把 prelabel_json/ 里的 JSON 复制到图片所在目录,用软件打开图片检查修改。
"""
import argparse, copy, json, re, sys
from pathlib import Path

NK = 12
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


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


def load_template(path):
    t = json.loads(Path(path).read_text(encoding="utf-8"))
    proto = next((s for s in t.get("shapes", []) if s.get("shape_type") == "point"), None)
    if proto is None:
        proto = {"label": "kp0", "points": [[0, 0]], "group_id": None,
                 "shape_type": "point", "flags": {}}
        print("[提示] 模板里没有 point 形状,使用默认结构", file=sys.stderr)
    prefix = re.sub(r"\d+\s*$", "", str(proto.get("label", "kp0")))
    return t, proto, prefix


def build_json(template, proto, prefix, image_name, W, H, instances, kp_thr, soft_thr):
    """instances: [ (kxy(12,2) 像素坐标, kconf(12,)) ]"""
    js = copy.deepcopy(template)
    js["shapes"] = []
    if "imagePath" in js: js["imagePath"] = image_name
    if "imageData" in js: js["imageData"] = None
    if "imageHeight" in js: js["imageHeight"] = int(H)
    if "imageWidth" in js: js["imageWidth"] = int(W)
    nshape = 0
    for j, (kxy, kc) in enumerate(instances, start=1):
        for i in range(NK):
            x, y, c = float(kxy[i][0]), float(kxy[i][1]), float(kc[i])
            if c < soft_thr or (x == 0 and y == 0):
                continue
            s = copy.deepcopy(proto)
            s["label"] = f"{prefix}{i}"
            s["points"] = [[x, y]]
            s["group_id"] = j
            s["shape_type"] = "point"
            if "difficult" in s:
                s["difficult"] = bool(c < kp_thr)
            elif c < kp_thr:
                s.setdefault("flags", {})["uncertain"] = True
            if "score" in s:
                s["score"] = round(c, 4)
            js["shapes"].append(s)
            nshape += 1
    return js, nshape


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--template", required=True, help="你手标的一个 JSON")
    ap.add_argument("--out", required=True)
    ap.add_argument("--labeled-dir", default=None, help="已标注目录,其中已有 JSON 的图跳过")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--kp-thr", type=float, default=0.5)
    ap.add_argument("--soft-thr", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--dedup-iou", type=float, default=0.6, help="框 IoU 高于此值视为重复检测,只留高置信的;设 1 关闭")
    a = ap.parse_args()

    template, proto, prefix = load_template(a.template)
    from ultralytics import YOLO
    model = YOLO(a.model)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    lab = Path(a.labeled_dir) if a.labeled_dir else None

    files = sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in IMG_EXT)
    n_done = n_skip = n_none = 0
    for f in files:
        if lab and (lab / (f.stem + ".json")).exists():
            n_skip += 1
            continue
        res = model.predict(str(f), conf=a.conf, imgsz=a.imgsz, verbose=False)[0]
        H, W = res.orig_shape
        inst = []
        if res.keypoints is not None and len(res.boxes):
            kxy = res.keypoints.xy.cpu().numpy()
            kc = res.keypoints.conf
            kc = kc.cpu().numpy() if kc is not None else None
            if kc is None:
                import numpy as np
                kc = np.ones(kxy.shape[:2])
            bxy = res.boxes.xyxy.cpu().numpy()
            bc = res.boxes.conf.cpu().numpy()
            keep = dedup_keep(bxy, bc, a.dedup_iou)
            if len(keep) < len(bxy):
                print(f"   {f.name}: 去掉 {len(bxy) - len(keep)} 个重复框")
            inst = [(kxy[j], kc[j]) for j in keep]
        if not inst:
            n_none += 1
            print(f"{f.name}: 没检测到托盘,不生成 JSON(请手标)")
            continue
        js, ns = build_json(template, proto, prefix, f.name, W, H, inst, a.kp_thr, a.soft_thr)
        (out / (f.stem + ".json")).write_text(json.dumps(js, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{f.name}: {len(inst)} 个托盘, {ns} 个点")
        n_done += 1
    print(f"完成 {n_done} 张;已标注跳过 {n_skip};没检测到 {n_none}。输出: {out}")


if __name__ == "__main__":
    main()
