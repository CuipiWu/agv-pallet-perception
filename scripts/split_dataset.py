#!/usr/bin/env python3
"""把 图片+YOLO标注 按"场景组"划分为 train/val/test,并生成 data.yaml。

为什么按组:同一次连拍/同一场景的照片几乎一样,若分散到不同子集,
测试集会"见过"训练图,指标虚高。本脚本保证同一组只出现在一个子集。

分组方式:
  --group-mode time   按文件名里的时间戳聚类(手机/相机默认名 20261214_123125...),
                      相邻照片间隔 <= --time-gap 秒视为同一组(默认 10 秒)
  --group-mode regex  用正则从文件名取组名,如 --group-regex "^(.*)_n\\d+$"
分层(可选):
  --strata-regex  从文件名取"层"(如光照 ^(L[bd]) ),每层内部分别按比例划分,
                  保证暗光/多托盘等场景在三个子集里都有。

用法:
  python split_dataset.py --images imgs --labels labels --out dataset \
      --classes pallet --group-mode time
"""
import argparse, hashlib, random, re, shutil, sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ts_of(name: str):
    m = re.search(r"(\d{8})[_-]?(\d{6})", name)
    if not m:
        return None
    return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S").timestamp()


def make_groups(imgs, mode, gap, regex):
    groups = defaultdict(list)
    if mode == "regex":
        rx = re.compile(regex)
        for p in imgs:
            m = rx.search(p.stem)
            groups[m.group(1) if m and m.groups() else p.stem].append(p)
        return list(groups.values())
    # time 模式
    stamped, unstamped = [], []
    for p in imgs:
        t = ts_of(p.name)
        (stamped if t is not None else unstamped).append((t, p))
    stamped.sort(key=lambda x: (x[0], x[1].name))
    out, cur, last = [], [], None
    for t, p in stamped:
        if last is not None and t - last > gap:
            out.append(cur)
            cur = []
        cur.append(p)
        last = t
    if cur:
        out.append(cur)
    out += [[p] for _, p in unstamped]  # 没时间戳的各自成组,并提示
    if unstamped:
        print(f"[提示] {len(unstamped)} 张文件名没有时间戳,各自成组", file=sys.stderr)
    return out


def assign(groups, ratios, rng):
    """按图片数量把整组分配到 train/val/test,尽量贴近比例。"""
    names = ["train", "val", "test"]
    total = sum(len(g) for g in groups)
    target = {n: total * r for n, r in zip(names, ratios)}
    cnt = {n: 0 for n in names}
    res = {n: [] for n in names}
    groups = groups[:]
    rng.shuffle(groups)
    groups.sort(key=len, reverse=True)  # 大组先放,更容易凑比例
    for g in groups:
        # 放进"最缺图"的子集
        n = max(names, key=lambda k: target[k] - cnt[k])
        res[n].append(g)
        cnt[n] += len(g)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--classes", nargs="+", default=["pallet"])
    ap.add_argument("--ratios", nargs=3, type=float, default=[0.7, 0.15, 0.15])
    ap.add_argument("--group-mode", choices=["time", "regex"], default="time")
    ap.add_argument("--time-gap", type=float, default=10.0)
    ap.add_argument("--group-regex", default=r"^(.*)_n\d+$")
    ap.add_argument("--strata-regex", default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    img_dir, lab_dir, out = Path(a.images), Path(a.labels), Path(a.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"输出目录 {out} 非空,请换一个或清空,避免旧文件混入")
    imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT)
    if not imgs:
        sys.exit("没找到图片")
    if abs(sum(a.ratios) - 1) > 1e-6:
        sys.exit("ratios 之和必须为 1")

    # 缺标注文件的图:视为"无目标(负样本)"创建空标注,但会列出来让你确认
    missing = [p for p in imgs if not (lab_dir / (p.stem + ".txt")).exists()]
    if missing:
        print(f"[注意] {len(missing)} 张图没有标注文件,将按「无托盘负样本」处理:", file=sys.stderr)
        for p in missing[:10]:
            print("   ", p.name, file=sys.stderr)

    # 完全相同的图只保留一张
    seen, uniq = {}, []
    for p in imgs:
        h = md5(p)
        if h in seen:
            print(f"[去重] {p.name} 与 {seen[h].name} 内容相同,已跳过", file=sys.stderr)
        else:
            seen[h] = p
            uniq.append(p)
    imgs = uniq

    rng = random.Random(a.seed)
    strata = defaultdict(list)
    for p in imgs:
        key = "all"
        if a.strata_regex:
            m = re.search(a.strata_regex, p.stem)
            key = m.group(1) if m and m.groups() else (m.group(0) if m else "other")
        strata[key].append(p)

    final = {"train": [], "val": [], "test": []}
    for key, plist in sorted(strata.items()):
        gs = make_groups(plist, a.group_mode, a.time_gap, a.group_regex)
        part = assign(gs, a.ratios, rng)
        for n in final:
            final[n] += [p for g in part[n] for p in g]

    for n, plist in final.items():
        (out / "images" / n).mkdir(parents=True, exist_ok=True)
        (out / "labels" / n).mkdir(parents=True, exist_ok=True)
        for p in plist:
            shutil.copy2(p, out / "images" / n / p.name)
            src = lab_dir / (p.stem + ".txt")
            dst = out / "labels" / n / (p.stem + ".txt")
            if src.exists():
                shutil.copy2(src, dst)
            else:
                dst.write_text("")

    # 校验:三个子集之间无重名、无内容重复
    names = {n: {p.name for p in pl} for n, pl in final.items()}
    for x, y in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert not (names[x] & names[y]), f"{x}/{y} 有重名文件"
    hashes = {n: {md5(out / "images" / n / p.name) for p in pl} for n, pl in final.items()}
    for x, y in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert not (hashes[x] & hashes[y]), f"{x}/{y} 有内容重复"

    yaml = f"path: {out.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
    yaml += f"names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(a.classes))
    (out / "data.yaml").write_text(yaml, encoding="utf-8")

    # 同时输出清单,方便写进工单
    lines = ["split,image"] + [f"{n},{p.name}" for n, pl in final.items() for p in pl]
    (out / "split.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("划分完成:")
    for n, pl in final.items():
        print(f"  {n:5s} {len(pl):4d} 张")
        if a.strata_regex:
            c = defaultdict(int)
            for p in pl:
                m = re.search(a.strata_regex, p.stem)
                c[(m.group(1) if m and m.groups() else m.group(0)) if m else "other"] += 1
            print("        分层:", dict(sorted(c.items())))
    print(f"data.yaml 与 split.csv 已写入 {out}")


if __name__ == "__main__":
    main()
