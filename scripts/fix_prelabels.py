#!/usr/bin/env python3
"""把 `yolo pose predict save_txt=True` 的预测 txt 转成标准 YOLO-Pose 标注(可导入标注软件)。

预测结果里每个关键点的第三个数是置信度(0~1小数),标注格式要求是可见性 0/1/2。
本脚本:
  - 关键点置信度 >= --kp-thr  -> v=2,保留坐标
  - 关键点置信度 <  --kp-thr  -> 写成 0 0 0(当作"没标",由你人工补)
  - 整个检测的框置信度太低的(若文件里带了框置信度)丢弃
  - 兼容行尾带/不带框置信度:41 个数(无)或 42 个数(有)
用法:
  python fix_prelabels.py --src runs/pre_batch02/labels --out prelabels_batch02 [--kp-thr 0.5]
输出的 txt 与图片同名,可放进批次目录后用标注软件导入,**必须逐张人工检查修正**。
"""
import argparse, sys
from pathlib import Path

NK = 12


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kp-thr", type=float, default=0.5)
    ap.add_argument("--box-thr", type=float, default=0.3)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    nfile = nobj = nkp = nkeep = 0
    for f in sorted(Path(a.src).glob("*.txt")):
        res = []
        for line in f.read_text().splitlines():
            t = line.split()
            if not t:
                continue
            if len(t) not in (5 + NK * 3, 5 + NK * 3 + 1):
                print(f"[跳过] {f.name}: 字段数 {len(t)},应为 {5+NK*3} 或 {5+NK*3+1}", file=sys.stderr)
                continue
            v = list(map(float, t))
            if len(v) == 5 + NK * 3 + 1 and v[-1] < a.box_thr:
                continue
            nobj += 1
            parts = [str(int(v[0]))] + [f"{x:.6f}" for x in v[1:5]]
            for i in range(NK):
                x, y, c = v[5 + 3 * i: 8 + 3 * i]
                nkp += 1
                if c >= a.kp_thr:
                    parts += [f"{x:.6f}", f"{y:.6f}", "2"]
                    nkeep += 1
                else:
                    parts += ["0", "0", "0"]
            res.append(" ".join(parts))
        (out / f.name).write_text("\n".join(res) + ("\n" if res else ""))
        nfile += 1
    print(f"处理 {nfile} 个文件,{nobj} 个托盘;关键点保留 {nkeep}/{nkp}")
    print(f"输出: {out}")


if __name__ == "__main__":
    main()
