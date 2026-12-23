import re, shutil
from pathlib import Path

clean = Path("clean")
files = sorted(clean.glob("*.jpg"), key=lambda p: re.search(r"\d{8}_\d{6}", p.name).group())
boot = files[::5][:40]                      # 每 5 张取 1 张,覆盖所有拍摄时段
rest = [p for p in files if p not in boot]
batches = {"batch01_boot40": boot, "batch02": rest[:60], "batch03": rest[60:]}
for name, lst in batches.items():
    Path(name).mkdir(exist_ok=True)
    for p in lst:
        shutil.copy2(p, Path(name) / p.name)    # 复制,clean/ 原图不动
    print(name, len(lst))
