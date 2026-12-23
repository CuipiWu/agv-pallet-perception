# 模型权重

训练权重 `.pt` 不纳入 Git（根目录 `.gitignore` 已忽略 `*.pt`）。

从 GitHub Releases 下载最终权重后，将其放在本目录并命名为 `best.pt`：

```
weights/best.pt
```

`camera_driver_py` 的 `camera_pallet_node` 默认 `model_path` 即指向 `weights/best.pt`，也可通过启动参数覆盖：

```bash
ros2 launch camera_driver_py pallet_camera_only.launch.py
# 或
ros2 run camera_driver_py camera_pallet_node --ros-args -p model_path:=/path/to/best.pt
```

各轮训练使用的参数与指标见 `runs/pose/*/args.yaml` 与 `results.csv`，可据此重训复现。
