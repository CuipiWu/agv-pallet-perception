# AGV 托盘识别、测距与位姿估测（智能叉车场景）

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![ROS 2](https://img.shields.io/badge/ROS%202-Jazzy-blue)](https://docs.ros.org/en/jazzy/)
[![Python](https://img.shields.io/badge/Python-3.12-blue)](https://www.python.org/)
[![Ultralytics](https://img.shields.io/badge/ultralytics-8.4.69-blue)](https://docs.ultralytics.com/)

基于 12 关键点 YOLO26n-Pose 的托盘检测，结合相机内参、托盘正面平面模型 PnP 与地面直线法融合，输出托盘相对相机的距离与偏转角；核心创新是**模型递归进化的标注流水线**（少量手工标注冷启动 → 小模型预标注 → 人工修正 → 扩量重训 → 再预标注）。

## 系统架构

```mermaid
flowchart LR
    CAM[USB 相机 640×480] -->|camera_pallet_node| YOLO[YOLO26n-Pose<br/>12 关键点检测]
    YOLO -->|/pallet/detections| PNP[PnP 测距<br/>IPPE + LM]
    YOLO -->|kp3/7/6/11/10/2| GROUND[地面落点拟合直线]
    FLOOR[地砖标定<br/>floor_calib.json] --> GROUND
    PNP --> FUSE[0.7:0.3 融合<br/>5 帧中值]
    GROUND --> FUSE
    FUSE --> OUT[/camera/image_range<br/>距离 + 偏转角/]
    CAM -->|cv2.remap| RECT[/camera/image_rect/]
    RECT --> RVIZ[RViz2 可视化]
```

## 递归进化流程

```mermaid
flowchart TD
    S0[Stage 0: 手工标注 38 张<br/>12 关键点] --> M1[训练小模型 M1<br/>boot1-2]
    M1 -->|pred2json.py 预标注| P1[19 张预标注 JSON]
    P1 -->|人工逐张修正| C1[修正后标注]
    C1 --> S2[复核 60 张 → 扩至 98 张<br/>boot38 / boot100]
    S2 --> M2[训练 M2<br/>boot2-2 / boot3]
    M2 -->|再预标注 + 复核 109 张| S3[最终 207 张 / 392 托盘<br/>boot200/ds]
    S3 --> M3[最终模型 M3<br/>boot200]
    M3 -.->|下一轮可继续| P1
```

每一轮只增数据、沿用同一 12 关键点定义，用 `runs/pose/*/results.csv` 记录迭代增益，详见[核心创新](#核心创新模型递归进化)。

## 指标（测试集，最终权重）

| 指标 | 实测值 |
|---|---|
| mAP50(B) / mAP50(P) | 97.14% / 97.14% |
| mAP50-95 | 94.78% |
| Precision / Recall | 99.90% / 94.74% |
| 推理帧率 | 30 Hz |
| 检测距离 | 0–4 m，相对误差 0.01–0.03 m |
| 偏转角误差 | 中心 0–2°，两侧 0–5° |
| 检出率 | 1–3 m 100%，3–4 m 93.33%，遮挡/多托盘 100% |

环境：Python 3.12、ROS 2 Jazzy、PyTorch 2.5.1+cu121、ultralytics 8.4.69、OpenCV 4.13.0、RTX 4060 Laptop 8G、USB 摄像头 640×480。

## 12 关键点定义

```
kp0 —— kp1        托盘正面上外轮廓
|        |        kp4–7  左叉孔（左上/右上/右下/左下）
kp3 —— kp2         kp8–11 右叉孔（左上/右上/右下/左下）
```

框由关键点外接自动生成，无需手标矩形框；标注顺序固定，`flip_idx: [1,0,3,2,9,8,11,10,5,4,7,6]`。

## 目录结构

```
config/            相机内参 ost.yaml、地砖标定 floor_calib.json
ros2_ws/src/       camera_driver / camera_driver_py / lidar_perception
scripts/           数据清洗、标注转换、递归预标注、划分、可视化、指标导出脚本
data/boot200/ds/   最终数据集（207 图 + 207 标签，train/val/test）
data/recursion/    递归进化各阶段的标注与可视化证据（图片均复用最终数据集，不重复存储）
runs/pose/         各轮训练参数、results.csv 与曲线图
```

## 核心创新：模型递归进化

全程只标注 12 个关键点，用上一代模型给下一批图预标注，人工只做修正，标注效率与模型精度逐轮提升：

| 轮次 | 手工/复核标注 | 模型产物 | 对应脚本与证据 |
|---|---|---|---|
| Stage 0 冷启动 | 38 张手工关键点（`data/recursion/stage0_seed38_json/`） | — | `scripts/make_batches.py`、`scripts/json2pose.py` |
| Stage 1 小模型 M1 | 19–20 张（`stage1_boot20_labels/`，19 个托盘） | `runs/pose/boot1-2/`，关键点位置杂乱、泛化差 | `scripts/pred2json.py` |
| Stage 2 预标注+修正 | M1 预标 19 张（`stage1_model1_pred_json/`）→ 人工逐张修正（`stage1_corrected_json/`）；再复核 60 张（`stage2_review02_json/`），扩到 38→98 张（`stage2_boot38_labels/`） | `runs/pose/boot2-2/`（M2） | `scripts/fix_prelabels.py`、`scripts/viz_pose.py` |
| Stage 3 再迭代 | 复核 109 张（`stage3_review03_json/`），扩到 207 张 / 392 个托盘（`stage3_boot100_labels/` → `data/boot200/ds/`） | `runs/pose/boot3/`、`runs/pose/boot200/`（M3） | `scripts/split_dataset.py`（按 10 s 时间间隔分层划分，防相邻帧泄漏） |
| 扩展实验 | 最终 209 张标注 | `runs/pose/pallet_s_209-2/`（YOLO26s-Pose） | `scripts/collect_results.py` |

关键设计：`pred2json.py` 以已有标注 JSON 为模板直接生成标注软件可打开的预标注文件，低置信度点勾"困难标志"提醒复核，且**绝不覆盖已标 JSON**；`fix_prelabels.py` 负责把预测置信度转换成 YOLO-Pose 可见性（0/1/2）；`json2pose.py` 做重复点/缺 `group_id`/孤立点质检并由关键点外接生成框；`viz_pose.py` 把 3 个四边形（外轮廓、左右叉孔）叠图人工抽检。

## 测距与偏转角

- 托盘正面平面模型：长 100 cm、高 13 cm、叉孔 28×10 cm、孔外侧边到托盘边 13.5 cm。
- PnP（IPPE + LM）求相机光心到正面中心直线距离；12 关键点参与求解。
- 偏转角：地面标定 21 cm 地砖得地面相对相机位姿（`config/floor_calib.json`），将 kp3/7/6/11/10/2 投影到地面拟合直线，与 PnP 结果按 0.7:0.3 融合，取最近 5 帧中值；底边离地超过 0.07 m 时退回 PnP。
- 检测在原始画面进行，关键点用 `undistortPoints` 去畸变后测距；重复框按 IoU 0.6 去重。

## 环境安装

```bash
# 1) 系统依赖（Ubuntu 24.04 / ROS 2 Jazzy）
sudo apt install python3-opencv python3-numpy python3-scipy ros-jazzy-cv-bridge \
    ros-jazzy-sensor-msgs ros-jazzy-std-msgs

# 2) Python 依赖（注意不要用 venv 运行 ROS 节点，避免 cv_bridge 与 numpy 2 的 ABI 冲突）
pip install ultralytics==8.4.69 torch==2.5.1+cu121

# 3) 第三方激光雷达依赖（可选，仅 lidar_perception 需要）
git clone https://github.com/robotics-in-robotics/rplidar_ros.git ros2_ws/src/rplidar_ros

# 4) 下载权重到 weights/best.pt（见下方「权重与第三方依赖」）
```

> 相机标定文件 `config/ost.yaml` 与地砖标定 `config/floor_calib.json` 已随仓库提供；换相机或改变相机高度/俯仰角时需重新标定。

## 复现命令

```bash
# 1) 质量报告（不删原图）+ 分批
python scripts/filter_report.py --images <imgs> --out filter_report.csv
python scripts/make_batches.py

# 2) X-AnyLabeling 12 关键点标注 -> YOLO-Pose 格式
python scripts/json2pose.py --src <json_dir> --out <labels_dir>

# 3) 按拍摄时间分组分层划分，防止相邻帧泄漏
python scripts/split_dataset.py --images <imgs> --labels <labels> \
    --out data/boot200/ds --classes pallet --group-mode time

# 4) 训练（data.yaml 已改为相对路径）
yolo pose train model=yolo26n-pose.pt data=data/boot200/ds/data.yaml \
    epochs=200 imgsz=640 batch=16

# 5) 递归预标注 -> 人工修正 -> 重训
python scripts/pred2json.py --model runs/pose/boot1-2/weights/best.pt \
    --images <new_imgs> --template <seed.json> --out <prelabel_json>
python scripts/fix_prelabels.py --src <predict_txt> --out <labels_yolo>
python scripts/viz_pose.py --model <best.pt> --source <imgs> --out <viz_out>

# 6) 指标导出（不手抄，直接读 args.yaml / results.csv）
python scripts/collect_results.py runs --run 基线=runs/pose/boot200
python scripts/collect_results.py test --model <best.pt> --data data/boot200/ds/data.yaml

# 7) ROS 2 构建与运行
cd ros2_ws && colcon build --symlink-install && source install/setup.bash
```

## 权重与第三方依赖

- 训练权重 `.pt` 与官方预训练权重不入库（`.gitignore` 已忽略 `*.pt`），已发布在 [Releases v1.0](https://github.com/CuipiWu/agv-pallet-perception/releases/tag/v1.0)：
  - `best.pt`（YOLO26n-Pose 最终模型，6.7 MB）→ 下载后放到 `weights/best.pt`（`camera_pallet_node` 的 `model_path` 默认指向此处）
  - `yolo26s-best.pt`（YOLO26s-Pose 扩展实验，22 MB）
  - 也可按 `runs/pose/*/args.yaml` 中的参数自行重训。
- `rplidar_ros` 为第三方 BSD 依赖（含 SDK），不随本仓库分发，需单独拉取到 `ros2_ws/src/rplidar_ros`。
- 所有 ROS 节点与 launch 的 `ost.yaml`、`floor_calib.json`、`best.pt` 默认路径均已改为基于 `__file__` 的 `config/` / `weights/` 相对定位，不依赖当前工作目录，也不含本机用户名；仍可通过 launch 参数或 `--ros-args -p` 覆盖。

## 常见问题

| 现象 | 原因 | 解决 |
|---|---|---|
| `ModuleNotFoundError: camera_driver_py.camera_pallet_node` | 入口点与文件名不一致 | 核对 `setup.py` console_scripts 与模块文件名，重新 `colcon build --symlink-install` 并 `source install/setup.bash` |
| 预训练/数据集 `FileNotFoundError` | 未先运行数据集划分或用了相对路径 | 先跑 `split_dataset.py`，`data.yaml` 的 `path` 用相对路径或绝对路径 |
| 同一托盘出现两个重叠框 | YOLO-Pose 端到端输出头无 NMS | 在 `viz_pose.py`、`pred2json.py` 与检测节点中按 IoU 0.6 去重（已实现） |
| 距离准但偏转角不准 | 正面仅 13 cm 高，重投影误差对 3–5° 不敏感 | 用 20.5 cm 地砖标定地面，落地的 6 点投影拟合直线，与 PnP 按 0.7:0.3 融合 + 5 帧中值（已实现） |
| `cv2.solvePnP` 断言失败（点数不符） | 传入像素数组非连续内存 | 转成连续 `float64` 数组，并忽略 3 px 内重复点击（已实现） |
| `cv_bridge` 与 numpy 2 ABI 报错 | 在 venv 内运行 ROS 节点 | 直接在系统 Python 环境运行 ROS 节点，不选 venv |

## 快速开始

```bash
git clone https://github.com/CuipiWu/agv-pallet-perception.git
cd agv-pallet-perception
# 从 Releases 下载 best.pt 放到 weights/，然后构建并启动
cd ros2_ws && colcon build --symlink-install && source install/setup.bash
ros2 launch camera_driver_py pallet_camera_only.launch.py
```

权重文件单独维护在 GitHub Releases，不提交进 Git 历史。

## 许可证

[MIT](LICENSE)
