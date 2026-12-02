# 仓库速览

本项目是「基于 YOLO 的工地安全生产智能监控系统」的教学 / 原型仓库。系统输出统一表述为「疑似违规」，不构成对现场安全违规的最终认定，误报、漏报与摄像头偏差都需要人工复核。

## 目录职责

| 目录 / 文件 | 用途 |
|---|---|
| `main.py` | 命令行入口 |
| `core/` | 配置与数据结构（`config.py`、`schemas.py`） |
| `configs/default.yaml` | 运行参数，如 `model.camera_imgsz: 640`、`model.inference_imgsz: 960` |
| `scripts/` | 数据下载、格式转换、校验、训练、评估、推理、报告等脚本 |
| `services/` | 业务服务层：推理、摄像头、安全判定、数据集、报告、数据库、Agent / LLM |
| `web/app.py` | Streamlit 页面入口 |
| `tests/` | 测试用例 |
| `test_images/` | 示例图片 |
| `datasets/` | 数据集与转换产物，`datasets/raw` 保留原始文件 |
| `runs/` | 运行产物，摄像头事件画面落在 `runs/camera_events` |

## 两个使用入口

- **图片检测**：单张图片推理，使用 `model.inference_imgsz`。
- **摄像头监控**：浏览器 WebRTC 实时检测，按连续帧规则写入历史事件，并保存触发帧。

## 备忘

- 用 `localhost` 访问时浏览器可直接授权摄像头；从其他机器访问需通过 HTTPS，否则摄像头通常会被禁用。
- 训练默认离线稳态配置（本地权重、`amp=false`、`plots=false`、`workers=0`），避免断网触发下载与 Windows 多进程冲突。
