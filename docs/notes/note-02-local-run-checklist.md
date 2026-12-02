# 本地运行检查清单

> 解释器路径以本机为准，下例使用项目约定环境。命令按顺序执行，每步确认产出再进入下一步。

## 1. 依赖

```powershell
python.exe -m pip install -r requirements.txt
```

## 2. 数据

```powershell
python.exe scripts\download_datasets.py --dataset construction_ppe
python.exe scripts\convert_dataset.py
python.exe scripts\validate_dataset.py
```

- 下载失败时脚本会保留可复现的下载 URL、错误日志与检查清单，**不会删除 `datasets/raw` 中的原始文件**。
- 需要补充安全帽 / 未戴安全帽样本时，先把样本分别放入 `datasets/raw/voxel51_hardhat`、`datasets/raw/shwd`，再运行 `scripts\prepare_augmented_dataset.py`。

## 3. 训练

先用冒烟测试确认链路能跑通：

```powershell
python.exe scripts\train_model.py --smoke-test --confirm
```

确认数据、模型、epochs、device 后，再启动正式训练：

```powershell
python.exe scripts\train_model.py --epochs 100 --device 0 --confirm
```

脚本默认不会替使用者启动正式训练。

## 4. 页面

```powershell
python.exe -m streamlit run web\app.py
```

- 图片检测与摄像头监控两个入口都在该页面。
- 摄像头仅在 `localhost` 或 HTTPS 下可用。

## 5. 收尾检查

- [ ] `configs/default.yaml` 中的 `model.inference_imgsz` / `model.camera_imgsz` 符合当前场景
- [ ] `runs/` 与 `datasets/processed*` 未被误提交（见 `.gitignore`）
- [ ] 训练 / 推理产生的权重与日志已记录在提交说明或报告里
