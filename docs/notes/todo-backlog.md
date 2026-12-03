# TODO 清单

> 收敛代码中的 `TODO` 标记，便于检索与排期。新增 TODO 请同时更新本文件。

| 位置 | 内容 | 类型 | 优先级 |
|---|---|---|---|
| `core/config.py` | 支持从环境变量覆盖 `camera_imgsz` | 可配置性 | P2 |
| `services/inference_service.py` | 批量推理复用 session，避免重复加载权重 | 性能 | P1 |
| `scripts/train_model.py` | 训练前校验 `data.yaml` 类别顺序与转换产物一致 | 数据正确性 | P1 |
| `web/app.py` | 摄像头断流后自动重连并提示 | 体验 | P2 |

## 约定

- 格式：`# TODO(scope): 说明`，`scope` 取 `camera` / `perf` / `dataset` / `ui` 等。
- 每条 TODO 必须能在本文件中找到对应行。
- TODO 不等于未完成需求，只是候选优化点。
