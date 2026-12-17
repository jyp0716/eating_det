# 评测结果

这里只保留小型 JSON 和日志，模型、特征和视频不提交。

- `base_epochs/`：base e60/e100/e120 与 so400m e60 的帧级评测、阈值 sweep、训练日志
  - `siglip2_tcn_base384_e60/e100/e120/eval_ap_test.json`：default/sensitive 帧 AP、AUC、有效帧 AP
  - `sweep_test_default.json` / `sweep_test_sensitive.json`：按阈值列出召回、误报/h、p90、覆盖率
  - `train.log`：每个 epoch 的 loss 和验证帧 AP
- `rk_base_export/`：base-384 e120 的 RKNN 10 帧夹具评测报告与转换报告
- `rk400m_export/`：so400m 的 ONNX/RKNN 校验、板端评测报告和示例序列参考

更详细的表格和结论见 [docs/EXPERIMENTS_BASE.md](../docs/EXPERIMENTS_BASE.md) 与 [docs/EXPERIMENTS_400M.md](../docs/EXPERIMENTS_400M.md)。
