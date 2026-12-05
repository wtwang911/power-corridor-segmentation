# WHU 短程训练诊断

```json
{
  "status": "completed",
  "epochs_completed": 5,
  "optimizer_steps": 500,
  "best": {
    "epoch": 3,
    "electric_IoU": 0.21839706121239238,
    "loss": 0.621100735597272
  },
  "elapsed_seconds": 142.40909771400004,
  "raw_and_upstream_unchanged": true,
  "best_checkpoint_repeat_validation": "passed",
  "warning": "Single held-out scene, mixed Electric label; not SCI benchmark evidence"
}
```

每轮结果见metrics.csv和history.jsonl。训练采用混合中心采样，验证保留1116全文件的真实类别分布，两者loss绝对值不能直接解释为泛化差距。此结果不是SCI论文对比成绩。
