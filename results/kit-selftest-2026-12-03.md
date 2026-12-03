# kit 自测通过记录

运行环境：Kaggle CPU kernel `weywuy/kit-selftest`（无外网、无外部权重）
运行时间：2026-12-03

```
[io] ok
[cv] random=0.513 grouped=0.421 (random 应显著更高=泄漏)
[cv] ok
[structure] acc argmax=1.000 constrained=1.000
[structure] ok
[twoway] train fit acc=1.000
[twoway] ok
[blend] good=0.974 weak=0.483 blend=0.981
[blend] ok
ALL KIT SELFTESTS PASSED
```

## 每个断言在验什么

| 块 | 断言 | 说明 |
|---|---|---|
| io | 非法标签必须抛错 | 提交前四道闸不能形同虚设 |
| cv | 随机折比分组折高出 ≥0.05 | 证明分组折真的挡住了同源泄漏（0.513 vs 0.421） |
| structure | 组内约束后准确率不下降 | 分配问题在组内可识别时能纠错 |
| twoway | 训练集可拟合 | 双向效应 + 收缩协方差无形状错误 |
| blend | 融合不劣于单成员 | 概率级融合的下界保证 |

## 迭代记录（三次失败的原因，值得留档）

| 次数 | 失败原因 | 教训 |
|---|---|---|
| v1 | `%%writefile kit/__init__.py` 报目录不存在 | 写文件前必须先建目录 |
| v2 | 合成数据太容易，随机折与分组折都是 1.000 | 测试数据必须让「被测性质」可观测 |
| v3-v5 | 组内类别随机 → 记住组也没用，泄漏只有 0.016 | **泄漏来自「组内类别平衡 + 类别均值吸收组偏移」，不是数据重复** |
| v6 | 通过 | — |