# kit —— 从比赛里带回来的可复用块

每个块的 docstring 固定回答三件事：**解决什么问题 / 什么假设 / 怎么验证它生效**。
入库标准：必须在本赛真实数据或自测上跑过一次。

| 块 | 解决什么 | 来自哪次教训 |
|---|---|---|
| `io` | 挂载路径不写死；提交前四道闸 | 扁平挂载静默丢成员（−0.007）；提交格式错误（400） |
| `cv` | 分组交叉验证 | 随机 K 折把同源信息漏进验证集，CV 严重高估 |
| `structure` | 测试集成组时用组内一对一分组约束 | 每个 prompt 恰含每个模型一条 → 分配问题 |
| `twoway` | 类别 + 组的双向效应，降维前先扣组均值 | 干扰方向占满主成分 |
| `blend` | 概率级融合（不是标签级） | 标签级投票丢置信度 |

## 用法

```python
from kit import io, cv, structure, twoway, blend

train, test = io.load_pair()                       # 自动找挂载目录
oof, classes, folds, ba = cv.cv_predict(make_model, X, y, groups=g)   # 分组验证
pred = structure.balanced_assign(proba, groups)    # 组内约束
```

## 自测

```bash
python -m kit.selftest
```

**自测用合成数据，不需要比赛数据**；五个块各有一条断言。
