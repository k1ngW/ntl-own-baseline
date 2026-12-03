# 自建基线：name-that-llm（char TF-IDF + 逻辑回归）

> 目的：不是刷分，是走通一次**从数据到提交**的完整闭环。代码不依赖任何外部模型权重，纯 sklearn。

## 1. 问题

18 个前沿 LLM 写的段落，判断每段出自哪个模型。指标 **balanced accuracy**（每类召回平均）。

数据：train 2699 条 / 150 个 prompt / 18 类；test 只给 id + text。

## 2. 方法

text -> char_wb 3-5 gram TF-IDF (66,363 维) -> 逻辑回归(multinomial, C=2) -> 分组 CV(GroupKFold on prompt_id) -> 全量 fit -> 测试集概率 -> [可选] 文本聚类分组 + 组内匈牙利分配 -> submission.parquet（带 4 条 assert）

## 3. 结果（2026-12-03，Kaggle CPU，约 90 秒）

> **工具自测**：`kit` 五个块的断言全部通过，记录见 [results/kit-selftest-2026-12-03.md](results/kit-selftest-2026-12-03.md)。

| 指标 | 值 |
|---|---|
| 分组 CV balanced accuracy（OOF） | **0.2993** |
| 5 折范围 | 0.2870 – 0.3111（sd 0.0082） |
| 特征维度 | 66,363 |
| 随机基线 | 0.0556（1/18） |

**结论：字符 TF-IDF 只有 0.30，公开方案能到 0.73。**

差异的来源不是"模型更花哨"，而是**换证据源**：用各生成器自己的似然给文本打分（生成器指纹），而不是看文风。

这条结论比分数本身值钱：**它用一次 90 秒的实验量化了"换证据源"的收益空间（0.30 → 0.73）。**

## 4. 代码结构

| 函数 | 职责 | 关键设计 |
|---|---|---|
| find_data_dir | 数据定位 | glob 四级回退，兼容扁平/嵌套挂载 |
| build_features | 特征 | char_wb, min_df=2, sublinear_tf |
| grouped_cv | 验证 | GroupKFold(prompt_id)，逐折打印 BA |
| infer_groups | 测试集结构 | 测试无 prompt_id，用 char 4-5 gram + KMeans 反推 |
| balanced_assign | 结构约束 | 组内匈牙利分配（每组理论上每个模型一条） |
| run | 编排 + 校验 | 4 条 assert：行数 / id 唯一 / 标签合法 / 无空值 |

## 5. 从比赛带回来的三条工程教训（已落到代码里）

1. **路径不能写死** —— 本赛有人因扁平挂载静默丢成员，掉 0.007。
2. **验证必须按组切** —— 同一 prompt 的 18 条高度同源，随机 K 折会严重高估。
3. **提交前必须断言** —— 宁可报错，不要静默交一个格式错误但看起来正常的文件。

## 6. 结构发现

- 训练集 150 个 prompt，其中 **149 个恰含 18 条，且每个模型各一条**（prompt×model = 2699，无重复）
- 即：每个 prompt 内的 18 段文字是 18 个模型的**一个排列** -> 组内可做**分配问题**（匈牙利）
- 但 **id 是 12 位乱序哈希**，按 id 排序后 prompt 块数是 2680（不是 150）
  -> 测试集的 prompt 分组**不在 id 里**，只能靠文本相似度聚类反推

## 7. 已知缺陷（下一步）

| 缺陷 | 影响 | 计划 |
|---|---|---|
| 预览测试只有 3 行，k=1，分配退化 | 预览里验证不了结构约束的增益 | 等真实 rerun |
| 只有风格特征，没有生成器似然 | CV 天花板 0.30 | 加开源小模型算 logprob 作为特征 |
| 没做概率融合 | — | 似然特征概率与风格概率加权融合 |

## 8. 复跑

Kaggle kernel：`weywuy/own-lr102`（CPU，enable_gpu=False）
本地构建：`python own/build_notebook.py`