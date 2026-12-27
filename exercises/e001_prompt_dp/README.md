# E001-T2 练习：prompt_dp 组后验独立复写

- 目标：按 P03 的 L3 验收，独立复写 E001 指出的核心组件，并用合成数据单测对齐参考实现。
- 参考源码（只读学习）：\`name-that-llm/ref/unpacked/0814-four-wcal-glm060/prompt_dp.py\`。
- 算法来源与署名：公开 notebook \`posuto/ntllm-0814-verified775-four-wcal-glm060\` 的后验模块；本目录代码是根据数学定义独立复写，测试中仅导入参考模块做数值对照，未复制其实现代码。

## 实现内容

- \`distinct_marginals(unary, terminal=None)\`：用字典 + bitmask 的子集 DP 计算 n 行到 C 个标签的单射分配的逐行边缘概率；支持与参考接口一致的终态集合调整 \`terminal(used)\`。
- \`gaussian_log_marginals(U, centers, lam, temperature=1.0)\`：复写共享高斯 prompt 效应积分后的边缘对数概率（用于与参考对齐）。

## 运行测试

\`\`\`powershell
cd D:\deepseek-harness\workspaces\kaggle-featured\name-that-llm\own\exercises\e001_prompt_dp
D:\anaconda3\python.exe -m unittest -v test_prompt_dp_reimpl
\`\`\`

结果（2026-12-27）：5 个测试全部通过，覆盖：

- 与暴力枚举（n=2..4）对齐（含/不含 terminal）
- 与参考 prompt_dp 数值对齐（n=4..6，C=6..9；含/不含 terminal）
- gaussian_log_marginals 与参考对齐
- 行和=1、总质量=n
- 非法输入（n>C、NaN、温度<=0）抛 ValueError

## 范围与局限

- 只做小规模合成阵列，没有用任何比赛数据，没有本地重计算。
- 字典 DP 侧重可读性，未针对 C=18 的生产规模优化；真实管线仍以参考实现/云端为准。
- 这是学习复写，不是竞赛增量；不能当作 LB 提升证据。
