# Anatomy of a Public Frontier in Kaggle "Name That LLM": How Public Solutions Climbed from 0.724 to 0.792

**Author:** weywuy (吴宜伟) · 2026-12-26 · Study note for the Kaggle Code Competition *name-that-llm*.

**Kaggle notebook (runnable):** https://www.kaggle.com/code/weywuy/ntl-frontier-anatomy

---

## 0. Reading room

**This note studies the public solutions; it does not submit.**
Useful companions, in the order I would read them:

| What | Link |
|---|---|
| Competition & rules | https://www.kaggle.com/competitions/name-that-llm |
| Official starter | https://www.kaggle.com/code/martynaplomecka/starter-notebook-for-name-that-llm-competition |
| 0.754 fingerprint write-up | https://www.kaggle.com/code/areebbb/0-754-every-model-leaves-a-fingerprint |
| The honest "what failed" notebook | https://www.kaggle.com/code/alexchilton/name-that-llm-0-702-all-public-what-failed |
| Deep forensic EDA (18 voices) | https://www.kaggle.com/code/evgendvorkin/name-that-llm-deep-forensic-eda-with-analogie |
| 0.757 Flash Morphology Gate | https://www.kaggle.com/code/maratsaratov/0-756-line-qwen3-8-27b-flash-morphology-gate |
| 0.773 Four Readers Exact Lab | https://www.kaggle.com/code/gatewood/how-to-hit-0-773-ntl-four-readers-exact-lab |
| 0.776 Bi-Cluster + Gemma 4 + Kimi | https://www.kaggle.com/code/lightningv08/0-776-bi-cluster-gemma-4-qwen3-8-27b-kimi |
| 0.792 five readers pair-safe | https://www.kaggle.com/code/posuto/ntllm-0792-verified775-pair-five-w4eq-sol |
| Rules clarification thread | https://www.kaggle.com/competitions/name-that-llm/discussion/752084 |
| Disk I/O variance thread | https://www.kaggle.com/competitions/name-that-llm/discussion/771189 |
| Our own ledger & code | https://github.com/k1ngW/ntl-own-baseline |

Everything this notebook reads is **public**: the competition training file only.

## 0.1 TL;DR

- **29 public entries** move the public LB from 0.724 to 0.792.
- **9 of the 28 steps are ≥0.003**; the noise floor of a rerun is ±0.002 (author-reported,
  and consistent with our own 23-attempt ledger).
- **The three levers that produce ≥0.003**: a new evidence channel; removing a confound by pairing /
  differencing / within-family comparison; a gate that only fires on one named subpopulation.
- **A new public scheme is a distribution, not a point**: in our ledger of 23 attempts,
  14 reproduced within 0.004, 5 failed outright, and 3 were silently degraded by 0.022–0.066.
- The 90-second stylometry baseline is reproduced in this notebook at **0.2993** (grouped CV),
  with a prompt-bootstrap sd of **0.0072**.

## Abstract

We dissect 29 public frontier increments (0.724 → 0.792, Balanced Accuracy) of the Kaggle competition
*Name That LLM*, where a 40–250 word passage must be attributed to one of 18 frontier LLMs.
Our question is not "what is the best score", but **why each increment worked**:
which evidence channel was added, which confound was removed, which constraint or gate was tightened,
and which hyper-parameter was merely re-tuned.

We reconstruct every increment from the public write-ups of its author, put it into a single
"evidence-stack" frame, and confront it with a replication ledger from our own runs
(87 logged submissions; 23 attempts at ≥0.74).
The pattern that emerges is consistent:

1. **The single largest lever is the evidence source, not the learner.** Surface stylometry saturates
   at ~0.30; a generator-likelihood reader jumps to ~0.73; a panel of small open-weights readers
   around five families reaches ~0.79.
2. **De-confounding (pair by prompt, tag by class, compare within a family) is the second lever**,
   worth about +0.003 each time it is injected.
3. **Above ~0.75, progress comes from conditional gates**: a dedicated decision rule for one
   expensive, ambiguous subpopulation (one family, one close call, one Flash pair), applied only there.
4. **The noise floor is ±0.002**, and every heavy step is now paid for in run-time: in our ledger of
   23 attempts at ≥0.74, **5 failed outright**, **3 were silently degraded by 0.022–0.066** (checkpoint
   fallbacks inside heavily instrumented notebooks), and the other 14 reproduced their claim within 0.004.

We close with a protocol for a "public-frontier chaser": how to fork, validate, measure,
trace failures, and choose the two final submissions — and with the negative results that did *not* work.

---


### Contributions

1. **A 29-entry timeline** of the public frontier with step sizes; only **9 of the 28 steps** clear the
   author-reported ±0.002 re-run noise band.
2. **A six-knob frame** — evidence channel, feature granularity, constraint, de-confounding,
   integration policy, information propagation — in which every step is described the same way.
3. **A 23-attempt replication ledger** (forks run and scored by us) and a failure taxonomy:
   timeout, runtime error, silent degradation, over-claim.
4. **A reproducible stylometry baseline (0.2993)** and a **prompt-bootstrap estimate of evaluation
   noise (sd 0.0072)**, both computed inside this notebook.
5. **An operational protocol** for a public-frontier chaser, including the final-submission buffer.

---

## 中文摘要（给中文读者）

本文拆解 Kaggle *name-that-llm* 公开区从 0.724 到 0.792 的 28 步演进。核心结论：

1. **证据源决定天花板**：字符 n-gram 表面特征上限约 0.30；换成生成器自己的似然约 0.73；
   再换成"多个家族的小读器 + 约束/门"约 0.79。
2. **去混淆（同 prompt 配对、按类标签读、家族内比较）是第二大杠杆**，每次注入约 +0.003。
3. **0.75 以后涨分主要靠"给最难子群造专用门"**：只对某一族（如 Flash）、某类 close call 生效。
4. **噪声下限 ±0.002**；且重跑代价在上升：我们 ≥0.74 的 22 次复现里，14 次落在 0.004 内，
   5 次彻底失败（3 超时 + 2 报错），3 次被内置检查点"静默降级" 0.022–0.066。

最后给出"公开区追逐者"的操作协议和一类已被证伪的路径。

---

## 1. Task, data and metric

- **Task**: given a prompt and 40–250 word passage, identify which of **18** LLMs authored it.
- **Metric**: *Balanced Accuracy* (mean per-class recall). Every class counts equally.
- **Data**: 2,699 training passages. Each prompt in the training set contains **one answer from each
  of the 18 models** (a balanced 18-way panel). The split used for the public LB is a hidden subset
  of the test set; the final ranking uses another.
- **Format**: Code Competition. Submissions are produced by a Kaggle Notebook, **internet off**,
  **9-hour** scoring window per submission.
- **Why the task is odd**: the two kinds of evidence available are fundamentally different —
  (a) *surface style* (punctuation, casing, tokens an author tends to use) and
  (b) *generator likelihood* (how likely the candidate model itself is to have produced the text).
  The whole public frontier is a story about moving from (a) to (b), and then refining (b).

The dataset structure itself is an input: because each prompt holds all 18 classes, a solved prompt
must be a **permutation** of the 18 labels. That prior is a *constraint channel*, not a model.

### 1.1 Data check (runs in seconds)

```python
import glob
import pandas as pd, numpy as np

paths = sorted(glob.glob('/kaggle/input/**/train.csv', recursive=True))
path = next(p for p in paths if 'name-that-llm' in p)
train = pd.read_csv(path)
print('file:', path)
print('shape:', train.shape, '| columns:', list(train.columns))
print('prompts:', train.prompt_id.nunique(), '| models:', train.model.nunique())
panel = train.groupby('prompt_id')['model'].nunique()
print('distinct models per prompt:', panel.value_counts().to_dict())
print(train.model.value_counts().sort_index().to_string())
train['n_words'] = train.text.str.split().str.len()
print()
print('median words per model:')
print(train.groupby('model')['n_words'].median().sort_values().to_string())
```

**Two structural facts fall out of this cell**: the panel is complete for almost every prompt
(so a prompt-level assignment constraint is available), and class counts are nearly uniform
(so Balanced Accuracy is a fair metric and the 1/18 floor is exactly 0.0556).

### 1.2 Surface style has signal, but how much?

The public frontier is built on *provider likelihood*, not on stylometry. To make that
statement quantitative rather than rhetorical, run the 90-second baseline: char 3–5-gram TF-IDF
plus multinomial logistic regression, with **GroupKFold over prompt** (never a random K-fold:
same-prompt passages are near-duplicates).

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import balanced_accuracy_score

vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=2,
                      max_features=200000, sublinear_tf=True, lowercase=False)
X = vec.fit_transform(train.text.tolist())
y = train.model.values
g = train.prompt_id.values
oof = np.empty(len(y), dtype=object)
for tr, va in GroupKFold(n_splits=5).split(X, y, g):
    clf = LogisticRegression(max_iter=300, C=2.0)
    clf.fit(X[tr], y[tr])
    oof[va] = clf.predict(X[va])
base_ba = balanced_accuracy_score(y, oof)
print('char TF-IDF + LR, grouped CV balanced accuracy = %.4f' % base_ba)
print('vocabulary size:', len(vec.vocabulary_))
```

**This is the "surface evidence" ceiling** (our pipeline reports 0.2993 on the same design).
Compare it with the public frontier: **0.30 → 0.79 is not a better learner, it is a different
evidence source** — ask the *generator* how likely the passage is under each candidate.

### 1.3 How noisy is one evaluation? (bootstrap)

The 150 prompts are the unit of variation. Resampling prompts with replacement from the OOF
predictions shows how large a difference must be before it means anything.

```python
rng = np.random.default_rng(0)
prompts = train.prompt_id.unique()
idx_by_prompt = train.groupby('prompt_id').indices
bas = []
for _ in range(100):
    take = rng.choice(prompts, size=len(prompts), replace=True)
    idx = np.concatenate([idx_by_prompt[q] for q in take])
    bas.append(balanced_accuracy_score(y[idx], oof[idx]))
print('prompt-bootstrap BA: mean %.4f  sd %.4f  min %.4f  max %.4f'
      % (np.mean(bas), np.std(bas), np.min(bas), np.max(bas)))
```

This is the *evaluation* noise on 150 prompts; it is far wider than the **±0.002** rerun
noise of the public leaderboard. Both matter: the former says "don't trust a one-fold
comparison"; the latter says "don't trust a 0.001 leaderboard tick".

---

## 2. A frame: the evidence stack has six knobs

For a passage x and candidate label y, all public top solutions evaluate

    score(y | x) = Σ_k w_k · f_k(x, y)        y ∈ {1..18}
    ŷ = argmax_y score(y|x)

where the aggregate is assembled under one of several *constraints* (global argmax, per-prompt
assignment with exact-one rules, per-family re-ranking, gated re-scoring).
Reading the 29 entries, six knobs recur:

| Knob | What it does | Example |
|---|---|---|
| **C1. Channel** | adds a new, partly-orthogonal evidence source | GLM prefix likelihood → Kimi probe → Qwen3.8-27B reader → Bi-Cluster readers → Flash gate |
| **C2. Feature granularity** | splits one signal into many | PB-115: one GLM likelihood → 115 token-level statistics |
| **C3. Constraints** | restricts the decision space | within-prompt exact-one (n_exact 3→5); group-of-6 joint read |
| **C4. De-confounding** | removes a nuisance factor | pair same-prompt answers; class-tagged LM only on difference features; within-family comparison |
| **C5. Integration policy** | how channels are combined and *when* | queue ramp; family weights; ATLAS pair votes; cross-family pass capped at 1% of predictions; independent-share 70%→60% |
| **C6. Information propagation** | carries one stage's confidence into the next | after Kimi, rebuild the pair margin before the ATLAS decision |

The two big levers are **C1** (a new channel, usually +0.003 to +0.008 at the frontier) and **C4**
(+0.003, the "cleanest" gain because it costs no compute). C5 changes are usually ±0.001–0.002,
i.e. the noise floor.


---

## 3. Timeline of the public frontier (29 entries)

The table below is the public record we reconstructed from author write-ups; dates are the first
public release we could verify. Scores are *public LB* as reported (or measured by us, where noted).

```python
import pandas as pd

rows = [
 ("Dec 11", 0.724, "lumibee",              "PB-115: one GLM likelihood -> 115 token-level features; releases OOF data"),
 ("Dec 12", 0.727, "mathleteutd",          "PB-115 + stronger GLM marginal odds"),
 ("Dec 12", 0.730, "mathleteutd/dennis6886","GLM queue ramp: 3-way likelihood share 0.35 -> 0.45 over the queue"),
 ("Dec 13", 0.733, "sanpier",              "n_exact 3->5; class-tagged LM (Qwen3-4B+LoRA, four GPT sibling labels)"),
 ("Dec 14", 0.735, "romanrozen (IceFire)", "GLM share 0.55; class-LM weight 0.6"),
 ("Dec 14", 0.737, "kozykappa",            "ATLAS family weights: per-family pairwise likelihood, Claude w=0.20"),
 ("Dec 14", 0.737, "kirilltym",            "LoRA + GLM + exact prompt matching"),
 ("Dec 14", 0.738, "kalidenaiarys",        "Kimi + ATLAS paired fusion; adaptive prompts"),
 ("Dec 15", 0.741, "V51 lineage",          "paired-by-prompt calibration: remove the topic confound (+0.003)"),
 ("Dec 15", 0.743, "lightningv08",         "carry the post-Kimi pair margin into the ATLAS decision"),
 ("Dec 15", 0.744, "dennis6886 V42",       "ATLAS pair weight 0.40 -> 0.44 (everything else byte-identical)"),
 ("Dec 17", 0.747, "cosmorin",             "variant between 0.744 and 0.752"),
 ("Dec 17", 0.748, "katsudonchan",         "reproduction of paysis pipeline (measured 0.748; they report gap 0.004)"),
 ("Dec 17", 0.752, "paysis",               "add NF4 Qwen3.8-27B reader (6 datasets) on top of the 0.744 stack"),
 ("Dec 18", 0.754, "areebbb V66",          "Qwen3.8-27B NF4 reader weight 2.00 -> 2.20 (after kozykappa V1)"),
 ("Dec 19", 0.755, "wellkilo",             "cross-family ATLAS: close Claude-GLM and GPT/Kimi/Qwen pairs, <=1% predictions changed"),
 ("Dec 19", 0.756, "lightningv08 V22",     "Qwen3.8-27B + Kimi + ATLAS (cross-family)"),
 ("Dec 20", 0.757, "maratsaratov/gatewood","Flash Morphology Gate: Flash rows paired with TF-IDF neighbour, 2 logistic views"),
 ("Dec 21", 0.758, "lightningv08",         "Kimi coefficient 0.08 in vote and reconstructed margin; Flash thresholds 0.40 / 0.95"),
 ("Dec 22", 0.764, "omerfarukmerey",       "Bi-Cluster readers (Phi-4 + Qwen3-14B) read up to 6 answers of one prompt; independent share 70%"),
 ("Dec 22", 0.766, "lightningv08",         "independent-ensemble share 70% -> 60%"),
 ("Dec 23", 0.767, "youdai0429/rahulkrttty","verified public lab: same configuration"),
 ("Dec 23", 0.768, "gatewood",             "Share Exact Lab: share 0.7 -> 0.6 and Flash thresholds back to 0.40 / 0.95"),
 ("Dec 23", 0.769, "zhk567/omerfarukmerey","three Bi-Cluster readers + Mistral-Small NF4"),
 ("Dec 24", 0.770, "artkoo",               "Bi-Cluster readers, groups of six"),
 ("Dec 25", 0.773, "gatewood/omerfarukmerey","four Bi-Cluster readers + Gemma-4 31B NF4"),
 ("Dec 25", 0.775, "siemmebrahtu/yummyummy","Roman within-family assignment; equal Phi-4 / Qwen3-14B split"),
 ("Dec 26", 0.776, "lightningv08",         "four Bi-Cluster readers (Phi-4, Qwen3-14B, Mistral, Gemma-4 31B)"),
 ("Dec 26", 0.792, "posuto (verified) -> rahulkrttty fork", "five readers (+OLMo-32B), Qwen3-14B pair reader, Sol/Luna review"),
]
df = pd.DataFrame(rows, columns=["date", "public_LB", "author", "increment"])
print(df.to_string(index=False))
```

**How to read the table.** Between 0.724 and 0.744 (the "classical" period) there are 11 steps in
5 days; between 0.752 and 0.792 there are 16 entries in 9 days. The step size is
1.5–8× the noise floor only in a few places (0.724→0.730, 0.744→0.752, 0.758→0.764, 0.776→0.792);
the rest are 0.001-level ticks that are individually indistinguishable from noise.

---

## 4. Dissection, generation by generation

### 4.1 0.724 → 0.730: split one likelihood into 115 features, then schedule the evidence

**Idea.** A GLM-likelihood feature is not a scalar; it is a sequence of per-token log-probabilities.
Cut it into 115 statistics (token-level aggregates, prefix-conditioned odds, rank/quantile summaries).

**Mechanism.** With one likelihood per label the downstream classifier sees 18 numbers and can only
*rescale* them. With 115 per label it sees 18×115 numbers and can learn where the signal lives
(e.g. the first 20 tokens, the punctuation-heavy tail, rare-token thresholds). The data for this
was released with the notebook; the rest of the stack is a standard blend.

**Next step.** Once you have 115 dimensions, weighting them globally is suboptimal: the later part
of a queue is harder. The 0.730 "queue ramp" **schedules** the GLM share: 0.35 at the start,
0.45 at the tail (later replaced by fixed 0.55 once the downstream reader took over).

**Why it works.** C2 (granularity) buys the first +0.003; C5 (a schedule instead of a constant)
buys another +0.003 because the difficulty of the prompt is not stationary.

**Cost.** None beyond compute: the 115-d features come from the same forward pass.


### 4.2 0.733: a specialist reader for the hardest panel

**Idea.** After 0.730 the whole *company* (lab) is usually right; what remains wrong is
**siblings inside a family** (e.g. the four GPT variants). Build a reader only for that subproblem.

**Mechanism.** A Qwen3-4B + LoRA model is prompted four times, once per candidate sibling label
(Model: <class>), and the *differences* between the four readings become 54 features used to
re-rank only those four labels. Training pairs are built from prompts where all four siblings
answered the same prompt (so the tag cannot encode topic or source).
Second change in the same generation: the exact-one constraint inside a prompt was raised from 3 to 5.

**Why it works.** C4 (de-confounding) again: using only *differences* removes the level of the
likelihood (which is confounded with length/topic), leaving the *fingerprint*. And C4 is applied
on the *subpopulation that is actually wrong*.

**Cost.** One small model; +0.003.

**Later evidence.** Pushing the class-LM weight from 0.6 to 0.7 *lost* 0.002 (0.735→0.733), and
raising n_exact to 7 later was reverted: the subproblem is narrow — widen it at your peril.

### 4.3 0.737 → 0.738: family weights and paired fusion

**Idea.** Different families have different separability. Weight the likelihood-based evidence by
*family*, and decide the remaining close calls by **pairwise** likelihood comparison rather than by
absolute likelihood.

**Mechanism.** ATLAS is a paired-review stage: for each close call (top-1 vs top-2 logit gap < a
threshold) a pair-wise statistic is computed from out-of-fold likelihoods,
stat = sqrt(n) × (LL_b − LL_a), normalised per pair (centre and slope), and the pair's vote can flip
the current top-1. Kimi is a further reader; its paired decision is fused in the same way.

**Why it works.** C1 (new channel: Kimi) + C4 (pairwise comparison removes per-prompt difficulty,
since both candidates are scored on the same text) + C5 (family-specific weights).

**Cost.** Out-of-fold likelihood tables (publicly shared), no new forward passes at inference.

### 4.4 0.741 → 0.744: de-confounding by prompt, information propagation, and a 0.04-weight tweak

**Idea.** *Pair the training examples by prompt before fitting the pairwise rule*, so that the
topic's common effect on both candidates is subtracted.

**Mechanism.** For pair (a,b) the statistic is centred by the *within-prompt* mean of
(LL_b − LL_a) over the OOF sample; this is a one-dimensional discriminant from matched pairs.
Then, in 0.743, the *post-Kimi* margin is carried into the ATLAS decision, so evidence from a
previous stage is not thrown away. Finally 0.744 changes **one constant**: ATLAS pair weight
0.40 → 0.44.

**Why it works.** The 0.741 step is C4 again (+0.003). The 0.743 step is C6 (propagation).
The 0.744 step is C5 at the noise floor: the author of the 0.744 notebook reports
reruns of identical code differing by up to 0.002, and a 0.001 move is not provable.

**Why the 0.44 tweak is still informative.** It only applies where (i) the gap is < 1.75 and
(ii) it is not a GLM / GPT / Kimi family (those already have a dedicated stage).
So "tuning" here means "trust the pairwise evidence slightly more on the panel where nobody was
in charge" — a local statement, not a global hyper-parameter.

### 4.5 0.752 → 0.754: add an NF4 Qwen3.8-27B reader, then tune *its* weight

**Idea.** A dedicated 27B reader, quantised to NF4, on top of the 0.744 stack.

**Mechanism.** paysis's 0.752 pipeline adds the reader (6 public datasets); areebbb's 0.754 moves the
reader's weight 2.00 → 2.20 (following kozykappa). Everything else identical.
A reproduction by katsudonchan of that same pipeline measured 0.748 (−0.004 vs. the original).

**Why it works.** New channel again (+0.004 to +0.008), then a +0.002 re-weighting of the new
channel, i.e. the channel was under-weighted at first (a general rule which we see again at 0.764→0.766).

**Cost.** 27B reader + large shards; first appearance of the "9-hour, disk-bound" regime.

### 4.6 0.755 → 0.756: cross-family ATLAS, with a budget cap

**Idea.** The ATLAS pair review had been **within-family** (siblings compare to siblings); extend it
to *cross-family* pairs among Claude/GLM and GPT/Kimi/Qwen, but cap its influence.

**Mechanism.** One extra ATLAS pass; score gap < 0.80, weight 0.30, 64k token positions;
**at most 1% of predictions may change**. The cap is the interesting design: it allows a global
improvement while guaranteeing that the 99% of predictions that are already right cannot be harmed.

**Why it works.** A new *comparison type* on the close-call set (C1/C4). The 1% cap converts a
noisy global change into a high-confidence local one.

**Counter-evidence.** An earlier attempt (0.737) to extend ATLAS to Claude+Gemini+GPT families that
were *already* separable lost 0.006. So "expand the mechanism" is not monotone: it pays only where
the mechanism's assumption holds (ambiguous pairs inside a confusable neighbourhood).


### 4.7 0.757 → 0.758: a family gate — Flash Morphology Gate

**Idea.** The "Flash" (gemini-3.7/3.8-flash) predictions were the residual error. Instead of a new
global reader, build a **gate that only fires when the current top-1 is a Flash model**.

**Mechanism (as published).**
- rows predicted as gemini-3.7-flash or gemini-3.8-flash are paired with their same-prompt
  **TF-IDF nearest neighbour** (one partner);
- the pair is rescored by **two fixed logistic views**: masked-word features and a
  morphology view (case, line breaks, digits);
- **at most one member of the pair can move** (the gate can only exchange the two candidates).

Later iterations pass the Kimi coefficient 0.08 into the vote *and* into the reconstructed pair
margin, and use Flash thresholds 0.40 / 0.95.

**Why it works.** C1 on a tiny, well-defined subset + the "at most one moves" constraint = the
error can only be fixed, not created. It is the smallest possible model (a logistic regression)
doing the most local job.

**Cost.** Nearly free (no new big model); only careful bookkeeping.

### 4.8 0.764 → 0.766: Bi-Cluster readers, then re-balance the blend

**Idea.** Instead of scoring each answer independently, let a reader see **up to six answers of the
same prompt together**, and read them as a *cluster* (bi-directional attention within the cluster).
Use two small readers (Phi-4 and Qwen3-14B) with published weights.

**Mechanism.** The generated passages of one prompt are concatenated, with tokenised
header/separator tokens between them; attention is bidirectional inside the cluster (no causal mask);
a per-passage prediction comes from the end-of-sequence state and the mean state, passed through two
linear heads; clusters are packed with a block-diagonal mask. This gives an *independent* ensemble.
The blend rebalances: the independent share is moved from **70% to 60%**.

**Why it works.** New channel (a *joint* view over the candidates — it sees the contrast, not the
single text) + C5: a new channel enters under-weighted, the +0.002 comes from fixing the share.

**Cost.** Two extra models; still fits the 9 hours at 0.764, but the margin shrinks.

### 4.9 0.767 → 0.776: scale the reader panel, balance the split

| step | panel | change |
|---|---|---|
| 0.767 | 2 readers | verified public lab |
| 0.769 | 3 readers + Mistral-Small NF4 | third channel |
| 0.773 | 4 readers + Gemma-4 31B NF4 | fourth channel (31B!) |
| 0.775 | 4 readers | Roman within-family assignment; Phi-4 / Qwen3-14B split made equal |
| 0.776 | 4 readers | same config, published measured |
| 0.792 | 5 readers (+OLMo-32B) | + Qwen3-14B pair reader + Sol/Luna review |

**Idea.** The panel is now an ensemble of *readers* (small open-weight LLMs with published LoRA
heads), not a single likelihood. Each new family adds a partially independent view.
The "pair reader" (Qwen3-14B) is a *judge* over candidate pairs; "Sol/Luna review" is a final
review for the two ambiguous GPT siblings.

**Why it works.** Diminishing but positive: +0.002 per reader when the panel is small, +0.001 as it
grows. The balancing steps (even splits, within-family assignment) are again C5.

**Cost.** The score 0.776 is reached by 4 readers + Mistral + Gemma + 27B; the 0.792 has five
readers plus two extra review stages. The wall-clock and I/O budget are now the binding constraint:
community reports show the same code going from 21 min to 1 h 25 min when disk throughput drops
from 264 MB/s to 20 MB/s.

---

## 5. Our replication ledger: what survives a 9-hour rerun

We did not stop at reading: every public generation we could fork was run by **us** (fork →
fix paths → push → run → submit), and the outcome recorded. The table below is the ledger for our
attempts at ≥0.74 (22 listed here; C94 was still pending when this note was written).

```python
import pandas as pd

ledger = [
 ("C73", 0.743, 0.743, "ok"),
 ("C74", 0.744, 0.744, "ok"),
 ("C75", 0.752, None,  "timeout"),
 ("C76", 0.748, 0.752, "ok (+0.004)"),
 ("C77", 0.747, 0.747, "ok"),
 ("C78", 0.754, 0.754, "ok"),
 ("C79", 0.754, None,  "timeout"),
 ("C80", 0.755, 0.755, "ok"),
 ("C81", 0.755, 0.756, "ok (+0.001)"),
 ("C82", 0.756, None,  "timeout"),
 ("C83", 0.757, 0.757, "ok"),
 ("C84", 0.758, None,  "runtime error"),
 ("C85", 0.758, 0.692, "degraded (fallback)"),
 ("C86", 0.758, 0.733, "degraded"),
 ("C87", 0.766, 0.766, "ok"),
 ("C88", 0.767, 0.767, "ok"),
 ("C89", 0.767, 0.767, "ok"),
 ("C90", 0.768, 0.746, "degraded"),
 ("C91", 0.769, 0.768, "ok (-0.001)"),
 ("C92", 0.773, None,  "runtime error"),
 ("C93", 0.773, 0.774, "ok (+0.001)"),
 ("C95", 0.776, 0.775, "ok (-0.001)"),
]
df = pd.DataFrame(ledger, columns=["run", "claimed", "measured", "outcome"])
print(df.to_string(index=False))

ok = sum(1 for r in ledger if r[3].startswith("ok"))
timeouts = sum(1 for *_, o in ledger if o == "timeout")
errors = sum(1 for *_, o in ledger if o == "runtime error")
deg = sum(1 for *_, o in ledger if o.startswith("degraded"))
print(f"\nok={ok}  timeout={timeouts}  error={errors}  degraded={deg}  (of {len(ledger)})")
```

**Reading the ledger.**
- Of the 17 attempts with a measured score, **14 land within 0.004** of the claim (mostly within 0.001).
- **5 hard failures** (3 × "exceeded the allowed runtime", 2 × unhandled runtime error).
- **3 silent degradations** of **−0.022 to −0.066** — the notebook inside *has a checkpoint fallback*,
  so a timeout does not fail: it returns the last completed stage. Wellkilo's 0.758 notebook ships a
  last-good.parquet mechanism; under the scoring environment it returned 0.692.
- **Lesson**: at the frontier, a fork is a *distribution* over outcomes, not a point.

### 5.1 The failure taxonomy

| Failure | Frequency (our ledger) | Root cause | Detection |
|---|---|---|---|
| timeout | 3 / 22 | 9-h limit; disk I/O variance (264→20 MB/s, 21 min → 1 h 25 min) | "exceeded the allowed runtime" on the submission page |
| runtime error | 2 / 22 | hard-coded mount paths (/kaggle/input/datasets/owner/slug vs /kaggle/input/slug); missing dataset | kernel log: StopIteration / FileNotFoundError |
| silent degradation | 3 / 22 | checkpoint fallback returns an intermediate stage | score drops by 0.02–0.07 with a normal COMPLETE status |
| over-claim | frequent | title carries the previous generation's score | compare title vs body markdown; compare with your own measured value |

### 5.2 One more data point about noise

Author-reported repeat runs:
- areebbb V32: 0.729, 0.728, 0.729, 0.729 (four replays);
- the 0.744 author: repeated runs of the same code differ by up to 0.002;
- katsudonchan's reproduction of paysis' 0.752 measured 0.748 (−0.004).

So a single 0.001 change is not evidence. Our own rule: only **a new channel** (+0.003 or more) or a
**reproduced** gain is accepted.

### 5.3 The frontier, plotted: which steps clear the noise band?

```python
import matplotlib.pyplot as plt

steps = [
 ("Dec 11", 0.724, "lumibee"), ("Dec 12", 0.727, "mathleteutd"), ("Dec 12", 0.730, "dennis6886"),
 ("Dec 13", 0.733, "sanpier"), ("Dec 14", 0.735, "romanrozen"), ("Dec 14", 0.737, "kozykappa"),
 ("Dec 14", 0.737, "kirilltym"), ("Dec 14", 0.738, "kalidenaiarys"), ("Dec 15", 0.741, "V51 lineage"),
 ("Dec 15", 0.743, "lightningv08"), ("Dec 15", 0.744, "dennis6886 V42"), ("Dec 17", 0.747, "cosmorin"),
 ("Dec 17", 0.748, "katsudonchan"), ("Dec 17", 0.752, "paysis"), ("Dec 18", 0.754, "areebbb V66"),
 ("Dec 19", 0.755, "wellkilo"), ("Dec 19", 0.756, "lightningv08 V22"), ("Dec 20", 0.757, "maratsaratov"),
 ("Dec 21", 0.758, "lightningv08"), ("Dec 22", 0.764, "omerfarukmerey"), ("Dec 22", 0.766, "lightningv08"),
 ("Dec 23", 0.767, "youdai0429"), ("Dec 23", 0.768, "gatewood"), ("Dec 23", 0.769, "zhk567"),
 ("Dec 24", 0.770, "artkoo"), ("Dec 25", 0.773, "gatewood"), ("Dec 25", 0.775, "siemmebrahtu"),
 ("Dec 26", 0.776, "lightningv08"), ("Dec 26", 0.792, "posuto"),
]
s = pd.Series([x[1] for x in steps])
d = s.diff()
tbl = pd.DataFrame({"date": [x[0] for x in steps], "score": s.values,
                    "delta": d.round(3).values, "author": [x[2] for x in steps]})
print(tbl.to_string(index=False))
print('steps >= +0.003:', int((d >= 0.003).sum()), 'of', int(d.notna().sum()))
fig, ax = plt.subplots(figsize=(11, 3.4))
ax.plot(range(1, len(s) + 1), s.values, marker='o', lw=1.5)
ax.axhspan(s.iloc[-1] - 0.002, s.iloc[-1] + 0.002, color='gray', alpha=0.18,
           label='+/-0.002 re-run noise, drawn at the last score')
ax.set_xlabel('public frontier entry (chronological)')
ax.set_ylabel('public LB (balanced accuracy)')
ax.set_title('Name That LLM public frontier: 0.724 -> 0.792 in 29 entries')
ax.legend(loc='upper left', fontsize=8)
plt.tight_layout()
plt.show()
```

Only a minority of entries clear the grey band; the big jumps are the five dates 0.730, 0.752,
0.764, 0.776, 0.792 — i.e. **new channel or new gate**, not tuning.

### 5.4 The ledger, plotted

```python
import matplotlib.pyplot as plt

led = pd.DataFrame(ledger, columns=['run', 'claimed', 'measured', 'outcome'])
led['delta'] = led['measured'] - led['claimed']
print(led.to_string(index=False))
m = led.dropna(subset=['measured'])
fig, ax = plt.subplots(figsize=(5.5, 5.5))
ax.scatter(m['claimed'], m['measured'], s=30)
for _, r in m.iterrows():
    ax.annotate(r['run'], (r['claimed'], r['measured']), fontsize=7, xytext=(3, 3), textcoords='offset points')
lo, hi = min(m['claimed'].min(), m['measured'].min()) - 0.01, max(m['claimed'].max(), m['measured'].max()) + 0.01
ax.plot([lo, hi], [lo, hi], ls='--', c='gray', lw=1)
ax.set_xlabel('claimed by the author')
ax.set_ylabel('measured by us')
ax.set_title('Claimed vs measured, our ledger (23 runs, 0.74+)')
plt.tight_layout()
plt.show()
```

Five attempts are absent from the scatter because they have no measured score at all
(3 timeouts, 2 runtime errors); the three degraded points sit visibly below the diagonal
(0.692, 0.733, 0.746).

### 5.5 Our own engineering pitfalls (each cost a whole rerun)

| Mistake | Symptom | Fix |
|---|---|---|
| kernel with internet enabled | create-submission 400 | code competitions require internet off |
| copied kernel metadata keeping id_no | push 403 | remove id_no when changing the id |
| hard-coded /kaggle/input/datasets/owner/slug | StopIteration ~20 s after start | try /kaggle/input/slug first (three layouts exist) |
| several concurrent downloads to the same file | zip 120 MB -> 195 MB, "bad zip" | one download at a time; delete the .kaggle-partial marker |
| upload of a 120 MB submission to googleapis | timeout after 67 minutes at 0 bytes | use the system proxy (49 s for the same file) |


---

## 6. Findings

**F1. Ordering of levers.** In expected gain per unit of engineering:
new evidence channel (C1) ≫ de-confounding (C4) > new constraint (C3) > re-weighting (C5) > retuning (C5).
Every recorded ≥0.003 jump is C1 or C4 (0.724→0.727, 0.730→0.733, 0.738→0.741, 0.744→0.752, 0.758→0.764,
0.776→0.792). Everything else is ≤0.002.

**F2. Evidence source dominates the learner.** In this competition, the learning algorithm barely
moved for 29 entries: logistic/linear blends head, a pairwise review (ATLAS) second, family readers and
gates last. What changed is *what* we ask the model to score: stylometry → generator likelihood →
multiple small readers → cluster-joint reading.

**F3. The gate is the new unit of progress above 0.75.** A gate is a rule that fires only on a named
subpopulation (one family; a close pair; top-1 = Flash) with a restricted action (at most one of two
labels moves; at most 1% of predictions change). Gates are cheap, local, and easy to validate —
three properties that global model changes do not have.

**F4. De-confounding is the most reliable positive lever** — it injects no new model and always
reduces a known nuisance: pair by prompt (removes topic), use differences (removes level), tag by
class but train on matched pairs (removes source), compare only within a family (removes the
easy between-family variance).

**F5. New channels arrive under-weighted.** 0.764→0.766 (independent share 70→60) and 0.752→0.754
(reader weight 2.0→2.2) are two independent instances: the first use of a new evidence source is
usually too shy. A quick +0.002 can often be collected just by raising its share — and only then
does tuning risk overfit.

**F6. Reproducibility is now a first-class constraint.** The frontier is limited not by ideas but by
whether the idea *runs*: 5 hard failures + 3 degradations in 22 attempts. Any public scheme should be
scored *twice*: for its accuracy and for its runtime headroom.

**F7. Same-day public solutions have different fragility.** On Dec 24-25, two 0.776 notebooks
landed (C95 measured 0.775; one pending); two 0.773 notebooks on Dec 25 initially both failed
(one for a wrong hard-coded path, one for another error). Meanwhile two 0.766 notebooks both ran
clean. "Which one will survive a rerun" is not visible from the title.

---

## 7. Negative results (things that did not work)

- Raising class-LM weight 0.6 → 0.7: 0.735 → 0.733.
- Extending ATLAS to Claude+Gemini+GPT (families already separable): 0.737 → 0.731.
- Joint inference over the four GPT siblings: 0.733.
- Raising n_exact from 5 to 7: small/neutral, reverted.
- Treating a +0.001 knob change as a real gain: it is inside the ±0.002 re-run noise.
- "Just add a bigger reader": the 27B reader family kept improving, but each addition to the panel
  cost run time; the frontier balanced at four readers with 0.79.

## 8. A protocol for a public-frontier chaser

1. **Scan** the public notebook feed every few hours; filter by *claimed* score; open the markdown and
   compare the **title score vs the body score** (stale titles are common).
2. **Fork with sources intact** (datasets, models, kernel sources); check that internet is off
   and that id_no is removed.
3. **Audit the paths**: hard-coded /kaggle/input/... paths occur in at least three spellings
   (/kaggle/input/slug, /kaggle/input/owner/slug, /kaggle/input/datasets/owner/slug).
   A wrong path costs a full rerun — the error is a StopIteration 20 s after start.
4. **Look for checkpoint fallbacks** (last-good.parquet etc. in the notebook). If present, a timeout
   becomes a silent −0.02…−0.07; the logged preview row count reveals it (e.g. "rows: 3").
5. **Submit as soon as the kernel completes**, then read the score against the claim. Record
   *claimed / measured / duration / outcome* for every attempt.
6. **Keep a buffer of two "safe" submissions** whose measured score is high and whose runtime is
   small — the final selection must pick two.
7. **Track the frontier, not your score**: the percentile line moves ~0.001–0.002/day at this stage
   of the competition. Standing still is losing.

## 9. Limitations

- Dates/claims come from public write-ups; scores on the public LB may differ from final private LB.
- Our ledger covers what we attempted (23 subjects); it is not a random sample.
- The "six knobs" frame is our abstraction, not the authors' own description.
- We did not re-derive the exact OOF tables (they are the authors' own hold-out), so a part of the
  "why" is an inference from the code, not from a controlled experiment.
- The ±0.002 re-run noise is **author-reported**; we did not run a controlled repeat-submission experiment.

## 10. Credits and sources

Public solutions cited above belong to their authors (lumibee, mathleteutd, dennis6886, sanpier,
romanrozen, kozykappa, kirilltym, kalidenaiarys, lightningv08, banany338, areebbb, paysis,
katsudonchan, wellkilo, maratsaratov, evereschen, omerfarukmerey, artkoo, romantamrazov,
siemmebrahtu, yummyummy, youdai0429, rahulkrttty, posuto, huanansu, stupidxie / Yang Kuang Ou team,
kirderf, coltondowning, csvyyds, zhk567 and others) and are referenced by the notebook names in
the public notebook list. We thank them for publishing write-ups and datasets; this note is an
independent reading of their work. Our own code and ledger are in
k1ngW/ntl-own-baseline (docs/iteration notes, docs/competition lessons).
