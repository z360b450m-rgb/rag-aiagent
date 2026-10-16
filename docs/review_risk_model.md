# DAS3H风险预测与预算复习选题

已实现 Obsidian 笔记中的两层模型：

1. 错题后端使用 DAS3H d=0 预测当前答错风险；没有合格模型时使用 Beta-Binomial 回退。
2. 查询服务评估教学重要性，计算 `priority_score = risk.probability * importance_weight`，在候选集中执行题量和时间预算选择。

重要性权重为未知/普通1、基础1.25、综合1.5，是可审核的产品默认规则，不是风险概率或考试权重。
用户没有给时间预算时按价值取前N道；给出分钟数时用整数秒的动态规划精确求解预算选题。
候选来自所有匹配业务题目先按风险排序后的前三十道，因此预算最优仅针对候选集。
极高风险不等于教学收益最高，回答会结合题目安排知识点引导和复习方法。

## 后端模块

配套代码位于 `notes-app-clean`：

- `src/db_sql/review_risk.py`：时间窗口、数学模型、概率推断、JSON序列化、离线训练与评估。
- `src/db_sql/review_risk_data.py`：当前账号的日志适配、模型加载和缓存。
- `src/db_sql/train_review_risk.py`：只读导出/离线训练命令。
- `src/db_sql/routers/review_candidates.py`：风险在截取候选前计算，返回 `review-v2` 数据协议。

推断只使用Python标准库。离线训练依赖单独的 `requirements-risk.txt`，不影响没有训练依赖的后端运行。
数据库无需迁移；训练不会修改错题、复习日志或已有复习时间。

## 数学实现

时间窗口为1小时、1天、7天、30天和全部历史。特征为用户、题目、已审核知识点，
以及窗口内 `log(1+正确次数)` 与 `-log(1+明确判定次数)`。

线性预测量为全局截距加特征与学习系数的内积；正确概率为sigmoid，风险为其补集。
题目特征取-1，实现难度项；窗口练习次数特征也取-1，对应笔记的符号约定。
参数正负由训练决定，不手写概率权重。

训练特征严格只包含早于预测时间的作答，同时间戳事件不互相读取结果。
未知对错、未来日志不作为训练目标；重复事件ID去重，内容冲突则报错。
不同题上的知识点练习可迁移，但日志始终限定当前账号。
知识点使用训练命令明确传入的审核清单，不将学科、任意标签或模型猜测的词作为已确认知识点。
当前标签作为静态题目—知识点映射；历史标签变更没有版本快照，需要在解释训练数据时注意这一限制。

## 导出与训练

在 **notes-app-clean 根目录**执行。先创建自己审核的名称数组，例如
`risk-models/approved-skills.json`：

```json
["分式方程", "一元一次方程", "勾股定理"]
```

这些名称必须与现有知识点标签一致；例子不会自动被写入或当作用户真实知识点。

安装离线训练依赖：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-risk.txt
```

导出明确指定账号的脱敏作答日志（只包含标识散列、时间、对错、审核知识点和事件关联）：

```powershell
.\.venv\Scripts\python.exe -m src.db_sql.train_review_risk --user-id "实际账号ID" --skills-file risk-models/approved-skills.json --export risk-models/events.json
```

训练候选模型：

```powershell
.\.venv\Scripts\python.exe -m src.db_sql.train_review_risk --input risk-models/events.json --skills-file risk-models/approved-skills.json --output risk-models/das3h.json
```

也可将 `--input` 替换为 `--user-id` 直接从数据库读取。多个明确授权的本地账号可重复指定该参数，默认不会导出全部账号。

命令退出码：0表示完成并通过当前评估门槛；2表示记录不足/无法训练；3表示完成训练但未通过门槛。
JSON中的 `validated=false` 模型不会被线上采用。不使用pickle或可执行模型文件。
导出数据和模型默认放在被Git忽略的 `risk-models/` 中。

## 评估与上线门槛

按时间70/15/15分割训练、验证和测试，同时间戳整体归入一个分段。
默认训练集至少100条、每个留出段至少20条，且各段均需包含正确和错误；这是初始工程门槛，不代表足以证明教学效果。
验证集选择正则化强度；测试集不参与参数拟合或超参数选择。
测试采用顺序预测：每次只使用该时刻之前已经发生的记录。

报告包括Log Loss、Brier Score、AUC、概率分箱校准，以及平滑错误率和PFA基线。
当前上线门槛要求DAS3H在验证和测试集的Log Loss与Brier均不差于平滑基线。
PFA提供比较信息；小样本的门槛通过也不能证明长期优越性，后续仍要监测新日志与延迟学习效果。
模型截止时间覆盖全部评估事件，避免把离线已经看过的未来评估结果用于更早的在线预测。

## 加载模型

只有在真实数据训练和评估通过后，在 **notes-app-clean 的 `.env`** 中设置：

```dotenv
REVIEW_RISK_MODEL_PATH=G:/01_Dev_Projects/Vibe_Coding/notes-app-clean/risk-models/das3h.json
```

重新加载后端使配置生效。文件按修改时间和大小缓存，替换JSON后可重新加载。
文件未配置、损坏、版本不兼容、未通过评估、账号不在训练范围、预测时间早于模型截止、缺少审核知识点时，都会明确回退。
新题目可使用已有知识点参数推断，用户和题目稀疏系数通过正则化收缩。

回退风险为 `(明确答错次数+1)/(明确判定次数+2)`，记录为空时仅为先验；界面不输出50%作为个人实际错误率。
接口返回来源、版本、证据量和回退原因，聊天提示词只接收面向用户的事实，模型标识和用户训练特征不会当作题目内容。

## 用时预算

每题预计用时采用最近最多20条有效复习用时的中位数，限制60到1800秒；无记录默认300秒。
预算选择按这些估计求解，不能保证用户实际耗时。预算不足以完成任意一整题时，直接提示增加时间或先学习知识点。
教学序号追问保留原题关联，不重新按预算或风险换题。

## 测试与当前状态

查询服务运行 `knowledge.test.test_review_plan` 和 `knowledge.test.test_review_selection`；
后端运行 `tests.backend.test_review_risk`、`tests.backend.test_review_candidates` 和 `tests.backend.test_learning_stats`。
训练测试需要可选依赖；可在具备scikit-learn的运行时执行纯模型测试模块。

已实现训练、评估、加载、预测、回退和预算选择。合成数据仅用于测试，不会作为真实用户模型配置上线。
未配置真实训练模型时，服务使用明确标记的平滑回退，而不会伪装成DAS3H预测。
