# 多正例动作训练对照（2026-12-02）

## 为什么做

上一轮实际执行替代分支，发现单个 `target_step_id` 不是唯一合理的下一步。进一步检查训练分组发现：在“上一步是图谱实体解析、参考下一步转到其他来源”的 84 个独立问题组中，明确提到 protein-protein 的 23 组里，22 组导出的 `acceptable_step_ids` 已含可执行图谱动作。问题首先是训练器只取一个目标，而不是导出完全缺少多正例。

## 固定对照

三种模型使用相同的训练、验证、测试问题组，相同的 TF-IDF 问题／历史观测和历史动作比例特征、相同的线性 softmax 与 L2 正则。优化均已收敛。训练集 12185 个状态，其中 4153 个有不止一个可执行参考动作。

| 训练损失 | 固定测试集全部状态：可执行命中 | 固定测试集换源 162 状态：可执行命中 | 换源参考来源一致 | 30 组已核验替代来源命中 |
| --- | ---: | ---: | ---: | ---: |
| 单目标负对数似然 | 78.4% | 48.2% | 30.2% | 15/30 |
| 50% 单目标 + 50% 可执行集合 | 82.2% | 63.0% | 32.1% | 13/30 |
| 可执行集合负对数似然 | 84.2% | 75.9% | 34.0% | 13/30 |

集合损失是 `-log P(下一动作属于 acceptable_step_ids)`。它没有把集合内的其他动作作为错误目标，但 softmax 归一化仍会压低集合外动作，其中可能有尚未验证的合理路线。因此这是一种**弱多正例**训练，不是完全避免未知负例的学习方法。`mixed` 使用两个损失各一半。表内“30 组已核验替代来源命中”只允许单个参考目标来源，以及上轮通过实际工具结果确认可补充题目需求的替代来源；未执行或无法确认的动作仍未知。这 30 组属于验证集，仅用于诊断，未加入训练。

集合目标在独立测试问题组的“参考路线可执行动作”指标上有明显收益，说明原训练方法确实浪费了多正例信息。它同时降低单个参考目标的精确命中（全部状态从 66.5% 到 57.0%），这是目标改变后的预期现象。不过，在已核验的来源选择子集上并未改善，因此**不能据此宣称查询规划整体能力提升**。`acceptable_step_ids` 仍是依赖关系下的参考计划步骤，不是经过反事实检索验证的全局最佳动作集合。测试集目前没有同等规模的已核验替代来源标签。

另试了不重训的来源汇总解码：先把同一来源的动作概率相加，再选该来源内最高的动作。固定测试集换源可执行命中由 75.9% 降为 74.1%，参考来源一致由 34.0% 降为 32.1%；30 组已核验替代来源命中仍为 13/30。简单汇总概率没有解决来源选择问题。

复现：

```powershell
py -3.12 scripts/compare_multi_positive_training.py data/dataset/dataset.jsonl 'data/dataset (1)/dataset.jsonl' --reviewed-pilot models/planner-minimal-merged-v1/switch-coverage-pilot/reviewed-alternatives.jsonl --output models/planner-minimal-merged-v1/switch-coverage-pilot/multi-positive-comparison.json --model-output-dir models/planner-minimal-ready-set-v1
```

结果 JSON 保存每种模型的全部验证／测试分段指标，以及 30 个节点的逐条预测。当前实验只预测动作类别，未生成查询参数；对同一 `graph.relations` 动作，换一个实体对就可能从有证据变成空结果。要把集合目标用于生产模型，仍需在训练分组执行并审核更多替代分支，并为独立测试分组建立“需求获得了什么新证据”的评价。下一轮应把来源、动作和参数分开测，而不是只优化参考步骤命中。

实验权重保存在 `models/planner-minimal-ready-set-v1/selector.joblib`。现有预测命令可以读取它，例如：

```powershell
py -3.12 scripts/predict_planner_minimal.py models/planner-minimal-ready-set-v1 'How do IL6 and IL6R interact in the stored network?'
```

这只是离线实验模型，不替换 `models/planner-minimal-merged-v1` 的现有默认权重，也不代表已能输出查询参数或证明来源选择最优。
