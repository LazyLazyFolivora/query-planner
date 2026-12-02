# 跨来源状态与需求覆盖试验（2026-12-02）

## 目的和边界

本试验检查现有轨迹能否支持“题目还缺什么，因此下一步该查哪个来源”的监督，而不是把参考轨迹中没有选择的动作直接当负例。它只读取现有导出，不调用检索工具，也不生成反事实观测。

固定两份 `planner-minimal-v1` 导出、验证集、随机种子 42，从每个独立问题组取第一个真实跨来源状态。剔除历史来源为空的状态后，验证集有且仅有 30 个符合条件的问题组，旧批次 19 个、新批次 11 个。测试集不参与此试验。

运行命令：

```powershell
py -3.12 scripts/build_switch_coverage_pilot.py data/dataset/dataset.jsonl 'data/dataset (1)/dataset.jsonl' --model models/planner-minimal-merged-v1/selector.joblib --output-dir models/planner-minimal-merged-v1/switch-coverage-pilot --size 30
```

输出分开保存：

- `visible-review.jsonl`：清洗后的题目、当时可用的来源与动作、已执行动作及观测摘录、待填写的需求覆盖审核字段。没有目标动作、未来 `information_need` 或模型预测。
- `reference-audit.jsonl`：下一参考动作、记录中的可执行动作、未来 `information_need`、模型预测和候选动作的审核状态。`reference_ready` 只表示属于导出的可执行参考动作；其他候选一律为 `unverified`，不是负例。
- `report.json`：抽样与既有模型在这些状态上的诊断结果。

观测摘录每步截取 1200 字符，正式确认需求是否已覆盖时，审核者必须按 `sample_id` 和 `step_id` 回看原始导出中的完整观测。尤其 FDA 标签和全文可能远超摘录长度。

## 实际发现

固定 30 个状态里，当前已保存的 MLP 命中参考可执行动作 13/30，选对参考下一来源 9/30。用相同训练集训练逻辑回归，原始计数表示在这 30 个状态上分别为 9/30、5/30；有序动作加观测片段表示分别为 13/30、6/30。此处只作诊断，不能在这 30 个验证样本上选择模型并把它当独立泛化结果。

更关键的是标签性质：

1. 11/30 的上一步是 PubMed 文献搜索，观测明确写着“仅元数据，按 ID 获取摘要”；10/30 的上一步仅是图谱实体解析。因此，立刻换源可能是参考路线的执行顺序，不代表原来源的证据已经充分，或原来源的下一步必然无效。
2. 5/30 在 PubMed 与 Europe PMC 之间切换。它们可能为同一文献方向提供替代访问途径，不能按来源 ID 不同就断言产生了新的证据需求。
3. 这 30 个状态的全部历史动作都标记为 `succeeded`。两份导出的验证集共有 1501 条观测，也全部为 `succeeded`。当前数据没有“换错来源后失败”的已执行反事实分支，因而没有可核实的失败型负例。
4. 部分题目仍含“stored network”“regulatory records”等来源提示。即使去掉明确的 PrimeKG、FDA 名称，也可能让模型学习题目措辞与来源的映射。做泛化评价时应单列这类题，不能把当前分数解释为纯语义规划能力。

## 审核方法

先只看 `visible-review.jsonl`，逐条写出题目要求的原子信息、哪些已由观测支持、还缺哪些，以及可行的下一来源。每个“已覆盖”节点必须给出历史 `step_id` 和原始观测中的证据。若摘要不够，就查看完整观测；仍无法判断时填 `unknown`，不能猜测。之后再打开 `reference-audit.jsonl`，比较人工判断与参考动作。

判定应区分：

- **必须补充的来源类型**：例如题目同时要求已批准适应症和实验机制，而历史只有一种证据。这里可以确认“还缺监管记录或实验文献”，但不必断言唯一的下一个动作。
- **可交换顺序**：两种来源都尚未完成，先查任意一种都合理。参考下一步不是另一种的负例。
- **同方向替代来源**：PubMed 与 Europe PMC 可能能找到同一论文。要比较覆盖内容，不按来源名称机械计数。
- **无法判定**：观测截断、检索结果只含元数据、题目本身含糊或结果不能支持覆盖结论。

例如，试验中的 IL6/IL6R/JAK1 题在图谱实体解析后切到 NCBI Gene，但题目还要求图谱中的蛋白关系；继续查图谱关系也可能合理。另一个心肌炎题在图谱实体解析后切 CTD 查询药物与疾病关联，该来源提供另一类证据，但“下一步必须立刻切换”仍需要完整需求覆盖审核。这些是对标签唯一性的提醒，不是已经核定的训练标签。

## 后续训练门槛

现阶段可以用 `reference_ready` 作为弱正例诊断，不应把 `unverified` 当负例训练。要补真正的换源负例，应先选少量高价值状态，执行并保存替代动作的真实工具结果，再判断它是否填补题目缺口。评判单位是“问题需求是否得到新证据”，而不是工具是否返回 HTTP 成功。若两条路线都有效，应保留为多正例。只有实际执行且证据无关、为空或重复，并经审核确认的分支，才可记为局部负例。

需求覆盖字段在导出审核时可以利用完整轨迹作事后校验；选择器训练输入只能来自题目、当时可见的候选动作、已执行动作与历史观测。未来参考步骤的 `information_need` 不能直接进入输入。

## 已执行替代分支（同日补充）

使用相邻 `retrieval-data-factory` 的现有 PrimeKG 和 PubMed 适配器，在固定的 30 个状态中选 13 个状态实际执行了 21 次替代查询。查询参数只来自题目、历史实体解析结果和历史 PMID 元数据。PrimeKG 使用本地只读副本；PubMed 通过项目配置的代理获取摘要。复现命令：

```powershell
E:\Cursor\assumption\projects\retrieval-data-factory\.venv\Scripts\python.exe scripts/replay_switch_alternatives.py --packet models/planner-minimal-merged-v1/switch-coverage-pilot/visible-review.jsonl --datasets data/dataset/dataset.jsonl 'data/dataset (1)/dataset.jsonl' --output models/planner-minimal-merged-v1/switch-coverage-pilot/alternative-observations.jsonl
py -3.12 scripts/audit_switch_alternatives.py --observations models/planner-minimal-merged-v1/switch-coverage-pilot/alternative-observations.jsonl --reference-audit models/planner-minimal-merged-v1/switch-coverage-pilot/reference-audit.jsonl --output-dir models/planner-minimal-merged-v1/switch-coverage-pilot
```

审核脚本要求每个正例都能在实际返回中找到指定图谱边 ID，或找到历史已知 PMID 的摘要及所需术语。它确认 **11 个状态存在能补充至少一项题目需求的替代动作**；2 个已执行状态（药物蛋白关联对“分子靶点”的解释、IL6–IL6R 边对抗体结构机制的解释）暂记为不确定，其余 17 个状态未执行替代分支。没有确认来源级负例。

具体证据包括：PrimeKG 的 IL6、IL6R、JAK1 均关联 `cytokine-mediated signaling pathway`；IL6–IL6R 和 IL6R–JAK1 存在已存储蛋白关系；心肌炎与 TNF 有已存储关系；历史检索得到的 PubMed PMID 38393328、27936479、10598085 的摘要分别包含 EGPA 疗效与不良事件、GALAD 灵敏度与特异度、HSV PCR 与培养的灵敏度比较。这些证据只覆盖相应问题的一部分，不等于完整答案或因果证明。CFTR–SCNN1B 在本次端点查询无边，不能据此断言真实生物学关系不存在。

将已核实的替代动作加入可接受集合后，已保存 MLP 在这 30 个状态上的动作命中仍为 **13/30**；仅以单个参考目标来源计，来源命中为 **9/30**，允许实际核实的替代来源后为 **18/30**。这是**评价标签修正**，不是模型训练后的提升。动作命中没有同步提升，说明在来源之外还需要区分实体解析、关系查询、文献搜索与文献阅读。其余未核实动作仍是未知，不应作为训练负例。

复现产物：`alternative-observations.jsonl` 保存实际观测，`reviewed-alternatives.jsonl` 保存需求、证据 ID 与审核结论，`alternative-audit-report.json` 保存计数。要训练多正例选择器，应先在训练分组上按同样规则补充并审核替代分支，再使用仅以问题组划分的独立测试；不能把此处验证组的 11 个正例放进训练后仍用同一 30 组报泛化指标。

同一题还给出一个参数级反例：`graph.relations(CFTR, SLC26A9)` 返回图谱边，`graph.relations(CFTR, SCNN1B)` 返回空集。因此后一个**具体动作加参数**在当前图谱快照中没有新增关系证据，可以记为局部无增益；不能把整个 PrimeKG 来源或 `graph.relations` 动作类标成负例，也不能推断生物学上不存在该关系。这说明后续训练至少要分别评估来源、动作和参数。
