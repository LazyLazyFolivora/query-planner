# 生成式查询规划器：服务器 Codex 交接

更新：2026-12-02。工作目录为 `projects/query-planner`，交接分支为 `feat/cross-tool-selector-training`，交接前基线提交为 `2f28b9a experiment: check source probability aggregation`。服务器接手时以实际 `git status`、提交和文件哈希为准。

## 目标与任务边界

研究目标是让一个推理较快的小模型，在查询服务中根据英文生物医学问题和**截至当前实际可见的检索结果**，生成下一步的 `source_id`、`capability_id`、`semantic_args`，或决定 `stop`。执行工具后再以新状态调用模型，形成逐步规划循环。它需要同时做动作选择和参数生成，才能减少原本由大语言模型完成的规划调用。

当前阶段只做数据准备与离线微调实验。现有参考路线来自数据工厂的出题检索轨迹，是可用监督信号，**没有被证明是全局最优路线**。离线动作匹配不等于真实检索收益；最终仍需在工具环境中闭环执行。

## 文件与已有能力

| 文件 | 作用 | 当前同步状态 |
| --- | --- | --- |
| `scripts/prepare_generative_planner_data.py` | 将 `planner-minimal-v1` 导出转换为逐步生成样本；解析 `from_step/path` 引用，输出实际参数 | 本次交接代码 |
| `tests/test_prepare_generative_planner_data.py` | 检查未来信息不进入输入、分组不跨折、引用参数可解析 | 本次交接代码 |
| `data/dataset/dataset.jsonl` | 第一批原始导出，1,470 题 | 本地未跟踪，约 56.6 MB |
| `data/dataset (1)/dataset.jsonl` | 第二批原始导出，766 题 | 本地未跟踪，约 37.1 MB |
| `outputs/generative-planner-v1/{train,validation,test}.jsonl` | 已生成的三折样本 | `outputs/` 被 Git 忽略；应在服务器重跑生成 |
| `outputs/generative-planner-v1/manifest.json` | 原始数据哈希、参数和计数 | 被 Git 忽略；重跑后核对 |
| `docs/multi-source-selector-model-comparison.md` | 现有 MLP、GRU、PPO 类别选择实验及限制 | 本地未提交，属于另一批工作 |

此仓库还有大量既有的本地未提交文件。接手时不要用 `git add .`、`git clean` 或覆盖整个工作树；先核对分支和变更，再按文件同步。

## 原始数据格式与清洗结果

每行原始题含 `question`、`catalog_views`、`reference_plan`、`observations` 和 `transitions`。一个 transition 的 `history_step_ids` 指定当前之前已完成的步骤，`target_step_id` 指向下一动作。清洗结果每行主要是：

```json
{
  "schema_version": "generative-planner-step-v1",
  "sample_id": "...",
  "split_group_id": "...",
  "split": "train",
  "step_index": 1,
  "omitted_history_steps": 0,
  "input": {
    "question": "...",
    "available_tools": {"pubmed": ["external.documents.search", "external.documents.read"]},
    "history": [{"step_id": "...", "action": {}, "status": "succeeded", "observation": {}}]
  },
  "target": {
    "decision": "act",
    "source_id": "pubmed",
    "capability_id": "external.documents.read",
    "semantic_args": {"id": "12345"}
  }
}
```

终止目标为 `{"decision":"stop"}`。`input` 只使用问题、可用来源/动作 ID 和历史观察，不含目标步骤的观察、答案文案或未来步骤。`reference_plan` 中的 `{"from_step":...,"path":...}` 被解析为目标中实际的值。分组沿用原始 `split_group_id`，防止同一研究运行的题跨训练和测试折。脚本跳过来源缺失、目标动作不在当前目录或参数无效的步骤，不凭猜测补来源。

两份原始数据的 SHA-256：

```text
dataset/dataset.jsonl       ed8c745e48b5220ebc84d960807acf669dcf572f7e5b358f507657e68a9b20a7
dataset (1)/dataset.jsonl   129524d7314959540dd76b98422203e2e89c4d83f94f9c8afd60c626b65df6cb
```

本地跑出的计数：2,236 道题，15,299 个步骤样本；训练 12,115，验证 1,734，测试 1,450。目标中 13,063 条为动作、2,236 条为停止；324 个原始步骤因来源不明确或不可用被跳过。动作目标的来源分布：PubMed 9,185，PrimeKG 2,003，FDA labels 901，Europe PMC 310，FDA approvals 241，CTD 176，HGNC 132，NCBI Gene 78，Ensembl 37。**来源分布明显不均衡**，不能只报告总准确率。

## 服务器重现

当前机器无法连接 GitHub 的 SSH 22 端口或 HTTPS 443 端口，因此这次本地交接提交未推送。远端 `feat/cross-tool-selector-training` 当前停在 `97c91cc`，本地在该提交之后还有数个提交。已在本地生成并验证 `outputs/generative-planner-handoff.bundle`（约 283 KB，随交接提交更新后应重新生成）。它包含远端分支之后的本地提交；该文件也被 `outputs/` 规则忽略。把 bundle 文件传到服务器后，在**已有该仓库的工作目录**执行：

```bash
git fetch origin feat/cross-tool-selector-training
git fetch /path/to/generative-planner-handoff.bundle \
  refs/heads/feat/cross-tool-selector-training:refs/remotes/handoff/generative-planner
git switch -c feat/generative-planner-server refs/remotes/handoff/generative-planner
git log -1 --oneline
```

服务器若已有同名本地分支，请先检查 `git status` 和提交，不要强行覆盖。再把两份原始 JSONL 放到相同的 `data/` 相对路径。原始数据目前未跟踪，服务器 `git pull` 或读取 bundle 都不会得到它们；现成 `outputs/` 也不会随 bundle 传过去。不要提交原始数据、模型权重或生成的输出。

在服务器仓库根目录执行：

```bash
git status --short --branch
sha256sum data/dataset/dataset.jsonl 'data/dataset (1)/dataset.jsonl'
python3.10 scripts/prepare_generative_planner_data.py \
  data/dataset/dataset.jsonl 'data/dataset (1)/dataset.jsonl' \
  --output-dir outputs/generative-planner-v1
cat outputs/generative-planner-v1/manifest.json
python3.10 -m pytest tests/test_prepare_generative_planner_data.py -q
```

预期测试为 3 passed，计数与上述一致。脚本只用 Python 标准库；`pytest` 只用于测试。`requirements.txt` 目前固定 `torch==2.6.0+cu118`，这是本地 CUDA 11.8 配置，**不能直接假设适用于服务器驱动**；安装训练依赖前先检查服务器 GPU、驱动和 PyTorch 版本。

## 已验证与未完成

已在本地对两份真实导出跑完整转换；3 项单元测试通过。对 5,262 条带 `id` 参数的 `*.read` 动作，解析后的 ID 均能在该样本的输入中找到。默认 `max_history=32`，当前数据最长历史为 20 步，因而没有丢弃整步历史；默认每个结果列表最多保留 12 项、字符串最多 180 字符。仍需对**所有参数类型**做可见性审计，尤其图谱实体引用和复杂查询对象。

当前输入长度按字符计：中位 7,602，95 分位 24,298，最大 81,860。这不是 tokenizer 的 token 计数。部分样本明显不适合直接送入 FLAN-T5-small；SmolLM2-135M 也要先用其 tokenizer 统计实际长度。`available_tools` 当前只列来源和动作 ID，没有参数 schema 描述；训练前应决定是否加入精简的参数约束。当前没有小语言模型微调、生成推理、工具闭环或延迟测量。

## 服务器 Codex 下一阶段的开发顺序

1. **输入预算审计**：选定模型和 tokenizer，按 train/validation/test 统计输入与目标 token 长度及截断率；不要让训练库静默截断。长输入需做状态摘要，同时保证目标参数所引用的实体/文献 ID 仍可在输入中找到。审计不同来源的保留率。优先审计 `available_tools` 缺少参数 schema 的影响。
2. **固定监督格式与基线**：采用确定性的输入模板和 JSON 输出 schema。训练集拟合；验证集选 checkpoint、长度阈值和解码配置；测试集只做最终评估。先用 SmolLM2-135M-Instruct 跑一轮，FLAN-T5-small 可作为更小的对照，但需要额外的短上下文版本。Qwen3-0.6B 可作为较大生成模型对照；现有 MLP 只输出类别，不生成参数，指标必须分开解释。
3. **评估可执行性**：至少报告 JSON/schema 合法率、来源准确率、动作准确率、参数字段及值的正确率、工具校验通过率、首步与后续步骤分项、各来源分项、停止决策，以及相同硬件上的延迟。不能只看与单一路线完全一致；可参考原始 `acceptable_step_ids` 做已知可接受动作评估。
4. **小批量闭环**：让模型逐步选动作、调用实际工具、更新观察，再比较参考路线和模型路线的证据覆盖及调用成本。工具失败、结果为空和新来源切换要单独记录。闭环结果再决定是否补数据、扩大模型或改变状态表示。

阶段验收：服务器可从原始 JSONL 重现清洗产物；没有未来信息或跨折泄露；训练运行可复现；测试集给出**动作＋参数**的完整指标；至少一批真实工具闭环样本可执行。达不到其中一项时，应明确记录失败原因，不把动作类别命中当成完整规划能力。
