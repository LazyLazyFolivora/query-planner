# 客观题 PubMed 检索选择器实验

实验检验小 MLP 能否在两轮搜索内找回更多题目引用的文献。输入是题干、已返回结果的统计和可执行检索策略。输出是候选动作的排序分数。

原始导出有 1,849 道基因／蛋白题。其中 1,630 道有 PubMed 引用，按共享实体、共享出处和完全相同的题干成组切分为 1,135 道训练、246 道验证和 249 道盲测。三份数据的实体 ID 和出处记录交集均为空。

本地索引有 1,778 篇 PubMed 文献，其中含 786 篇导出中的引用文献和 992 篇来自通用查询的背景文献。语义检索使用冻结的 `BAAI/bge-small-zh-v1.5`，提交版本为 `7999e1d3359715c523056ef9478215996d62a620`。检索只用题干和先前选中动作返回的文献。答案、出处和出题时的建议查询留在检索策略输入之外。

首轮可选关键词检索、向量检索或融合检索。第二轮可以从已经返回的文章做相似检索，也可切换到未试过的策略。训练实际比较同一状态下的候选分支，优先选两轮结束后命中引用更多的分支，同分时优先更早命中的分支。MLP 有两层宽度为 64 的隐藏层，共 5,761 个可训练参数。用验证集挑选训练轮次和固定路线基线，用盲测集计算最终指标。

## 结果

下表的召回率先计算每题找回的引用比例，再在 249 道题上取平均。各策略都执行两轮，单轮最多返回指定篇数，跨轮去重。

| 每轮最多 | 启发式 | 验证集选出的固定路线 | MLP | 穷举候选路线的上限 |
| --- | ---: | ---: | ---: | ---: |
| 5 篇 | 82.53% | 97.39% | 97.79% | 97.99% |
| 1 篇 | 62.05% | 95.58% | 94.98% | 95.78% |

每轮 5 篇时，MLP 比验证集选出的固定路线多命中 1 道题，249 道题都选择了先关键词、再融合检索。每轮 1 篇时，MLP 多命中 1 道、少命中 2 道，首轮召回率为 89.16%，其中 245 道仍选择先关键词、再融合检索。训练分别得到 3,091 和 4,088 组有明确偏好的候选比较。

当前结果说明模型能学到有效的固定检索顺序，自适应选择的优势还没有建立。索引专门收录了全部引用文献，背景文献来自四条通用查询。结果适用于该索引上的引用召回，全文证据充分性和开放 PubMed 检索留待独立评估。

## 复现

在仓库根目录运行。使用安装了 NumPy、PyTorch 和 sentence-transformers 的 Python 3.10 或更新版本。`$embedder` 可设为同一版本的本地模型快照路径。

```powershell
$dataset = 'data/objective-dataset (1).jsonl'
$embedder = 'BAAI/bge-small-zh-v1.5'
$corpus = 'outputs/objective-mlp/pubmed.jsonl'
python scripts/fetch_objective_corpus.py --dataset $dataset --output $corpus
python scripts/train_objective_selector.py --dataset $dataset --corpus $corpus --embedding-model $embedder --output-dir outputs/objective-mlp
python scripts/train_objective_selector.py --dataset $dataset --corpus $corpus --embedding-model $embedder --output-dir outputs/objective-mlp/top1 --top-k 1
```

脚本会生成 `objective-selector.pt`、`metrics.json` 和 `split.json`。文献快照下载支持使用本地响应缓存继续。首次运行的语料 SHA-256 是 `bbb34174d631761d2bda2e3c4755e36061da63b35b13ad61002f145bae776b62`，原始题目 SHA-256 是 `51c8324d5039d7da981b057de00a3b7b84c73680f9f5a809206ec3a8e7c2980a`。原始题目、索引、缓存和权重保存在本地。

新版 `objective-dataset.jsonl` 可以直接传给 `--dataset`。在 Python 中用 `src.datasets.objective.iter_objective_rows(Path(...))` 逐行读取完整题目和轨迹。文件按运行复用先前行已写出的步骤，读取器会自动还原每题截至发布的轨迹。需要将轨迹用于训练时，先读取整份文件，再筛选题目或拆分数据集。
