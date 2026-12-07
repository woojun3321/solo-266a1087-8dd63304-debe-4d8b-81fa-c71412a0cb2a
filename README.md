# 划痕质检单机训练演练（FastAPI）

质检员发现划痕样本标错时可以**整批更正标签**（任一无效则整批退回），训练员通过
API **逐批开训**；服务在后台**预取**后续批次。每批训练以**取走该批时刻**的标签为
准，取走后标签即冻结入档；一整轮按原始顺序用完所有样本，每条只用一次。

## 关键设计：标签快照 vs. 预取

```
            时间轴 ──────────────────────────────────────────────►
预取线程    [读批1特征........慢盘........完成]      ← 预取只读“特征”，不带标签
质检员                    └─ POST /corrections（立即生效，不等预取）
训练员                                       └─ POST /train/next-batch
                                               等预取完成 → 此刻快照标签 → 训练
```

- **预取不携带标签**：后台预取只从（模拟的慢）磁盘读特征向量；标签永远来自内存
  中的 `LabelStore`。
- **取批时快照**：`POST /train/next-batch` 等到该批特征后，才在锁内快照该批样本
  的当前标签。因此**更正前发出、更正后才到达的预取**不会带来旧标签——它根本不含
  标签。
- **取走后冻结**：快照随批次记录写入 `/metrics/batches`，之后的更正不改写历史，
  只影响尚未取走的批次。
- **更正不等预取**：`/corrections` 只操作标签存储，与预取线程零交互（演示中
  36ms 返回 vs 1000ms 盘延迟）。
- **整批原子更正**：批次内任一项无效（未知样本、非法标签值、批内重复样本）→
  整批 422 退回，一项都不应用。
- **一轮一遍**：每轮按文件原始顺序消费全部样本，每条恰好训练一次；用完后返回
  409，`POST /train/reset` 开启新一轮（顺序不变）。

## 启动

```bash
docker compose up --build      # 服务监听 :8000，READ_DELAY_MS=1000 模拟慢盘
./examples/demo.sh             # 完整演示：慢预取期间更正标签（需 jq）
```

本地开发（不用 Docker）：

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
READ_DELAY_MS=1000 .venv/bin/uvicorn app.main:app --port 8000
.venv/bin/python -m pytest tests/ -v     # 13 个关键流程测试
```

## API 一览

| 方法/路径 | 角色 | 说明 |
|---|---|---|
| `GET /health` `/config` | - | 存活与运行参数 |
| `GET /samples` | - | 样本顺序 + 当前标签 + 标签版本 |
| `GET /labels/{sample_id}` | - | 单条样本当前标签 |
| `POST /corrections` | 质检员 | 整批原子更正；任一无效 → 422 整批退回 |
| `POST /train/next-batch` | 训练员 | 取下一批并训练；返回本批实际用标签、等批时间、loss；轮尽 → 409 |
| `POST /train/reset` | 训练员 | 开启新一轮（原顺序、每条一次） |
| `GET /train/status` | - | 轮次/进度/在途预取 |
| `GET /metrics/batches` | - | 每批实际用到的标签、标签版本、等批时间、loss |
| `GET /metrics/reads` | - | 每条样本的读盘次数（跨轮累计） |
| `GET /model` | - | 分类器权重（逻辑回归，numpy 实现） |

### 示例

```bash
# 整批更正（原子）
curl -X POST localhost:8000/corrections -H 'Content-Type: application/json' \
  -d '{"corrections": [{"sample_id": "s0014", "label": 0},
                        {"sample_id": "s0045", "label": 1}]}'

# 取下一批训练（标签以取走时刻为准）
curl -X POST localhost:8000/train/next-batch

# 查看每批实际用到的标签与等批时间
curl localhost:8000/metrics/batches | jq '.batches[] | {batch_index, labels_used, wait_ms}'
```

## 配置（环境变量）

| 变量 | 默认 | 说明 |
|---|---|---|
| `DATASET_PATH` | `data/samples.jsonl` | 内置带标签样本文件（64 条，含 2 条故意标错：s0014、s0045） |
| `BATCH_SIZE` | `8` | 每批样本数 |
| `PREFETCH_DEPTH` | `2` | 后台预取的批数 |
| `READ_DELAY_MS` | `500`（compose 中 1000） | 模拟慢盘：每批读取延迟 |
| `LR` / `INNER_EPOCHS` | `0.5` / `25` | 分类器学习率 / 每批梯度步数 |

## 目录

```
app/            FastAPI 应用（main 路由 / service 编排 / label_store / dataset / classifier / metrics）
data/           内置样本文件 samples.jsonl（scripts/generate_dataset.py 生成，可复现）
examples/       demo.sh 演示脚本
tests/          pytest 关键流程测试
Dockerfile / docker-compose.yml
```

## 已知限制

- 单机单进程演练：标签存储与指标都在内存，重启即丢失。
- `reset` 时旧轮次在途预取会被丢弃（其读盘次数仍如实计入），不会混入新轮次。
- 读盘次数为跨轮累计值；每轮每条样本预取一次，被丢弃的预取也会计数。
- 分类器是教学用逻辑回归，不评估精度指标（loss 随批返回，可自行观察收敛）。
