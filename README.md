# 划痕质检单机训练演练（FastAPI）

质检员发现划痕样本标错时可以**整批更正标签**（任一无效则整批退回），训练员通过
API **逐批开训**；服务在后台**预取**后续批次。每批训练以**取走该批时刻**的标签为
准，取走后标签即冻结入档；一整轮按原始顺序用完所有样本，每条只用一次。

在此基础上，服务新增了**判废阈值试评**：训练员提交一组独立于训练集的试片（五项
特征 + 原有良品/划痕标签 + 误剔/漏检允许件数），开评时冻结“最近完成一批训练”的
完整模型并算出每片划痕概率（后续训练不改变试片分数）；质检员凭试评编号**分次
补标**（整批原子）；查询按“对所有可能补标结果是否守得住两项上限”给出
**规则达标（返回阈值或全放行 + 两项最坏件数）/ 不达标 / 待补标** 三态判定。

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
./examples/trial_demo.sh       # 判废阈值试评全流程：开评→待补标→分次补标→达标判定
```

> 试评示例的精确阈值断言按“全新进程、先训 3 批、compose 默认超参”复现；
> 请在首次启动的干净栈上运行 `./examples/trial_demo.sh`（脚本会自行训练 3 批，
> 并在检测到服务非全新时给出提示）。

本地开发（不用 Docker）：

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
READ_DELAY_MS=1000 .venv/bin/uvicorn app.main:app --port 8000
.venv/bin/python -m pytest tests/ -v     # 34 个关键流程测试（含 21 个试评测试）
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
| `POST /trials` | 训练员 | **开评**：提交试片+两项上限；冻结最近完成批次模型，返回每片划痕概率与首次判定（200） |
| `GET /trials` | - | 全部试评的摘要列表 |
| `GET /trials/{trial_id}` | - | 查询试评结果：三态判定、推荐规则、两项最坏件数、逐片分数/判定/补标状态、全部候选规则 |
| `POST /trials/{trial_id}/supplements` | 质检员 | **分次补标**：整批原子；任一无效 → 422 整次退回；返回补标版本与最新判定 |

试评路径另有同义别名：`/trial-evaluations`（及 `/{id}`、`/{id}/supplements`、
`/{id}/labels`）、单数 `/trial`、`/trial/{id}/...`，以及请求体带 `trial_id` 的
`POST /trial-supplements`、`POST /trial-labels`；请求字段兼容
`evaluation_id/trial_id/id`、`supplements/labels/items/corrections`、
`max_false_reject(s)/false_reject_limit`、`max_missed(es)/miss_limit` 等常见拼写。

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

## 判废阈值试评（新增）

### 业务流程与不变量

```
训练员                服务（内存）                         质检员
  │ 先 POST /train/next-batch 若干批（模型逐批更新）
  │ POST /trials ───────► 快照“最近完成一批”的完整权重 w,b + batches_trained=N
  │                       用快照计算每片 p_i = sigmoid(x_i·w+b)，存为不可变分数
  │ ◄──── 试评编号 TE-####、scores、batches_trained_at_open=N、初始判定
  │                       （此后 /train/* 照常更新分类器，试片分数永不改变）
  │                                    POST /trials/TE-####/supplements（可分次）
  │                                    整批校验：未知编号/非法标签/批内重复
  │                                    任一无效 → 422，一项都不应用
  │                                    全部有效 → 同一把锁内整批写入，版本 +1
  │ GET /trials/TE-#### ◄── 每次查询在同一把锁内取“整次补标前/后”的标签快照再判定
```

- **开评模型**：取开评瞬间分类器中“最近一个已完成 `partial_fit` 批次”的完整模型
  （权重、偏置、已训批数）。若尚未训过任何批，则使用初始零权重模型，
  `batches_trained_at_open=0`（所有片分数为 0.5）。
- **分数冻结**：分数在开评时按 6 位小数量化后存入试评；后续训练只改分类器，
  查询与补标判定始终使用开评分数。
- **判废规则**：阈值规则 `p_i >= τ` 判废（达到阈值即判废，边界含等号）；候选
  阈值只取各片**去重后的实际分数**，同一分数必属同一判废组（同分同判）。另有
  **全放行**规则（不判废任何片）。
- **补标权威性**：训练员提交的 `label` 是该片“原有标签”，随记录留存；判定使用
  质检员通过补标批次确认的权威标签。尚未补标的片标签未知，可补为良品(0)或划痕(1)。
- **并发一致性**：补标整批在 `TrialEvaluation` 锁内应用；查询先在同一锁内复制
  全部当前标签与版本，再在副本上计算，因此并发查询只会看到某一整次补标之前或
  之后的状态，不会看到半批。

### 三态判定算法

对每条候选规则 R，设：已补标且被 R 判废的良品数 = 已知误剔 `KF`；已补标且被 R
放行的划痕数 = 已知漏检 `KM`；未补标片中被 R 判废/放行的数量分别为 `URej/UPass`。

- **最坏件数**（对所有可能补标结果都成立；存在一个同时达到两项最大的对抗补标）：
  `WFR = KF + URej`（被误判废的未补标片按良品计），
  `WM  = KM + UPass`（被放行的未补标片按划痕计）。
- **最有利件数**：`BFR = KF`、`BM = KM`（未补标片按“规则判对”补标）。

判定顺序（与需求逐条对应）：

1. 若存在规则满足 `WFR <= max_false_reject` 且 `WM <= max_missed`
   → `status="qualified"`（规则达标），返回该规则与它的两项最坏件数。
   多条规则都稳时，默认返回**最高的稳健阈值**（最保守、判废最少的阈值规则；
   若只有全放行稳健则返回全放行）；`qualifying_rules` 给出全部稳健规则及其
   最坏/最有利计数，`candidates` 给出全部候选规则的完整分析。
2. 否则，若连最有利补标下都没有任何规则同时满足两项上限
   （所有规则 `BFR/BM` 至少一项超上限）→ `status="failed"`（不达标）。
3. 其余 → `status="pending"`（待补标）：存在“某种补标 + 某条规则”达标，
   但没有规则对所有补标结果都稳。全部片补标完后，最坏=实际，只会落在
   `qualified` 或 `failed`。

响应中同一状态还以 `verdict/result/state/decision/conclusion` 等字段重复给出，
关键计数同时提供 `worst_case{false_rejects,missed}` 与
`worst_false_rejects/worst_missed` 扁平字段，便于不同客户端对接。

### 试评 API 示例

```bash
# 1) 先训练 3 批（全新服务；试评会冻结第 3 批完成后的模型）
for i in 0 1 2; do curl -sS -X POST localhost:8000/train/next-batch >/dev/null; done

# 2) 开评：12 片独立试片 + 误剔上限 1、漏检上限 2
curl -sS -X POST localhost:8000/trials -H 'Content-Type: application/json' \
  --data-binary @examples/trial_payload.json | jq '{trial_id, status,
       batches_trained_at_open, scores}'
# -> trial_id "TE-0001", status "pending", batches_trained_at_open 3

# 3) 查询（此时 12 片均未补标 -> pending）
curl -sS localhost:8000/trials/TE-0001 | jq '{status, rule, worst_case,
                                              supplemented_count, pending_count}'

# 4) 质检员第一次分次补标 10 片（T04/T12 暂缺）
curl -sS -X POST localhost:8000/trials/TE-0001/supplements \
  -H 'Content-Type: application/json' \
  --data-binary @examples/trial_supplement_1.json | jq '{applied, status}'
# -> applied 10, status "qualified"
curl -sS localhost:8000/trials/TE-0001 | jq '{status, rule.threshold, worst_case,
                                              pending_ids: [.pieces[]|select(.label==null)|.piece_id]}'
# -> threshold 0.673527, worst_case {false_rejects:0, missed:2}, pending [T04,T12]
#    （该阈值只判废 6 个已确认划痕中的高分组，2 个未补标片都在阈值之下，
#      故对 T04/T12 的任意补标都守得住 1/2 上限）

# 5) 无效补标整批退回（未知片 GHOST + 非法标签 3 + 批内重复 T04）-> 422
curl -sS -i -X POST localhost:8000/trials/TE-0001/supplements \
  -H 'Content-Type: application/json' \
  --data-binary @examples/trial_supplement_invalid.json | head -20

# 6) 第二次补标补齐 T04/T12（也可用 /trials/TE-0001/labels 与 {"labels":[...]}）
curl -sS -X POST localhost:8000/trials/TE-0001/labels \
  -H 'Content-Type: application/json' \
  --data-binary @examples/trial_supplement_2.json | jq '{applied, status}'
curl -sS localhost:8000/trials/TE-0001 | jq '{status, rule, worst_case,
       rejected: [.pieces[]|select(.rejected)|.piece_id]}'
# -> threshold 0.818708, worst {false_rejects:0, missed:2},
#    rejected [T07,T08,T09,T11]；T05/T06 为阈值下的边界划痕（2 件漏检，恰在上限内）

# 7) 后续训练照常；分数与开评批数不变
curl -sS -X POST localhost:8000/train/next-batch >/dev/null
curl -sS localhost:8000/trials/TE-0001 | jq '{batches_trained_at_open,
                                            scores: .scores, status}'
curl -sS localhost:8000/model | jq '.batches_trained'   # 已从 3 增长到 4+
```

一键脚本（含上述全部断言与 422/冻结校验，需 `jq`）：

```bash
docker compose up --build -d     # 或在仓库根目录直接运行本地 uvicorn
./examples/trial_demo.sh http://localhost:8000
```

最小请求体（特征也接受按 `FEATURE_NAMES` 顺序的 5 个数列表）：

```json
{
  "max_false_reject": 0,
  "max_missed": 3,
  "pieces": [
    {"piece_id": "P1", "label": 1,
     "features": {"length_mm": 0.9, "width_mm": 0.9, "depth_um": 0.9,
                  "contrast": 0.9, "edge_sharpness": 0.9}},
    {"piece_id": "P2", "label": 0, "features": [0.1, 0.1, 0.1, 0.1, 0.1]}
  ]
}
```

典型三态示例（测试中均有覆盖）：

- **全放行稳健**：`max_false_reject=0, max_missed=3`，3 片均未补标时，任何阈值
  只要判废至少 1 片就会产生最坏误剔 ≥1 > 0；唯有全放行满足，返回
  `rule.type="pass_all"`、`worst_case={0,3}`。
- **不达标**：两片分数一高一低，但补标为“高分良品 + 低分划痕”的倒置对，且
  两项上限均为 0；任何阈值都至少误剔 1 件良品或漏检 1 件划痕，
  `status="failed"`。
- **待补标→达标**：见上方 12 片演示；第一次补标 10 片后即出现对剩余 2 片
  任意补标都稳健的阈值 `0.673527`；补齐后默认推荐阈值上移到 `0.818708`。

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
app/            FastAPI 应用（main 路由 / service 编排 / trial 试评判定引擎 /
                label_store / dataset / classifier / metrics / schemas / config）
data/           内置样本文件 samples.jsonl（scripts/generate_dataset.py 生成，可复现）
examples/       demo.sh 训练-更正演示；trial_demo.sh 试评全流程；
                trial_payload.json / trial_supplement_1|2|invalid.json 示例请求
tests/          pytest 关键流程测试（test_flows.py 13 个；test_trials.py 21 个）
Dockerfile / docker-compose.yml
```

## 已知限制

- 单机单进程演练：标签、试评与指标都在内存，重启即丢失（试评编号按进程内
  自增 `TE-0001…`；也可在开评时自带 `evaluation_id`）。
- `reset` 时旧轮次在途预取会被丢弃（其读盘次数仍如实计入），不会混入新轮次。
- 读盘次数为跨轮累计值；每轮每条样本预取一次，被丢弃的预取也会计数。
- 分类器是教学用逻辑回归，不评估精度指标（loss 随批返回，可自行观察收敛）。
- 试评判定是**规则可行性的穷举分析**：候选规则为“每个去重分数一个阈值 +
  全放行”，最坏/最有利计数按未补标片的标签二值化精确计算；不涉及概率校准或
  统计置信区间。多条稳健规则时默认返回最高稳健阈值，全部候选见响应
  `candidates` / `qualifying_rules`。
- 本沙箱无 Docker 守护进程，未在此环境实际执行 `docker compose up`；
  已用与镜像相同的依赖锁定版本（Python 3.11  venv）按 Docker CMD 的同一
  uvicorn 命令、同一 Compose 环境变量完成原生启动与 `trial_demo.sh` 实测。
