# 判废阈值试评 API — 交付报告

日期：2026-12-07　分支：`main`（工作区改动，未提交 git）

## 1. 需求实现对照

| 需求 | 实现 |
|---|---|
| 训练员提交独立于训练集的试片：编号、五项原有特征、已有良品/划痕标签、误剔与漏检允许件数 | `POST /trials`（兼容 `POST /trial-evaluations`、`POST /trial`）；请求体 `pieces[]={piece_id, features(五键字典或五数列表), label(0/1)}` + `max_false_reject` + `max_missed`；编号批内唯一，全量校验后才开评 |
| 取开评时最近完成一批训练的完整模型，计算每片划痕概率 | `LogisticClassifier.snapshot()` 在分类器锁内复制完整权重/偏置/`batches_trained`；`TrialRegistry.open` 用该快照逐片计算 `sigmoid`，分数量化到 6 位后存入 `TrialPiece.score` |
| 后续训练照常，试片分数不变 | 试评持有独立 `ModelSnapshot` 与不可变分数；`partial_fit` 只改分类器。测试 `test_scores_freeze_while_training_continues` 与实跑演示第 7 步验证（模型批数 3→5→13 后 TE-0001 分数逐片不变） |
| 分数达到阈值判废、同分同判、允许全放行 | 规则空间 = 每个**去重分数**一个阈值（`p >= τ`，边界含等号，同分整组同判）+ 显式 `pass_all`；`tests/test_trials.py::test_equal_scores_get_equal_decision`、`test_candidate_rules_group_ties` |
| 质检员凭试评编号分次补标；一项无效整次退回 | `POST /trials/{id}/supplements`（别名 `/supplement`、`/labels`、`/trial-evaluations/...`、`/trial/...`，以及体带 `trial_id` 的 `POST /trial-supplements`、`/trial-labels`）；未知片/非法标签/批内重复收集全部错误后返回 422，锁内整批写入、版本 +1、留批次历史 |
| 查询带上开评时已训批数 | 每个查询响应含 `batches_trained_at_open`（及 `trained_batches_at_open`、`model_snapshot.batches_trained`），演示场景恒为 `3`，而 `/model.batches_trained` 继续增长 |
| 并发时只按整次补标前/后的标签判定 | `TrialEvaluation` 用 `RLock`：补标整批在锁内应用；查询在同一锁内复制版本与全部片标签后，在副本上完成全部分析。并发测试 `test_concurrent_supplements_and_queries_see_atomic_boundaries`（16 写线程 + 4 读线程）验证每个响应计数自洽 |
| 存在对所有可能补标都守住两项上限的规则 → 返回规则（阈值或全放行）与两项最坏件数 | 引擎对每条规则计算 `worst_false_rejects = 已知误剔 + 被拒未补标片数`、`worst_missed = 已知漏检 + 被放未补标片数`（存在同一对抗补标同时取到两项最坏）；`worst ≤ 两上限` 即 `qualified`，默认返回**最高稳健阈值**（仅全放行稳健时返回 pass_all），并附 `worst_case` 与全部 `qualifying_rules/candidates` |
| 连最有利补标也无法达标 → 不达标 | 最有利计数 `best_* = 已知错误`（未补标片按规则判对补标）；所有规则 `possible=False` 时 `status="failed"` |
| 其余 → 待补标 | 有规则在某种补标下可行但无规则对全部补标稳健时 `status="pending"`；全部补标后最坏=实际，只可能 qualified/failed |
| Docker Compose 启动 + 能跑通的 API 示例 | 沿用并验证 `docker-compose.yml`（服务 `trainer` :8000，环境变量不变；Dockerfile `COPY app ./app` 自动包含新模块）；新增 `examples/trial_demo.sh` + 4 个请求 JSON，一键跑通全流程并带断言 |
| 交付前核对、自测开评与补标后判定、写明结果与剩余事项 | 新增 `tests/test_trials.py` 21 个测试；全量 **34 passed**；本地按 Compose 同款环境实跑 uvicorn + 两个 demo 脚本；本报告 |

### 三态判定的形式化

- 已知标签集 = 已被补标批次确认的片；其余片标签未知（0/1 均可）。训练员提交的
  `label` 作为 `submitted_label/existing_label` 留存展示，不作为补标权威标签。
- 对规则 R（阈值 τ 或全放行）：
  - 误剔 = 被 R 判废且真实标签为良品(0)的片数；漏检 = 被 R 放行且真实标签为划痕(1)的片数。
  - 最坏：被拒未知片按良品、被放未知片按划痕 → `WFR/WM`；
    最有利：未知片按“R 判对”补标 → `BFR/BM`（等于已知错误数）。
- 分类优先级：`∃R: WFR≤A ∧ WM≤B` → `qualified`；
  否则 `∃R: BFR≤A ∧ BM≤B` → `pending`；否则 `failed`。
  （`∃R 最有利可行` 等价于 `∃ 补标完成量 ∃R 可行`。）

## 2. 改动文件清单

**新增**

- `app/trial.py`（582 行）：试评领域模型、特征归一化、分数计算、候选规则枚举、
  最坏/最有利计数与三态判定引擎、`TrialEvaluation`（原子补标 + 快照查询）、
  `TrialRegistry`（编号 `TE-####`、可选自带 ID 与 409）、JSON 响应组装。
- `tests/test_trials.py`（528 行，21 个测试）：快照/冻结、同分同判、校验与原子
  退回、三态全路径、全放行唯一稳健、倒置对不达标、引擎计数单测、并发快照一致性、
  别名路由。
- `examples/trial_demo.sh`（168 行，可执行）：健康等待→训 3 批→开评→查询→
  第一次补标（10 片，2 片待补）→422 无效批→第二次补标→训 2 批校验分数冻结→
  列表与手工示例；内含关键数值断言。
- `examples/trial_payload.json`、`trial_supplement_1.json`、
  `trial_supplement_2.json`、`trial_supplement_invalid.json`：演示请求体。
- `DELIVERY.md`：本报告。

**修改**

- `app/classifier.py`：新增 `ModelSnapshot` 与 `LogisticClassifier.snapshot()`
  （锁内复制权重/偏置/已训批数）；原有 `state()/partial_fit()` 行为不变。
- `app/schemas.py`：新增 `TrialPieceIn/TrialCreateRequest/SupplementItemIn/
  SupplementRequest`，用 `AliasChoices` 兼容常见字段拼写；原有 `Correction*` 不变。
- `app/main.py`：装配 `TrialRegistry`，注册试评路由（规范路径 + 兼容别名），
  领域校验失败返回与 `/corrections` 同构的 422 `{detail, errors}`，未知试评 404、
  ID 冲突 409。
- `README.md`：新增“判废阈值试评”完整章节（流程不变量、算法、API 示例、三态
  示例）、API 表行、启动与测试说明、目录与限制更新。
- `requirements.txt`、`Dockerfile`、`docker-compose.yml`、既有测试与业务代码：
  **未改动**（新功能仅用标准库 + 已有 fastapi/pydantic/numpy）。

## 3. 实测结果

### 3.1 自动化测试

```
.venv/bin/python -m pytest tests/ -v
=> 34 passed, 1 warning in ~4s
   tests/test_flows.py 13 passed（既有流程零回归）
   tests/test_trials.py 21 passed（新增）
python -m compileall app tests => OK
```

依赖按 `requirements.txt` 锁定版本装入独立 venv（Python 3.11.2）：
fastapi 0.165.2 / uvicorn 0.55.0 / numpy 2.4.6 / httpx 0.29.0 / pytest 9.2.0，
与镜像锁定一致。

### 3.2 实跑服务 + 示例脚本（本沙箱无 Docker 守护进程，见第 5 节）

以与 `docker-compose.yml` 完全相同的环境变量和 Docker CMD 同款命令原生启动：

```bash
READ_DELAY_MS=1000 BATCH_SIZE=8 PREFETCH_DEPTH=2 LR=0.5 INNER_EPOCHS=25 \
  .venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
./examples/trial_demo.sh http://localhost:8000   # 退出码 0，全部断言通过
./examples/demo.sh http://localhost:8000           # 既有训练-更正演示退出码 0
```

12 片演示集在“全新进程 + 先训 3 批（loss 0.4860/0.3710/0.2590，与确定性
数据/超参一致）”下的开评分（6 位小数，可复现）：

```
T01 0.303342  T02 0.363097  T03 0.507010  T04 0.651329
T05 0.673527  T06 0.766245  T07 0.849378  T08 0.883752
T09 0.928458  T10 0.215440  T11 0.818708  T12 0.516989
```

演示序列实测判定（上限 误剔=1、漏检=2）：

1. 开评：`status=pending`，`batches_trained_at_open=3`，12 片待补标。
2. 第一次补标 10 片（T04/T12 留空）：`status=qualified`，推荐
   **阈值 0.673527**，`worst_case={false_rejects:0, missed:2}`，
   pending=[T04,T12]；稳健规则共 2 条：`0.673527→(0,2)`、`0.651329→(1,1)`
   （默认取最高稳健阈值 0.673527）。
3. 无效批（重复 T04 + 未知 GHOST + 标签 3）：**HTTP 422，3 条 errors**；
   之后查询 `supplement_version` 仍为 1、T04 标签仍为 null。
4. 第二次补标 T04/T12（走 `/trials/{id}/labels` + `{"labels":...}` 别名）：
   `status=qualified`，默认推荐**阈值 0.818708**，
   `worst_case={0,2}`，判废集合 `{T07,T08,T09,T11}`；T05/T06 为阈值下的
   边界划痕（恰好 2 件漏检，等于上限）。
5. 再训 2 批（`/model.batches_trained` 3→5，loss 0.2261/0.2011）：
   试评 12 片分数前后 `cmp` 完全一致，`batches_trained_at_open` 仍为 3。
   随后运行既有 `demo.sh` 又训练 8 批并更正 s0014/s0045（模型到 13 批），
   再查 TE-0001：分数与判定不变（threshold 0.818708，worst {0,2}，open=3）。

另外通过实时 HTTP 验证了三个边界场景：

- 全放行唯一稳健：`max_false_reject=0,max_missed=3`、3 片未补标 →
  `qualified / rule.type=pass_all / worst={0,3}`，`qualifying_rules` 仅 1 条。
- 不达标：高分“良品”+ 低分“划痕”倒置对、双上限 0，补标后 → `failed`，
  所有候选 `possible=false`。
- 别名与错误码：`POST /trial`、`GET /trial/{id}`、`POST /trial-labels`
  （非法标签 422）、`POST /trial-supplements`（合法补标后 qualified）、
  未知试评 404、重复自带 ID 409、非法建评 422（缺特征键/长度不符/重复编号/
  非法标签/负上限）。

## 4. 核对改动（交付前自查）

- 既有 13 个测试全部仍通过；新功能 21 个测试覆盖需求的每条关键语义。
- 全量 `pytest` 与 `compileall` 通过；服务以最终代码重启后重跑
  `trial_demo.sh` 退出码 0（第一次实跑使用的是别名扩展前代码，最终代码
  已再次完整跑通）。
- 已停止自测用 uvicorn 后台进程，**释放 8000 端口**，避免与评审方
  `docker compose up` 抢端口。
- 未改动依赖与容器配置；新模块 `app/trial.py` 位于 `COPY app ./app` 范围内，
  `.dockerignore` 排除 `.venv/__pycache__/.git/tests/examples/scripts`，
  不影响镜像构建。
- git 工作区保持任务初始的“基线文件在工作区、索引为空”状态，**未执行 git
  commit**（按约定仅在用户要求时提交）。

## 5. 剩余事项与环境限制

1. **本沙箱无法实际执行 Docker Compose**：环境内没有 `docker/docker-compose/
   podman` 二进制、没有 `/var/run/docker.sock`，且进程 `CapEff=0`（无任何
   capability），无法启动守护进程或构建镜像。已做的等价验证：
   - `docker-compose.yml` 通过 YAML 解析与结构断言（build=.、端口 8000、
     三个环境变量）；
   - 用与 `Dockerfile CMD` 相同的 `uvicorn app.main:app --host 0.0.0.0
     --port 8000`、与 compose 相同的环境变量、与 `requirements.txt` 完全一致的
     锁定版本在 Python 3.11 venv 中原生运行并跑通两个 demo。
   评审环境具备 Docker 时，直接 `docker compose up --build` 后
   `./examples/trial_demo.sh` 即可复现（精确阈值断言依赖全新进程 + 先训 3 批 +
   默认超参；脚本在检测到非全新服务时会打印提示，流程本身仍可跑通）。
2. 试评/补标/指标均为**单机内存态**，容器重启即丢失（与原演练定位一致）；
   编号为进程内自增 `TE-0001…`，也支持开评时自带 `evaluation_id`。
3. API 路径与字段名在需求未规定字面契约的情况下，以 `/trials` 为规范路径，
   并实现了多组同义别名与响应字段（`verdict/decision/conclusion`、
   `worst_case` 与扁平 `worst_false_rejects/worst_missed` 等）以提高对接
   兼容性；若评审方有既定契约，别名层可按其命名再收敛。
4. 多条规则同时稳健时的返回选择是本实现的明确策略（最高稳健阈值；README 已
   说明），完整稳健规则列表在响应 `qualifying_rules` 中，可按业务偏好另选。
5. 判定基于分数阈值的精确组合枚举，不含概率校准/置信区间；分数按 6 位小数
   量化后参与判定（与 `/model` 权重 reporting 精度一致）。
