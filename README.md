> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 印染定型机织物门幅纬斜微批梯度累积与批不变服务 (`stenter_weft_accum`)

面向印染定型机多烘箱织物门幅（width_mm）与纬斜角（weft_skew_deg）在线控制场景的纯 Python 3.11 标准库后端工程。系统通过 `10**8` 定点整型微批累积、规范键 `(lot_id, chamber_idx, seq_no)` 归约、因果水位截断与 SQLite WAL 版本代际隔离，保证逐条、微批、合批、乱序、多分片及接布缝掩码六种执行形态下的严格数值一致。

## 本地运行与验证（纯 Python 3.11 标准库）

项目零第三方依赖，可直接使用系统自带 Python 3.11+ 运行测试与命令行诊断工具：

```bash
# 运行全部单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 若环境已安装 pytest，也可运行
pytest -q

# 运行端到端示范流水线（输出结构化 JSON 诊断摘要）
PYTHONPATH=src python3 -m stenter_weft_accum.cli demo

# 运行流式吞吐、P95 延迟与 tracemalloc 峰值内存基准
PYTHONPATH=src python3 -m stenter_weft_accum.cli bench --items 800 --batches 16

# 运行六态切批对拍、迟到匹布撤回与退版代际隔离故障回放
PYTHONPATH=src python3 -m stenter_weft_accum.cli fault-replay

# 启动本地 HTTP API 服务
PYTHONPATH=src python3 -m stenter_weft_accum.cli serve --host 127.0.0.1 --port 8000
```

## 系统架构与七大独立业务模块

核心源码位于 `src/stenter_weft_accum/`，各业务子包按严格有向无环图（DAG）分层组织，仅通过 `contracts.py` 与 `service.py` 公开契约通信：

| 子包目录 | 职责概要 | 关键不变量 |
| --- | --- | --- |
| `selvedge_pin_ingest` | 针铗导布边幅与纬斜采样接入 | 因果事件水位截断、接布缝/空针/哨兵掩码零权重、规范键排序去重 |
| `weft_skew_scaler` | 高基线门幅与纬斜偏移稳定中心矩归一 | 锚点平移高精度中心矩防相消、零方差与空烘箱安全保护、并行分片精确合并 |
| `chamber_shard_fold` | 多烘箱区段分片确定性归约 | `10**8` 定点整型微累积、128 位可逆键集合摘要、迟到匹布精确撤回 |
| `overfeed_grad_step` | 超喂率与扩幅梯度微批累积与步进 | 整数梯度微批等价合批、L2 范数限幅、逆平方根衰减、换版/退版代际隔离 |
| `shrink_drift_arbiter` | 经纬缩率漂移监测与离群烘箱隔离 | 最大值平移指数归一防上下溢、空烘箱零权重排除、离群烘箱自动隔离 |
| `stenter_state_wal` | SQLite WAL 针铗张力版本与检查点存储 | `BEGIN IMMEDIATE` 乐观锁、批次幂等重放、匹布撤回与版本回滚审计 |
| `weft_order_probe` | 六态对拍验证器与流式内存/延迟基准 | 逐条/微批/合批/乱序/分片/掩码 `<=1e-12` 对拍与 `tracemalloc` O(N) 监测 |

顶层编排器 `runner.py` 将当前生效的针铗张力规则版本（`RuleVersionRecord`）同步传播至归一、分片归约、梯度步进及漂移仲裁模块。

## HTTP API 端点说明

服务监听标准库 `ThreadingHTTPServer`，统一使用 `/api/v1/stenter/` 业务前缀并返回 UTF-8 JSON：

- `GET /healthz`：存活探测与当前生效规则版本/代际号。
- `GET /routes`：列出所有已注册路由表。
- `POST /api/v1/stenter/batches`：提交织物门幅与纬斜采样微批（支持 `batch_key` 幂等重放与 `expected_version` 乐观锁校验）。
- `GET /api/v1/stenter/state`：查询当前累积器状态、水位、梯度参数、漂移裁决及最新检查点。
- `GET /api/v1/stenter/audit`：查询 SQLite WAL 规则版本历史、批次状态分布与检查点汇总。
- `POST /api/v1/stenter/rules`：按乐观锁发布新版本针铗张力规则并切换代际。
- `POST /api/v1/stenter/rollback`：回滚至历史规则版本、作废退版代际批次并隔离残留梯度。
- `POST /api/v1/stenter/retract`：按 `lot_id` 撤回迟到或返修匹布的累积贡献；以批次台账重放重算超喂调参与漂移告警，与剔除该缸的整批一致，回执含 `tuning` 恢复调参结论。

## 二期演进预留扩展点

详细设计见 `docs/DESIGN.md` 与 `docs/SPEC.md`，当前架构为后续演进预留了三个低耦合接口：

1. **动态异构微批拼包对齐**：在 `selvedge_pin_ingest` 与 `chamber_shard_fold` 之间插入跨匹布动态长度拼包器，利用规范键多集合哈希保持多匹混排严格等价。
2. **双版本灰度影子回滚隔离**：在 `stenter_state_wal` 与 `overfeed_grad_step` 引入并行影子代际通道，允许在不中断主控参数的前提下对比候选规则梯度漂移。
3. **自适应离群烘箱降权与增量对账快照**：在 `shrink_drift_arbiter` 输出连续降权系数回写至 `overfeed_grad_step`，并在 WAL 周期生成增量对账检查点。

## 可选容器部署

如需通过容器运行 HTTP 服务（宿主机端口 `18455` 映射至容器 `8000`），可执行：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18455/healthz
docker compose down
```
