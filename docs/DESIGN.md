# 系统架构与数值稳定性设计 (`docs/DESIGN.md`)

## 1. 模块依赖有向无环图（DAG）

`src/stenter_weft_accum/` 严格划分为 7 个物理隔离的领域子包与顶层编排入口，依赖方向单向向下，杜绝循环引用与跨模块私有穿透：

```text
Layer 0: selvedge_pin_ingest      stenter_state_wal
               │                        │
Layer 1:       └────► weft_skew_scaler ◄┘
                           │
Layer 2:              chamber_shard_fold
                       │            │
Layer 3:   overfeed_grad_step   shrink_drift_arbiter
                       │            │
Layer 4:               weft_order_probe
                           │
Top:         runner.py -> http_api.py / cli.py
```

所有跨模块导入仅访问目标子包的公开门面（`__init__.py`、`contracts.py`、`service.py`）。

## 2. 批不变核心机制

### 2.1 规范键与因果事件水位
印染定型机多个烘箱采集的传感器帧以 `(lot_id, chamber_idx, seq_no)` 作为规范主键。`SelvedgePinIngestor` 执行严格因果水位围栏：所有 `event_ts_ms > watermark_ms` 的未来帧进入有界环形延迟队列，严禁泄露至当前批次的中心矩统计或梯度更新；当水位单调前移时再按序释放。接布缝（`is_seam_pad`）、空针脱铗（`is_pin_drop`）、非有限值（`NaN`/`Inf`）及负门幅哨兵值全部置为 `active=False` 且清零数值字段，确保掩码帧贡献恒为 0。

### 2.2 高基线抗相消中心矩与可合并桶
当门幅绝对坐标带有极大基线偏移（例如 `10^8 + 0.01 mm`）时，直接展开二阶平方差会产生严重精度丢失。`weft_skew_scaler` 对每个烘箱桶选取与排列顺序无关的最小有效值作为平移锚点，在高精度十进制上下文（34 位有效数字）下计算平移后偏移和与二阶中心矩，并在分片合并阶段使用并行中心矩组合公式，保证逐条拆分、微批切片、乱序重排与整批处理的均值与标准差误差 `< 1e-12`。对零方差烘箱及空烘箱显式触发保护标记，避免除零与 `NaN`。

### 2.3 `10**8` 定点整型微累积与精确匹布撤回
浮点加法不满足结合律，是微批/多烘箱分片数值漂移的根源。`chamber_shard_fold` 将每个有效残差按 `ROUND_HALF_EVEN` 量化为 `10**8` 倍整数，使跨分片合并满足严格交换律与结合律：
- 标量统计：`valid_count`、`width_scaled_sum`、`skew_scaled_sum`、`width_sq_scaled`、`skew_sq_scaled`、`cross_scaled`、`tension_scaled_sum` 均以任意精度整型累加。
- 集合摘要：将每个有效规范键的 128 位 `blake2b` 整数在模 `2**128` 环上累加，实现 O(1) 空间占用、顺序无关且完全可逆的 `parity_digest`。
- 迟到匹布撤回：按 `lot_id` 撤回时，不再做“就地整型减法”，而是以 WAL 批次台账中该批次的存活明细为依据，按 `lot_id` 切片重算并合并（每片独立锚点，合并与整批严格等价），从而让撤回后的中心矩、漂移告警与“整批剔除该缸”完全一致，且对同一 `lot_id` 重复撤回幂等、可跨进程重启复用。

### 2.3.1 撤回后的调参恢复（系统自主决策）
撤回会改变超喂/扩幅梯度与漂移裁决，因此服务端按以下顺序决定是否立即恢复调参：
1. 若仍有因果未来帧滞留在延迟队列（`awaiting_deferred_frames`），暂停提交步进；待水位前移、滞留帧落盘后再恢复。
2. 若台账中仍存在未结算批次（`awaiting_unsettled_batches`），同样暂停，避免重复计入。
3. 否则立即以存活明细重放步进（`reconciled_stable`）。
暂停期间新批次仍入账，但以 `commit_held` 标记延迟提交；恢复时按入账序号仅对每个 `commit_held` 批次提交一次。该决策写入 `generation_baselines` 并随 `retract` 回执的 `tuning` 字段返回。

### 2.4 微批梯度累积与代际状态隔离
`overfeed_grad_step` 在整型域累计微批超喂梯度与扩幅梯度，仅在提交步进时统一除以 `accum_valid_count`、叠加 L2 权重衰减、按活跃规则的 `clip_norm` 执行范数限幅，并按逆平方根步长衰减更新控制参数。一旦规则版本切换或发生退版，`generation_id` 单调递增，步进器自动清空未提交的旧代际微批梯度，并在回滚时恢复目标版本检查点参数，阻断旧代际梯度污染。

### 2.5 极端得分防上下溢漂移仲裁
`shrink_drift_arbiter` 在计算多烘箱漂移权重前先过滤空烘箱（权重恒为 `0.0`），再对活跃烘箱得分除以温度后减去最大得分执行指数归一，即使面对 `+10^4` 或 `-10^4` 极端得分也不会触发溢出或全零下溢 `NaN`，活跃烘箱权重之和严格保持 `1.0`。

## 3. SQLite WAL 持久化与并发一致性

`stenter_state_wal` 维护 `stenter_rules`、`chamber_batches`、`weft_checkpoints`、`batch_ledger`、`generation_baselines` 与 `retracted_lots` 表，文件模式下启用 `WAL` 日志与外键约束。所有写入操作包裹在 `BEGIN IMMEDIATE` 事务内，通过 `expected_version` / `expected_generation` 乐观锁防止并发换版写穿；重复提交相同 `batch_key` 时返回 `duplicate_replay=True` 且不重复累加梯度。`batch_ledger` 持久化每个微批的规范明细、结算状态与 `commit_held` 标记，进程中断后重放该台账即可恢复未结算布缸；`generation_baselines` 记录每代重放起点（超喂/扩幅参数与步数），使撤回与崩溃恢复都从同一确定起点重算。

## 4. 二期演进预留钩子

1. **动态异构微批拼包对齐**：可在 `SelvedgePinIngestor` 输出端扩展变长拼包调度器，将短匹布与长匹布按烘箱热度打包为统一微批槽位，借助现有掩码位与整型归约保持零误差。
2. **双版本灰度影子回滚隔离**：`StenterStateWALStore` 的 `generation_id` 与 `OverfeedGradStepper.isolate_generation` 已将规则参数与代际解耦，后续可增加 `shadow_generation_id` 轨道，在不影响主控制参数的前提下评估候选张力规则。
3. **自适应离群烘箱降权与增量对账快照**：`ShrinkDriftArbiter` 已产出逐烘箱稳定权重与隔离集合，二期可将非隔离烘箱的反漂移置信权重注入 `ChamberShardFolder` 的加权整型累积路径，并定期写入增量对账检查点。
