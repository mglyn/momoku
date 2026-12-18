# Momoku 分布式算力集群与多版本锦标赛指南

`scripts/momoku_cluster.py` 是 Momoku 内置的跨平台分布式评测与锦标赛平台（仅依赖 Python 3.9+ 标准库，无第三方依赖），支持 **Linux / Windows / macOS** 异构 CPU 计算节点共同执行：

1. **分布式 Pentanomial SPRT**（`stc` / `ltc` / `simplify` / 多线程 `Threads=4` 等）：按连续前缀游标增量计分（O(1)/对），租约代次（`lease_epoch`）防串写；触界后进入 `draining` 对账所有在途及历史过期租约，确认零崩溃/零超时后再正式发布最终结论；
2. **多版本锦标赛**（`round-robin` 循环赛 / `gauntlet` 挑战赛）：遵循 Stockfish Fishtest / OpenBench 的不可变建单原则，创建时即锁定全部参赛版本的完整 40 位 Git commit SHA 与唯一 NNUE 权重 SHA-256，支持同时评测多版本、不同线程数（`1T/2T/4T/8T` 扩展性天梯）或不同 UCI 参数，实时计算 **Bradley-Terry Elo 排行榜 + N×N 交叉胜率矩阵**；
3. **精简指标同步、异常告警与实时 Web 看板**：仅同步紧凑对局结果指标（~350 B/对）及异常局棋谱切片（`blunder_to_mate` / `deep_blunder_to_mate` / `phantom_win` / `eval_cliff` / 按有效时控缩放的 `low_clock`），支持离线计算节点清理与 `draw_grace` / `standard_rule` / `renju_rule` 能力协商，支持 `freestyle`、`standard`（长连不胜）与 `renju`（黑方禁手 + 黑白双权重）规则任务及单节点多权重混跑，极低内存/带宽占用，可直接部署在 1–2 核小型云服务器上。

---

## 一、在协调器服务器上启动 Coordinator（安全默认）

为避免未鉴权接口暴露到公网，`server` 默认**仅监听协调器服务器的回环地址 `127.0.0.1`**；若显式监听非回环地址（如内网网卡或 `0.0.0.0`），**必须**通过 `--token` 或环境变量 `MOMOKU_CLUSTER_TOKEN` 配置强密钥，否则服务会拒绝启动。

```bash
export MOMOKU_CLUSTER_TOKEN="replace-with-strong-random-token"

# 推荐 1：仅监听协调器服务器回环地址，通过 HTTPS 反向代理（Nginx/Caddy）或 SSH 隧道访问
python3 scripts/momoku_cluster.py server \
  --host 127.0.0.1 \
  --port 8765 \
  --db /opt/momoku-cluster/cluster.db
```

- **从管理端（开发机）通过 SSH 隧道访问看板与提交任务**（无需在协调器服务器公网开放明文 HTTP 端口）：
  ```bash
  ssh -N -L 8765:127.0.0.1:8765 user@cluster.example.com
  ```
  随后在管理端浏览器打开 `http://127.0.0.1:8765/` 即可查看实时看板；看板沿用 `match_report_template.html` 深色主题，每 4 秒自动刷新。
- **通过 HTTPS 反向代理暴露远程计算节点接入**：在协调器服务器上将 `https://cluster.example.com` 反向代理至 `http://127.0.0.1:8765`，确保 Bearer Token 全程走 TLS 加密传输。

---

## 二、接入跨平台计算节点（Workers）

每个计算节点在领取任务后立即启动心跳续租（覆盖首次编译与 NPS 探针阶段），按任务实际生效的 `Threads` 自动计算该节点的并发槽数 `slots = max_threads // job_threads`，并按 OpenBench / Fishtest 规范在该节点满负载下实测单核 NPS 自动缩放棋钟 `tc_scale`，保证异构 CPU 公平对齐；默认编译并发 `--build-jobs` 同样遵守 `--max-threads` 预算。待确认的对局结果与故障记录会按协调器地址隔离持久化至 `<work-dir>/pending_submits/<server_key>/`，直至协调器确认收讫。

### Linux 计算节点（通过 HTTPS 反代或 SSH 隧道）
```bash
export MOMOKU_CLUSTER_TOKEN="replace-with-strong-random-token"
export MOMOKU_NNUE_WEIGHT="/path/to/mix9svqfreestyle_bsmix.bin.lz4"

python3 scripts/momoku_cluster.py worker \
  --server https://cluster.example.com \
  --name linux-worker-1 \
  --preset auto \
  --max-threads 32 \
  --slots 32
```

### Windows 计算节点（MinGW-w64 GCC + Ninja）
```powershell
$env:MOMOKU_CLUSTER_TOKEN = "replace-with-strong-random-token"
$env:MOMOKU_NNUE_WEIGHT = "C:\path\to\mix9svqfreestyle_bsmix.bin.lz4"

python scripts\momoku_cluster.py worker `
  --server https://cluster.example.com `
  --name win-desktop `
  --preset native `
  --max-threads 8 `
  --slots 8
```

- `--preset auto`（默认）：Windows 节点自动选 `native`，Linux 节点自动选 `linux-native`。
- `--nnue`（可重复传多个权重路径）、`--nnue-black`/`--nnue-white` 或 `--nnue-dir DIR`：支持单节点同时挂载 Freestyle、Standard 与 Renju 黑白双权重等多份 Mix9SVQ 权重（也可设置 `MOMOKU_NNUE_WEIGHT` / `MOMOKU_NNUE_STANDARD_WEIGHT` / `MOMOKU_NNUE_RENJU_BLACK_WEIGHT` + `MOMOKU_NNUE_RENJU_WHITE_WEIGHT`），按任务锁定的 `nnue_sha256` 或 `(nnue_black_sha256, nnue_white_sha256)` 自动匹配，无需为切换规则重启 Worker。
- `--local-bin label=/path/to/engine`：仅用于显式外部引擎任务（建单时通过 `--base-sha256`/`--cand-sha256` 或锦标赛 `sha256=<64-hex>` / `sha256:<Platform/Arch>=<64-hex>` 绑定允许的二进制摘要）；**不会**覆盖 Git commit 锁定任务。
- `--adopt-legacy-spool`：若从旧版无隔离目录升级且 `<work-dir>/pending_submits/*.json` 存在未提交的历史故障记录，启动时会打印告警；指向原协调器并显式加上 `--adopt-legacy-spool` 即可安全迁移并重传。

---

## 三、提交任务（SPRT / 多版本锦标赛）

所有 NNUE 任务在建单时**强制锁定唯一权重 SHA-256**（单权重通过 `--nnue-sha256`、`--nnue PATH` 或 `MOMOKU_NNUE_WEIGHT` / `MOMOKU_NNUE_STANDARD_WEIGHT`；Renju 双权重通过 `--nnue-black`/`--nnue-white`、`--nnue-black-sha256`/`--nnue-white-sha256` 或 `MOMOKU_NNUE_RENJU_BLACK_WEIGHT` + `MOMOKU_NNUE_RENJU_WHITE_WEIGHT` 自动计算；经典评估请传 `--no-nnue`），且禁止在 `--base-opt`/`--cand-opt` 或参赛者 `opts` 中覆写 `NNUEFile`/`NNUEBlackFile`/`NNUEWhiteFile` 或 `Rule`（规则统一通过顶层 `--rule {freestyle,standard,renju}` 指定）。滚动升级多规则集群时，**请先升级 Coordinator，再升级 Worker 与提交端，且在创建 Standard / Renju 任务后请勿将同一 SQLite 数据库回滚交由旧版 Coordinator 接管**（SQLite 触发器会阻止旧版 Coordinator 写入缺失规则的结果，新版启动时也会复核非 Freestyle 任务的已提交结果并自动将受污染任务标为 `INVALID`）；提交 `--rule standard` 前客户端会通过 `/api/health` 协商 `standard_rule` 能力，提交 `--rule renju` 或双权重任务前还会协商 `renju_rule` 能力并核验建单响应回显的规则，避免旧版 Coordinator 静默降级。

### 1. 提交分布式 SPRT（支持单线程或多线程）
```bash
export MOMOKU_NNUE_WEIGHT="/path/to/mix9svqfreestyle_bsmix.bin.lz4"

# 留出集 LTC [0, +8]，4 线程评测（--base-opt/--cand-opt 中不得与 --threads 冲突，且不得覆写 NNUEFile）
python3 scripts/momoku_cluster.py submit-sprt \
  --server https://cluster.example.com \
  --name "smp-fix vs master (LTC 4T)" \
  --preset ltc \
  --base-ref origin/master \
  --cand-ref feat/lazy-smp \
  --threads 4 \
  --hash-mb 64
```

### 2. 提交多版本锦标赛 / 多线程扩展性天梯
```bash
export MOMOKU_NNUE_WEIGHT="/path/to/mix9svqfreestyle_bsmix.bin.lz4"

# 4 支配置循环赛（1T / 2T / 4T / 8T 扩展性天梯）
python3 scripts/momoku_cluster.py submit-tournament \
  --server https://cluster.example.com \
  --name "Lazy SMP 线程扩展性天梯 (10+0.1)" \
  --format round-robin \
  --participant "master-1T|origin/master|Threads=1,Hash=64" \
  --participant "smp-2T|feat/lazy-smp|Threads=2,Hash=64" \
  --participant "smp-4T|feat/lazy-smp|Threads=4,Hash=64" \
  --participant "smp-8T|feat/lazy-smp|Threads=8,Hash=128" \
  --pairs-per-matchup 100 \
  --mode clock --tc 10+0.1 --openings ltc
```

### 3. 查询与取消
```bash
python3 scripts/momoku_cluster.py status --server https://cluster.example.com
python3 scripts/momoku_cluster.py cancel --server https://cluster.example.com --job-id <JOB_ID>
```

---

## 四、分布式异步 SPSA、自动晋级流水线与弹性算力支持

集群支持多节点协同执行参数调优与连续验证（适用于多台本地主机或按需扩缩容的云端计算节点）：

### 1. 分布式零屏障异步 SPSA（`submit-spsa`）
- 支持多台 Worker 同时对同一组 `SearchParams` 执行无屏障（lock-free）微批次 SPSA 调参：每次领单时 Coordinator 基于最新 $\theta$ 实时生成 Rademacher 扰动，Worker 完成微批次（如 `--pairs-per-batch 2`）后即刻回传更新；
- Coordinator 内置 **Polyak-Ruppert 尾段均化**（默认后 25% 更新），Web 看板实时展示参数归一化收敛曲线、尾段均值/标准差与一键复制的 C++ `SearchParams` 代码片段；
- **防刷分与一致性护栏**：建单时对开局内容执行 D4 对称去重校验，严格禁止使用任何留出集 `ltc*` 或盲测开局库；收尾阶段复用 `draining` 租约对账机制，维持零崩溃/零超时契约。

```bash
# 对指定参数执行分布式异步 SPSA，完成后自动以尾段均化参数触发 STC -> 留出集 LTC 验证
python3 scripts/momoku_cluster.py submit-spsa \
  --server https://cluster.example.com \
  --name "Renju 150ms SPSA" \
  --rule renju \
  --engine-ref origin/master \
  --nnue-black /path/to/renju_black.bin.lz4 \
  --nnue-white /path/to/renju_white.bin.lz4 \
  --params NNUEValueScale,NNUERazorScale,NNUEFutilityScale,NNUEMoveCountScale,NNUEPolicyWeight,PolicyLmrBias \
  --mode movetime --movetime 150 --hash-mb 16 \
  --pairs-per-batch 2 --total-batches 2000 \
  --auto-stc --auto-ltc
```

### 2. 自动晋级流水线与批量排队（`--auto-ltc` / `submit-batch`）
- **SPRT 自动晋级**：`submit-sprt --preset stc --auto-ltc ...` 在 STC 达成 `H1_ACCEPTED` 时幂等生成留出集 LTC 任务（优先级 `+1`）；`H0_REJECTED`/`INCONCLUSIVE`/`INVALID` 绝不触发下游晋级；
- **批量实验队列**：通过 JSON 清单一次性校验并入队多组 SPSA / SPRT / 锦标赛任务：
  ```bash
  python3 scripts/momoku_cluster.py submit-batch \
    --server https://cluster.example.com \
    --manifest campaign.json \
    --dry-run   # 预校验提交载荷后再去掉 --dry-run 正式入队
  ```

### 3. 高核利用率、掉线快回收与队列空闲通知
- **连续槽位补给**：多槽位 Worker（`slots > 1`）通过 `/api/health` 协商 `only_job_id` 能力后，在单槽位空闲时自动持续补领同任务，消除高核心数节点批次长尾空闲；
- **失联节点租约快回收**：`server --heartbeat-reclaim-s 180`（默认 180 秒，设 `0` 关闭）自动回收长时间无心跳节点在 `running` 任务上的租约（`draining` 终审阶段保持严格 TTL 对账）；
- **队列空闲提醒与自动退出**：
  - Web 看板顶部在 `ALL_IDLE` 且仍有在线节点时展示队列清空提示条与槽位利用率；
  - `server --notify-webhook <URL> --notify-format generic|feishu|dingtalk` 在任务终结（`JOB_FINISHED`）与全队列清空（`FLEET_ALL_IDLE`）时发送 Webhook 通知；
  - Worker 可选 `--idle-exit-seconds N` 在队列连续空置 N 秒后刷盘并优雅退出。
