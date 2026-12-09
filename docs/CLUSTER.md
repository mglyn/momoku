# Momoku 分布式算力集群与多版本锦标赛指南

`scripts/momoku_cluster.py` 是 Momoku 内置的跨平台分布式评测与锦标赛平台（仅依赖 Python 3.9+ 标准库，无第三方依赖），支持 **Linux / Windows / macOS** 异构 CPU 节点共同执行：

1. **分布式 Pentanomial SPRT**（`stc` / `ltc` / `simplify` / 多线程 `Threads=4` 等）：按连续前缀增量计分（O(1)/对），租约代次严格防串写；触界后进入 `draining` 排空所有已派出在途任务，确认零崩溃/零超时后再正式发布最终结论；
2. **多版本锦标赛**（`round-robin` 循环赛 / `gauntlet` 挑战赛）：创建时即把 Git ref 锁定为完整 40 位 commit SHA，支持同时评测多个版本、不同线程数（`1T/2T/4T/8T` 扩展性天梯）或不同 UCI 参数，实时计算 **Bradley-Terry Elo 排行榜 + N×N 交叉胜率矩阵**；
3. **精简指标同步 + 实时 Web 看板**：仅同步紧凑对局结果指标（~350 B/对），不上传庞大逐手 PV 日志，极低内存/带宽占用，可直接部署在 1–2 核小型云服务器上。

---

## 一、在调度中心启动 Coordinator（安全默认）

为避免未鉴权接口暴露到公网，`server` 默认**仅监听回环地址 `127.0.0.1`**；若显式监听非回环地址（如内网网卡或 `0.0.0.0`），**必须**通过 `--token` 或环境变量 `MOMOKU_CLUSTER_TOKEN` 配置强密钥，否则服务会拒绝启动。

```bash
export MOMOKU_CLUSTER_TOKEN="replace-with-strong-random-token"

# 推荐 1：仅监听本机回环，通过 HTTPS 反向代理（Nginx/Caddy）或 SSH 隧道访问
python3 scripts/momoku_cluster.py server \
  --host 127.0.0.1 \
  --port 8765 \
  --db /opt/momoku-cluster/cluster.db
```

- **本机通过 SSH 隧道访问看板与提交任务**（无需公网开放明文 HTTP 端口）：
  ```bash
  ssh -N -L 8765:127.0.0.1:8765 user@cluster.example.com
  ```
  随后浏览器打开 `http://127.0.0.1:8765/` 即可查看实时看板；看板沿用 `match_report_template.html` 深色主题，每 4 秒自动刷新。
- **通过 HTTPS 反向代理暴露远程节点接入**：将 `https://cluster.example.com` 反向代理至本机 `http://127.0.0.1:8765`，确保 Bearer Token 全程走 TLS 加密传输。

---

## 二、接入跨平台算力节点（Workers）

每个 Worker 在领取任务后立即启动心跳续租（覆盖首次编译与 NPS 探针阶段），按任务实际生效的 `Threads` 自动计算本机并发槽数 `slots = max_threads // job_threads`，并按 OpenBench / Fishtest 规范在本机满物理核负载下实测单核 NPS 自动缩放棋钟 `tc_scale`，保证异构 CPU 公平对齐；若抢占式云主机（Spot VM）被回收，过期租约自动失效重派，原节点迟到交卷会被租约代次（`lease_epoch`）拦截。

### Linux 节点（通过 HTTPS 反代或 SSH 隧道）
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

### Windows 本机（MinGW-w64 GCC + Ninja）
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

- `--preset auto`（默认）：Windows 自动选 `native`，Linux 自动选 `linux-native`。
- `--local-bin label=/path/to/engine`：仅用于显式外部引擎任务（建单时通过 `--base-sha256`/`--cand-sha256` 或锦标赛 `sha256=<64-hex>` / `sha256:<Platform/Arch>=<64-hex>` 绑定允许的二进制摘要）；**不会**覆盖 Git commit 锁定任务。

---

## 三、提交任务（SPRT / 多版本锦标赛）

### 1. 提交分布式 SPRT（支持单线程或多线程）
```bash
# 留出集 LTC [0, +15]，4 线程评测（--base-opt/--cand-opt 中不得与 --threads 冲突）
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
