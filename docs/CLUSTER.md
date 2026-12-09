# Momoku 分布式算力集群与多版本锦标赛指南

`scripts/momoku_cluster.py` 是 Momoku 内置的跨平台分布式评测与锦标赛平台（仅依赖 Python 3.9+ 标准库，无第三方依赖），支持 **Linux / Windows / macOS** 异构 CPU 节点共同执行：

1. **分布式 Pentanomial SPRT**（`stc` / `ltc` / `simplify` / 多线程 `Threads=4` 等），多台节点并行推进同一测试、按连续前缀严格计分并自动早停；
2. **多版本锦标赛**（`round-robin` 循环赛 / `gauntlet` 挑战赛），支持同时评测多个版本、不同线程数（`1T/2T/4T/8T` 扩展性天梯）或不同 NNUE/UCI 参数，实时计算 **Bradley-Terry Elo 排行榜 + N×N 交叉胜率矩阵**；
3. **精简指标同步 + 实时 Web 看板**：仅同步紧凑对局结果指标（~350 B/对），不上传庞大逐手 PV 日志，极低内存/带宽占用，可直接部署在 2 核小型云服务器上。

---

## 一、在调度中心（小服务器）启动 Coordinator

```bash
export MOMOKU_CLUSTER_TOKEN="replace-with-strong-secret"

python3 scripts/momoku_cluster.py server \
  --host 0.0.0.0 \
  --port 8765 \
  --db /opt/momoku-cluster/cluster.db
```

- 浏览器打开 `http://<服务器IP>:8765/` 即可查看实时看板（若未开放公网端口，可用 `ssh -L 8765:127.0.0.1:8765 tencent` 本地转发后打开 `http://127.0.0.1:8765/`）。
- 看板沿用 `match_report_template.html` 深色主题，每 4 秒自动刷新集群节点负载、SPRT LLR/Elo 曲线、Pentanomial 分布与锦标赛排行榜/交叉矩阵。

---

## 二、接入跨平台算力节点（Workers）

每个 Worker 会按任务所需的 `Threads` 自动计算本机并发槽数 `slots = max_threads // job_threads`，并按 OpenBench / Fishtest 规范在本机满物理核负载下实测单核 NPS 自动缩放棋钟 `tc_scale`，保证异构 CPU 公平对齐；若抢占式云主机（Spot VM）被回收，未交卷对局在租约到期后自动重派，零进度丢失。

### Linux 云主机（64 线程 / 32 物理核示例）
```bash
export MOMOKU_CLUSTER_TOKEN="replace-with-strong-secret"
export MOMOKU_NNUE_WEIGHT="/opt/momoku/weights/mix9svqfreestyle_bsmix.bin.lz4"

python3 scripts/momoku_cluster.py worker \
  --server http://129.211.211.114:8765 \
  --name aliyun-epyc-1 \
  --preset linux-nnue-avx512vnni \
  --max-threads 32 \
  --slots 32
```

### Windows 本机（MinGW-w64 GCC + Ninja）
```powershell
$env:MOMOKU_CLUSTER_TOKEN = "replace-with-strong-secret"
$env:MOMOKU_NNUE_WEIGHT = "C:\path\to\mix9svqfreestyle_bsmix.bin.lz4"

python scripts\momoku_cluster.py worker `
  --server http://129.211.211.114:8765 `
  --name win-desktop `
  --preset native `
  --max-threads 8 `
  --slots 8
```

- `--preset auto`（默认）：Windows 自动选 `native`，Linux 自动选 `linux-native`。
- `--local-bin label=/path/to/engine`：可直接映射预编译二进制或外部 UCI 引擎，跳过编译。

---

## 三、提交任务（SPRT / 多版本锦标赛）

### 1. 提交分布式 SPRT（支持单线程或多线程）
```bash
# 单线程留出集 LTC [0, +15]
python3 scripts/momoku_cluster.py submit-sprt \
  --server http://129.211.211.114:8765 \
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
  --server http://129.211.211.114:8765 \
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
python3 scripts/momoku_cluster.py status --server http://129.211.211.114:8765
python3 scripts/momoku_cluster.py cancel --server http://129.211.211.114:8765 --job-id <JOB_ID>
```
