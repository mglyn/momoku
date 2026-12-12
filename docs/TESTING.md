# 对局、调优与 PR 验证

以下命令均在仓库根目录运行。

贡献者或 Coding Agent 可直接阅读 [docs/TUNING_GUIDE.md](TUNING_GUIDE.md)（覆盖搜索性能、剪枝、选点、NNUE 阈值、数据库/时间管理、VCF 六大方向实战指南）、[AGENTS.md](../AGENTS.md) 与 [.agents/skills/tune-momoku/SKILL.md](../.agents/skills/tune-momoku/SKILL.md)，使用零依赖跨平台 CLI [scripts/momoku_tune.py](../scripts/momoku_tune.py) 完成全流程：

```bash
# 1. 全量验证（编译 + 单元测试 + NNUE 回归 + 协议冒烟 + 确定性 bench + ASan/UBSan）
python3 scripts/momoku_tune.py verify --preset linux-nnue-avx2 --asan --output /tmp/verify.json

# 2. Stockfish 风格确定性 bench（固定深度输出总节点数与签名）
python3 scripts/momoku_tune.py bench --engine build/cmake/linux-nnue-avx2/bin/release/momok_0.0.9_nnue_release --depth 12 --nnue /path/to/mix9svqfreestyle_bsmix.bin.lz4

# 3. 成对交替 A/B 测速（纯性能优化 [perf] 必须保证 bench 签名一致且 NPS 为正）
python3 scripts/momoku_tune.py bench-ab --base /tmp/base_bin --cand build/cmake/linux-nnue-avx2/bin/release/momok_0.0.9_nnue_release --rounds 9 --depth 14 --nnue /path/to/mix9svqfreestyle_bsmix.bin.lz4

# 4. SPSA 自动参数调优（支持 pruning / ordering / aspiration / nnue 分类或任意参数子集，仅用 STC 集）
python3 scripts/momoku_tune.py spsa --engine build/cmake/linux-nnue-avx2/bin/release/momok_0.0.9_nnue_release --category pruning --iterations 40 --pairs-per-iter 8 --output /tmp/spsa

# 5. 两阶段 Pentanomial SPRT 对局验证（与 Stockfish Fishtest 对齐的棋钟：STC 10+0.1 -> 严格留出 LTC 60+0.6，按本机 NPS 自动缩放时控）
python3 scripts/momoku_tune.py match --preset stc --base /tmp/base_bin --cand build/cmake/linux-nnue-avx2/bin/release/momok_0.0.9_nnue_release --output /tmp/stc
python3 scripts/momoku_tune.py match --preset ltc --base /tmp/base_bin --cand build/cmake/linux-nnue-avx2/bin/release/momok_0.0.9_nnue_release --output /tmp/ltc

# 5b. 独立审计（逐局按原始落子重新裁判、重算 Pentanomial/LLR/Elo、校验种子开局排程与停止规则，固定节点模式下抽样用同一哈希二进制重下对局）
python3 scripts/momoku_tune.py verify-games --dir /tmp/stc --replay 16

# 6. 红线审计 + 生成标准 PR 描述
python3 scripts/momoku_tune.py pr-check --base-ref origin/master --verify-report /tmp/verify.json --stc-report /tmp/stc/report.json --ltc-report /tmp/ltc/report.json --output /tmp/pr_body.md

# 7. 维护者权威复验（在隔离 worktree 中用私有盲测集复跑 bench-ab + LTC SPRT，并可 --comment 回帖到 PR）
python3 scripts/momoku_tune.py review-pr --pr <PR编号> --workers 16 --comment
```

每次 `match --output <dir>` 都会生成可审计证据：`games.jsonl`（每盘完整落子 + 每手深度/评分/节点/耗时/PV）、`report.json`、`audit.json`，以及**单文件交互式 `report.html`**（浏览器直接打开，无需联网）：LLR 轨迹与 Elo ± 95% CI 收敛曲线、Pentanomial 与分执色战绩、双方搜索遥测对比、**战术与统计异常告警**（短步漏杀 `blunder_to_mate`、深层视野跳变 `deep_blunder_to_mate`、虚报必胜 `phantom_win`、评估断崖 `eval_cliff` 与按有效时控缩放的低时钟预警 `low_clock`）、审计清单、可复现哈希，以及参考 [momolab](https://github.com/mglyn/momolab) 画法的 15×15 棋盘逐手回放（PV 预测、评分曲线点击跳转、按 WW/LL 筛选）。正式比赛期间写逐局日志和配对进度，结束后生成全量回放。需要边下边看时，可给 `match` 加 `--live-report`，独立进程最多每 5 秒刷新一次；进程与引擎共享同一 CPU 配额。

真实棋钟从裁判发送 `go` 计到其读管道线程观察到 `bestmove`。每步另记队列派发延迟 `dispatch_ms`。同一开局仍换色两盘，先后手顺序按配对编号交替；v3 按预排编号连续入样，首次满足最小样本数且触界时停止计分。

默认先检查本手是否五连获胜。若对局仍在进行，从第 100 手起，只要最近连续 8 手的实际着法都带有精确评分且 `|score| <= 20 cp`，即按评分判和。缺分、`upperbound`、`lowerbound` 或超出阈值都会清零连续计数。第 140 手为非决胜局面的软判和上限；若已进入确证杀棋或确认大优（默认 `--draw-grace-cp 300`），则自动延缓判和（确证杀棋持续至终局，非杀棋大优最高宽限至 `--draw-grace-max-ply 180`）。`verify-games` 按开赛规则逐局核验。

在途完成的额外配对保存在 `unscored.jsonl`，其中的故障也会使整场无效。超时或审计失败返回非零退出码。调查时保留原目录并核对 `audit.json`，复测使用新目录。旧版棋谱继续按原规则复审。

仓库内置两份完全互斥（D4 对称去重）的冻结平衡开局库，均由 [scripts/openings/build_books.py](../scripts/openings/build_books.py) 从五类公开来源构建（Gomocup 2016–2025 官方开局、26 标准开局 + 第五手打点、Swap1 一手交换平衡点、Rapfi 深搜均势集 `rapfi-balanced-29-v1` 及 Rapfi `opengen` 均势补全），全部经 **Rapfi Mix9SVQ 100 万 + 400 万节点双档复核**（评分 `±60` 以内、漂移 `≤45`）后按相同配比分层切分：
- `bench/openings/stc_tune_256.json`（**2,048 个开局**，文件名沿用旧称以保持兼容，仅用于 STC 初筛与 SPSA 调参）；
- `bench/openings/ltc_validate_256.json`（**1,024 个留出开局**，文件名沿用旧称以保持兼容，仅用于最终 LTC / `simplify` 验收，严禁用于调参）；
- 仓库外还配有同源互斥的私有盲测开局库（默认读取 `MOMOKU_PRIVATE_OPENINGS` 或 `../data/momoku-private/blind_review_256.json`，由 `build_books.py` 或 `make-private-book` 生成），配合 `.github/CODEOWNERS` 与 `review-pr` 把关最终合入。
