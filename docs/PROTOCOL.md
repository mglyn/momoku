# 引擎协议与可调参数

常用命令：

```text
uci
tuneparams
isready
setoption name Threads value 1
setoption name Hash value 64
setoption name NNUEFile value /path/to/mix9svqfreestyle_bsmix.bin.lz4
setoption name EvalFile value /path/to/momoku-eval.txt
setoption name PolicyFile value /path/to/momoku-policy.txt
ucinewgame
position startpos moves 7,7 7,8
go movetime 1000
go nodes 100000
go depth 12
bench 12
stop
quit
```

- `tuneparams` 以 JSON 输出 [src/search_params.h](../src/search_params.h) 中全部可调参数（含 `default`/`min`/`max`/`step`/`category`），涵盖：
  - **NNUE 控制**：`NNUEValueScale`、`NNUEPruning`、`NNUERazorScale`、`NNUEFutilityScale`、`NNUEMoveCountScale`；
  - **剪枝阈值**：`Razor*`、`Futility*`、`IIR*`、`LMP*`、`TrivialPruneDepth`、`Dispersed*`、`QSearchQuietLimit`；
  - **Aspiration 窗口**：`AspirationMinDepth`、`AspirationDeltaBase`、`AspirationDeltaDiv`；
  - **选点与排序权重**：`PolicySelfWeight`、`PolicyOppWeight`、`History*`、`CounterMoveBonus`、`NNUEPolicyWeight`、`NNUEPolicyMinDepth`，以及 3876 维外部 `EvalFile` / `PolicyFile`。
- 切换权重或参数会自动清空置换表与搜索历史。
