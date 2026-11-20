# cell 文件约定

本文件规定一个 cell 进程与外层脚本、采集 agent 之间的全部约定，适用于两种 cell：

- **py cell**：由 `cell_runner.py` 运行，用完整包里的轮子；
- **bin cell**：由包内二进制 `segcells/<arch>/segcells` 运行，来自只用于测量的分支。

外层脚本 `capture_cells.sh` 不区分两种 cell：启动命令不同，其余步骤相同，包括目录、文件、阶段标记、`go` 握手、挂 perf 和停 perf。约定有改动时同步改这份文件。

## 1. 调用接口

外层脚本按 cell 清单的一行（第 6 节）拼出命令：

```
<程序> <子命令> --cell <cell> --config <config> <args 列> \
    --dir <本次运行的目录> --kit-tok <完整包 kit-tok 目录> --tokenizer <tokenizer.json> \
    --expected <本包的 expected.json> [--iterations <N> --pass-label <标签>]
```

| 部分 | 说明 |
|---|---|
| `<程序>` | `type` 为 `py` 时是 `"$PY" <本包>/cell_runner.py`，`$PY` 是完整包 `kit-tok/.tok_env` 里的解释器；为 `bin` 时是 `<本包>/segcells/<arch>/segcells`，`<arch>` 取 `uname -m`（`aarch64` 或 `x86_64`）。 |
| `<子命令>` | `run`：一次测量运行，遵守第 3–5 节；`calibrate`：预热后计时几遍，写 `calibrate.json`（第 3.8 节），不写 `ready`，不等 `go`，不 drain。 |
| `--cell`、`--config` | 清单的 `cell` 列和 `config` 列。`config` 为 `none` 的 py cell 不加载轮子（A-utf8）。 |
| `<args 列>` | 清单的 `args` 列，原样展开；为 `-` 时不加任何参数。 |
| `--dir` | 一个新目录，或不存在的目录。目录里已有 `cell.pid` 时必须拒绝运行，退出码非零。 |
| `--kit-tok` | 完整包的 `kit-tok` 目录。真实流量文件在其下 `workload/seed0.glm-5.2.prompts`。 |
| `--tokenizer` | GLM-5.2 的 `tokenizer.json`，sha256 为 `19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d`，不符时退出。 |
| `--expected` | 本包的 `expected.json`（第 8 节）。文件里有本 cell 输入名的条目时，预热后核对；不一致就在写 `ready` 之前以非零退出码退出。没有条目时不核对，`measure.json` 里记 `null`。 |
| `--iterations` | 测量循环遍历输入的遍数，只用于 `run`，≥ 1。 |
| `--pass-label` | 只用于 `run`，写进各文件的 `pass` 字段：`pass1`…`pass<k>` 为计数遍，`flame` 为验证遍。 |

外层脚本在第一次运行 bin cell 之前，用 `segcells/<arch>/segcells.sha256`（`sha256sum -c` 格式）核对二进制，不符就停。

## 2. 目录结构

一台机器的一次完整运行：

```
results/cells-<arch>-<主机名>-<YYYYmmdd-HHMMSS>-<外层脚本进程号>/
  cells.tsv                合并后的 cell 清单（第 6 节）
  plan.json                每个 cell 的迭代数
  calibrate/<id>/          校准运行：cell.pid、phases.jsonl、calibrate.json
  calibrate/<id>.log       校准运行的 stdout 和 stderr
  <id>/pass<k>/            第 k 个计数遍（k = 1…3）
  <id>/pass<k>/agent/      留给 agent，cell 进程不读不写
  <id>/pass<k>/runner.log  cell 进程的 stdout 和 stderr（外层脚本重定向）
  <id>/flame/              验证遍，另有外层脚本写的 perf.data、record.log、record.settings、
                           cell.folded、cell.svg、cell.window、composition.json/md
  composition.json/md      全部 cell 的成分
  summary.json/md          每 token 原始计数、差分、核对
  logs/                    外层脚本第 1–5 步的日志，env_before.txt、env_after.txt
```

`<id>` 写成 `<cell>.<config>`，例如 `C-prod.seg-on512`；`cell` 和 `config` 里都不能有 `.`、空白和制表符。

## 3. cell 写的文件

除第 3.8 节外，都写在 `--dir` 里。`ready`、`measure.json`、`exit.json`、`calibrate.json` 先写到同目录的临时文件，再改名为正式文件名，读到的一定是完整文件。

### 3.1 `cell.pid`

进程启动后第一件事写出：py cell 在导入 fastokens 之前写，bin cell 在读输入之前写。内容是十进制进程号加换行。

### 3.2 `phases.jsonl`

每个阶段标记写一行 JSON 对象，以换行结束，对象内不换行。写完立即刷新到文件。

| 字段 | 类型 | 内容 |
|---|---|---|
| `phase` | 字符串 | `setup`、`warmup`、`measure`、`drain`；`calibrate` 子命令只有前两个 |
| `mark` | 字符串 | `START` 或 `END` |
| `mono_ns` | 整数 | `clock_gettime(CLOCK_MONOTONIC)`，纳秒 |
| `epoch_ns` | 整数 | `clock_gettime(CLOCK_REALTIME)`，纳秒 |
| `pid` | 整数 | 进程号 |
| `cell` | 字符串 | `<id>` |
| `pass` | 字符串 | `--pass-label` 的值，`calibrate` 子命令写 `calibrate` |

顺序固定为：`setup START`、`setup END`、`warmup START`、`warmup END`、`measure START`、`measure END`、`drain START`、`drain END`，`mono_ns` 不减。字段顺序和空白不作要求，读的一方按 JSON 解析，或用不依赖字段顺序和空白的匹配（`capture_cells.sh` 的做法）。

### 3.3 标准输出

每个阶段标记同时向标准输出写一行，写完立即刷新：

```
PHASE <phase> <START|END> mono_ns=<整数> epoch_ns=<整数> cell=<id> pass=<标签>
```

另有两行：写出 `ready` 之后的 `READY pid=<进程号> cell=<id> pass=<标签>`，和开始测量之前的 `GO via=<file|timeout> waited_ms=<数> cell=<id> pass=<标签>`。标准输出里其他行的内容不作约定。

### 3.4 `ready` 与 `go`

`warmup END` 之后写 `ready`，内容是 `<进程号> <CLOCK_MONOTONIC 纳秒>` 加换行。然后进程睡眠等待同目录的 `go` 出现：每 10 毫秒左右检查一次，不忙等。`go` 出现、或等满 `CELL_GO_WAIT_S` 秒（第 4 节）后，写 `measure START`，开始测量循环。`go` 由外层脚本或 agent 创建，内容为空。`ready` 写出之前就已存在的 `go` 也算数。

### 3.5 测量窗口

`measure START` 到 `measure END` 之间只运行测量循环，按 `--iterations` 遍历输入，不计时、不算摘要、不写文件。紧挨 `measure START` 之前和 `measure END` 之后读进程 CPU 时间（`CLOCK_PROCESS_CPUTIME_ID`）、主线程 CPU 时间（`CLOCK_THREAD_CPUTIME_ID`）、`getrusage(RUSAGE_SELF)`，以及段缓存计数（有的话）。

### 3.6 `measure.json`

在 `measure END` 之后立即写出，早于 `drain START`。下表是外层脚本和 `postprocess/` 里的脚本要读的字段，都必须有；可以有更多字段。

| 字段 | 内容 |
|---|---|
| `format`、`version` | `"fastokens-cell-measure"`、`1` |
| `id`、`cell`、`config`、`pass` | 同清单和 `--pass-label` |
| `spec` | 对象，至少有 `input`、`pool`、`spin_us`、`op`、`target`、`role`，取值与清单这一行相同 |
| `iterations` | 本次的迭代数 |
| `tokens_per_iteration`、`tokens` | 一遍覆盖的 token 数，以及乘上迭代数的总数。「覆盖的 token」指这一遍处理的文本用同一 tokenizer 编码得到的 id 个数：A-utf8 不分词，取 `expected.json` 里 `prod` 的 token 数；H-call 编码空串，为 0。bin cell 各模式怎么数，写在它自己的 README 里 |
| `calls_per_iteration`、`calls` | py cell 必有：一遍里测量循环调用的次数（`encode`、`encode("")`、取 `.ids` 或 `str.encode` 各算一次），以及总数。bin cell 可以没有 |
| `bytes_per_iteration`、`bytes` | 一遍处理的文本字节数，以及总数 |
| `window` | `start_mono_ns`、`end_mono_ns`（即两个标记的 `mono_ns`）、`wall_ns`、`process_cpu_ns`、`main_thread_cpu_ns`、`cpu_cores`（`process_cpu_ns ÷ wall_ns`）、`minflt`、`majflt`、`nvcsw`、`nivcsw`（窗口内增量） |
| `per_token_ns` | `wall`、`process_cpu`、`main_thread_cpu`：上面三个时间除以 `tokens`；`tokens` 为 0 时为 `null` |
| `per_call_ns` | py cell 必有：同上三个时间除以 `calls` |
| `segcache` | 没有段缓存时为 `null`；有时为 `{"before": {…}, "after": {…}, "delta": {…}}`，`delta` 至少有 `hits`、`misses`、`hit_bytes`、`miss_bytes`、`hit_rate`、`byte_hit_rate`（分母为 0 时为 `null`） |
| `first_pass` | `ids_digest`（第 8 节的算法）、`tokens`、`checks`（对象；有 `--expected` 条目时其中 `matches_expected` 为 `true`，没有时为 `null`） |
| `input` | `sha256`（第 8 节的算法）、`bytes`、`units`（一遍里的调用次数或段数）、`generator`（输入名，与 `spec.input` 相同） |
| `loaded` | `machine`（`uname -m`）、`build`；py cell 另有 `python`、`native_sha256`（`config` 为 `none` 时 `build`、`native_sha256` 为 `null`），bin cell 另有 `binary_sha256`，`python` 写 `null` |
| `threads` | `total`、`pool_workers`（线程名以 `fastokens-` 开头的线程数）、`names` |
| `affinity_cpus`、`hostname` | 可用 CPU 个数、主机名 |
| `go` | `via`（`file` 或 `timeout`）、`waited_ms` |
| `phases` | 已写出的标记：`{"setup": {"START": mono_ns, "END": mono_ns}, …}` |

### 3.7 drain 与 `exit.json`

写完 `measure.json` 后写 `drain START`，忙等 `CELL_DRAIN_S` 秒（循环读单调时钟），写 `drain END`，再写 `exit.json`，退出码 0。drain 只是为了让进程号在 agent 收尾时还在，不计入任何结果；计数必须在读到 `measure END` 时停止。

`exit.json` 的字段：`exit_code`（0）、`id`、`pass`、`pid`、`drain_s`（实际时长）、`drain_target_s`、`end_mono_ns`、`end_epoch_ns`。

异常退出时（任何错误、信号、与 `expected.json` 不符）不写 `exit.json`，退出码非零。没有 `exit.json` 的运行一律判废，即使 `measure.json` 已经写出。

### 3.8 `calibrate.json`

`calibrate` 子命令在 `--dir` 里写 `cell.pid`、`phases.jsonl`（只有 `setup`、`warmup`），预热后循环计时至少 3 秒、至少 1 遍，然后写 `calibrate.json` 并以 0 退出。字段：`format`（`"fastokens-cell-calibrate"`）、`version`、`id`、`cell`、`config`、`per_iteration_s`、`iterations_timed`、`setup_s`、`warmup_s`、`tokens_per_iteration`、`input_sha256`、`ids_digest`、`loaded`。

`cell_runner.py plan` 读全部 `calibrate.json`，同一个 `cell` 名下各 config 用同一迭代数，取 `ceil(CELL_TARGET_S ÷ 各 config 每遍时间的平均)`。

## 4. 环境变量

| 变量 | 默认 | 谁读 | 含义 |
|---|---|---|---|
| `CELL_GO_WAIT_S` | 10 | cell | 写出 `ready` 后等 `go` 的上限秒数，可为小数，0 表示不等 |
| `CELL_DRAIN_S` | 10 | cell | `measure END` 之后忙等的秒数，可为小数 |
| `CELL_TARGET_S` | 25 | `plan`、外层脚本 | 测量窗口的目标秒数 |

py cell 进程在导入 fastokens 之前按清单自己设置 `FASTOKENS_SEGMENT_CACHE`、`FASTOKENS_BPE_THREADS`、`FASTOKENS_SPIN_US`，并清除 `FASTOKENS_INPUT_CACHE`；调用方导出的同名变量被替换，原值记在 `measure.json` 的 `env_replaced`。bin cell 不读这些变量以外的环境来决定测量内容，它的设置全部来自命令行。

## 5. 外层脚本对一次运行做的事

1. 建目录 `<id>/<pass>/` 和其下的 `agent/`，后台启动 cell，标准输出和标准错误写到 `runner.log`；
2. 等 `ready` 出现（上限 `CELL_READY_LIMIT_S`，默认 600 秒），读 `cell.pid`；
3. 挂上工具：计数遍调用 `topdown_attach <pid> <目录>`，验证遍调用 `flamegraph_attach <pid> <目录>`。后者的默认实现启动 `perf record … -k CLOCK_MONOTONIC -p <pid>`，等 `perf.data` 出现后再等 0.5 秒；
4. 创建 `go`；
5. 每 0.05 秒查一次 `phases.jsonl`，出现 `measure END` 时，计数遍调用 `topdown_detach <pid> <目录>`，验证遍调用 `flamegraph_detach <pid> <目录>`（默认实现给 perf 发 SIGINT）；
6. 等 cell 退出，要求退出码为 0 且 `exit.json`、`measure.json` 都在。

两对挂接函数都在 `capture_cells.sh` 开头，调用时环境里有 `CELL_ID`（cell 的 id）和 `CELL_POOL`（`on`/`off`）。agent 的计数写到 `<目录>/agent/counts.csv`，格式是 `perf stat -x,` 的原始输出（不带 `-I`）。验证遍的工具要留下 `<目录>/perf.data`（由 `fold.sh` 折叠）或直接留下 `<目录>/cell.folded`。`CELL_FLAME=0` 时不跑验证遍。

## 6. cell 清单

制表符分隔，第一行是表头。外层脚本把 `cell_runner.py list` 的输出（py cell）和 `segcells/cells.tsv`（bin cell，同样带表头）合并，写进结果目录的 `cells.tsv`。

默认清单之外的 cell 是可选的：py cell 由 `cell_runner.py list --all` 列出，bin cell 写在 `segcells/cells.optional.tsv`（格式相同）。外层脚本在 `CELL_OPTIONAL=1` 时把两者都并进来。A-utf8 只在解释器版本低于 3.10 时列出。

| 列 | 内容 |
|---|---|
| `id` | `<cell>.<config>`，全清单唯一 |
| `type` | `py` 或 `bin` |
| `args` | 子命令和公共参数之外加给程序的参数，空格分隔；没有时写 `-` |
| `cell` | cell 名；同名的 cell 共用一个迭代数 |
| `config` | py cell 为 `base`、`seg-off`、`seg-on<MiB>` 或 `none`（不加载轮子）；bin cell 自定，例如缓存预算写 `seg-on512` |
| `input` | 输入名（第 7 节、第 8 节），也是 `expected.json` 的键 |
| `pool` | `on` 或 `off` |
| `spin_us` | `FASTOKENS_SPIN_US` 的值；默认（50 µs）时留空 |
| `op` | 测量循环做什么：py cell 为 `encode`、`ids`（只取 `.ids`）、`utf8`（`str.encode`）等；bin cell 写模式名 |
| `target` | 目标段，一个或几个段字母连写，例如 `C`、`ABC`（C-prod 的命中路径整体）、`AH`（H-call，每次调用的固定开销） |
| `role` | `dominant`（达标时计数即该段的）、`mixed`（连同成分报告）、`part`（差分成员） |

bin cell 的名字：`E-insert`、`B-split`、`C-hits`、`A-result`、`D-tokenize`（默认），`CE-replay` 和 1 MiB 预算的写入（可选）。`compare.py` 按 `C-hits` 找对表用的 cell，与 `C-prod.seg-on512` 的 C 段比较。

## 7. 真实流量子集

| 项 | 值 |
|---|---|
| 文件 | `<kit-tok>/workload/seed0.glm-5.2.prompts`，由完整包 `gen_workload.sh` 生成并核对，sha256 `95de6fede57aba0287a080714d400a171c27c08aac490cddced68f6c1773ae83` |
| 记录格式 | 一行头 `<client> <key> <字节数>\n`，接着是这么多字节的 UTF-8 提示，再接一个 `\n`；`client` 为 −1 的第一条是预热请求 |
| 取法 | 按文件顺序读，每个客户端各自计数（从 0 起）；遇到第一条 `client ≥ 0` 且计数 ≥ N 的记录就停；`client` 为 −1 的记录不算在子集里。即 `kit-tok/scripts/tok_bench.py` 的 `records(path, per_client=N)` 去掉预热请求 |
| N | 64 |
| 结果 | 1024 条请求（16 个客户端各 64 条），265,119,614 字节，`input.sha256` 为 `47d39237a8afae19af61b97b5e820885db4ab9a89840621fc8e53e9ffa03a40f`；逐条 `encode` 得 71,349,531 个 token，`ids_digest` 为 `2963ad0289ff546fcd6404d55c0d2423` |

结果一行的数在 aarch64 容器里由 `cell_runner.py` 算出。bin cell 用同一子集时应得到同样的 `input.sha256`；它切段、去重后的派生输入用自己的输入名，并记下自己的摘要。

## 8. 摘要算法

- `input.sha256`：SHA-256，按顺序对每个单元写入：单元里的字符串个数（8 字节小端）；然后对每个字符串，写入它的 UTF-8 字节数（8 字节小端）和这些字节。单元是一次调用的输入：`encode` 是一个字符串，`encode_batch` 是一组字符串；bin cell 按它的模式定义单元，写在它的 README 里。
- `first_pass.ids_digest`：BLAKE2b，16 字节输出，无密钥，按顺序对每个结果写入：id 个数（8 字节小端），然后是全部 id（每个 4 字节小端无符号整数）。
- `expected.json`：`{"inputs": {<输入名>: {"input_sha256": …, "ids_digest": …, "tokens_per_iteration": …}}}`。
  - `empty` 是 H-call 的输入（4096 个空串）。
  - `prod-utf8` 是 A-utf8 的条目：`input_sha256` 与 `prod` 相同，`ids_digest` 用同样的算法作用在每条提示的 UTF-8 字节上（字节数，然后是字节），不核对 token 数。
  - `prod-segments` 是 bin cell 的派生输入（它的 README）。

## 9. 改动记录

- 2026-11-10：初版。
- 2026-11-10，第二次：
  - 加 `config` 为 `none`；
  - 加 `calls`、`calls_per_iteration`、`per_call_ns`；`tokens` 为 0 时 `per_token_ns` 为 `null`；
  - 加 `segcells/cells.optional.tsv` 和 `list --all`；
  - 加 `flamegraph_attach/detach` 挂接函数和 `agent/counts.csv`；
  - 加 `expected.json` 的 `empty`、`prod-utf8`、`prod-segments`；
  - 定 bin cell 的默认清单。
