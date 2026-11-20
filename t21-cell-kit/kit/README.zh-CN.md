# fastokens 0.3.4 按段 cell 测量包

## 1. 目标

找出 fastokens 编码在 ARM 与 x86 上差得最多的段，并给出原因。

本包配合已经装好的 `dist-034-cpu-kit`（下称完整包）使用，把一次 `encode` 拆成若干个 cell：

- 每个 cell 是一个新进程，用专门构造的负载让 `encode` 的某一段在测量窗口里占进程周期的大部分，窗口约 25 秒。
- 窗口里按进程计数的事件（`perf stat`、top-down）因此可以直接当作这一段的计数，并给出火焰图。
- 做不到支配的段，由另一个只用于测量的二进制单独测（第 3.3 节）。

分析分三步（第 8 节）：

1. 对完整包已有的火焰图归类，按段排出 ARM − x86 之差，确定差在哪一段；
2. 看这一段对应的 cell 在两台机器上的三因子（每 token 指令数、每指令周期、有效频率）和 top-down，判断为什么差；
3. 对热点函数做 `perf annotate` 和两种架构的反汇编对照。

这一版只测单线程：全部 cell 关闭线程池（`FASTOKENS_BPE_THREADS=1`），多线程以后再加。两台机器用同一个 Python 版本。

top-down 采集由使用方的采集 agent 加入：本包留出挂接函数和文件约定（第 7 节，全文在 `CONTRACT.zh-CN.md`），自身不做 top-down。

本包不改 fastokens 的源码和轮子，也不改完整包里的任何文件。驱动程序 `cell_runner.py` 和二进制 `segcells` 都不调用 perf；凡是调用 perf 的步骤，都在 `capture_cells.sh` 和 `postprocess/` 里。

## 2. 包里的文件

| 文件 | 作用 |
|---|---|
| `capture_cells.sh` | 全流程脚本，两种架构共用，一条命令跑完：前置核对、校准、各遍、折叠、核对成分、汇总。开头是两对挂接函数（第 7.1 节）。 |
| `cell_runner.py` | py cell 的驱动程序。一次运行一个 cell，遵守文件约定。另有三个子命令：`list`（cell 清单）、`calibrate`（计时几遍）、`plan`（定迭代数）。只用 Python 标准库和 fastokens。 |
| `segcells/` | bin cell：两种架构的程序 `segcells/<arch>/segcells`、它的 sha256 和 BUILD_ID，默认清单 `cells.tsv`，可选清单 `cells.optional.tsv`，说明 `README_segcells.zh-CN.md`。 |
| `CONTRACT.zh-CN.md` | cell 文件约定的全文：调用接口、目录结构、各文件的字段、阶段标记、环境变量、清单格式、真实流量子集、摘要算法。 |
| `expected.json` | 每种输入的 sha256、第一遍摘要和每遍 token 数。cell 在预热时核对，不一致就在测量前退出。 |
| `postprocess/fold.sh` | 把验证遍的 `perf.data` 折叠成调用栈并画火焰图，只保留测量窗口内的样本。在采集的那台机器上运行。 |
| `postprocess/classify_cell.py` | 每个 cell 的成分：各段占全部线程周期的比例和判定、A 段内部表、F 与 H 的释放、编码外份额报警。 |
| `postprocess/compare.py` | 每 token 原始计数、三因子、每千指令事件、扣除每次调用开销、两机对照。读驱动的 `measure.json` 和 agent 写的 `counts.csv`。 |
| `postprocess/rank_segments.py` | 第一步：对两台机器的 kit-tok 火焰图归类，按段排出 ARM − x86 之差 Δ_s。 |
| `postprocess/classify_segments.py` | 按调用栈把样本归到 A–G 段的归类脚本（sha256 `ea198784…`），上面两个脚本用它的归段规则。 |
| `postprocess/annotate.sh` | 第三步：对一个 cell 验证遍的热点符号做 `perf annotate`。在采集的那台机器上运行。 |
| `postprocess/disasm.sh` | 第三步：从两种架构的轮子里取同一个函数反汇编，比指令数、向量宽度、原子指令。 |
| `MANIFEST.sha256` | 以上文件的 sha256。 |

## 3. 做了什么：段与 cell

### 3.1 段

段的定义：

| 段 | 内容 |
|---|---|
| A 入口与字符串 | Python 调用进入、UTF-8 转换、建结果数组、建 Encoding 对象、截断与后处理、`encode_pipeline` 自身 |
| B 附加 token 切分 | 找出附加 token 的位置并切段 |
| C 命中路径 | 段缓存的指纹与查找、原文比对、拷出 id |
| D 未命中的分词 | 扫描和 BPE |
| E 未命中的写入 | 段缓存的写入、换代、丢旧代 |
| F 结果列表 | 建 Python 的 `ids` 列表，以及释放它 |
| G 线程池 | 这一版不测 |
| H 编码外 | 编码调用以外：解释器、驱动循环、释放 Encoding 对象 |

A 段又分三块，因为它们的成因和修法各不相同：

- **A-1 UTF-8 转换**：abi3 轮子在 Python 3.9 上把每个输入复制两次（`PyUnicode_AsUTF8String` 建一个 bytes，再拷进 Rust 的 String）；3.10 以上直接读取，零拷贝。
- **A-2 建结果数组**：每次 encode 分配两个全零数组 `type_ids`、`special_tokens_mask`（各 4 字节 × token 数），绑定层逐个检查它们是否全零后丢弃。GLM 的后处理不加 token，两个数组永远全零。
- **A-3 胶水与建对象**：`encode_pipeline` 自身、每段的拷贝、建 `PyEncoding` 对象。

### 3.2 py cell（默认 6 个）

角色：

- **支配**：成分核对达标（≥ 80%）时，计数就是该段的；
- **混合**：计数连同成分表一起报告。

| cell | 配置 | 输入 | 测量循环 | 目标段 | 角色 | 为什么目标段占大部分 | 与生产的差别 |
|---|---|---|---|---|---|---|---|
| B-dense | seg-off | `dense` | `encode` | B | 支配 | 输入只由附加 token 组成，没有文本段，C、D、E 为零 | 生产里附加 token 稀疏，B 以逐字节扫描为主；生产密度的 B 由 bin cell `B-split` 测 |
| C-prod | seg-on512 | `prod` | `encode` | 命中路径整体（A+B+C） | 混合 | 预热后全部段都在缓存里，窗口内没有 D 和 E | 输入就是生产流量；每次命中都伴随 A-2 和 B 的扫描，C 自身约占三分之一，纯净的 C 由 `C-hits` 测 |
| D-prod | seg-off | `prod` | `encode` | 未命中路径整体（A+B+D） | 混合 | 不开缓存，每段都分词 | 生产里 ≥ 64 KiB 的新段分块进线程池，这里全在主线程；纯净的 D 由 `D-tokenize` 测 |
| F-main | seg-off | `prod` | 取 `.ids` | F | 支配 | 预热时把子集编码一遍并留住全部 Encoding；窗口里只循环取 `.ids` 再丢弃，即只建列表和释放列表 | 生产里 ≥ 65,536 个 id 的结果由线程池在编码内预建；这里线程池关，取 `.ids` 时在主线程建 |
| H-call | seg-off | `empty` | `encode("")` | 每次调用的固定开销（A+H） | 支配 | 编码空串，没有分词工作，剩下的就是一次调用的进入、建对象、释放和解释器 | 同时是基线：`compare.py` 从各 cell 扣掉「调用次数 × 每次调用开销」 |
| A-utf8 | none | `prod` | `s.encode()` | A（A-1） | 支配 | 不加载轮子，循环里只做 UTF-8 转换，就是 Python 3.9 上绑定层调用的同一个函数 | 只在 Python < 3.10 时列出；3.10 以上没有这项工作，汇总里写「无此项」 |

`cell_runner.py list` 打印这张表（每个配置一行，在 Python ≥ 3.10 上是前 5 行），列格式见 `CONTRACT.zh-CN.md` 第 6 节。

### 3.3 bin cell（默认 5 个）

有几段的纯净形态，靠 py cell 的负载做不到支配：

- E：写入总跟在未命中的分词之后；
- 纯 C、纯 D：每次 `encode` 都伴随 A-2 和 B；
- A-2：只能和 encode 的其余部分一起发生；
- 生产密度的 B：附加 token 之间的文本必然进 C 或 D。

这几段由 `segcells/<arch>/segcells` 测，测量循环里直接调用对应的 Rust 函数，此外没有别的工作。

| cell | 测量循环做什么 | 输入 | 目标段 |
|---|---|---|---|
| E-insert.seg-on512 | 每遍新建一个 512 MiB 的缓存，按请求首次发送的顺序对每个不同的文本段调用 `SegmentCache::insert`；key 和 ids 在设置阶段算好 | `prod-segments`（`prod` 里不同的文本段） | E |
| B-split.seg-off | 对每条请求只做附加 token 切分（`Tokenizer::identity_segments`），不分词、不查缓存 | `prod` | B（生产密度） |
| C-hits.seg-on512 | 设置阶段把全部段写进缓存；循环里按请求顺序对每个文本段调用 `SegmentCache::encode`，全部命中 | `prod` | C |
| A-result.seg-off | 对每条请求的 ids 建两个全零侧数组（`ProcessedEncoding::from_ids`），像绑定层那样各扫一遍，再释放 | `prod` | A（A-2） |
| D-tokenize.seg-off | 把每个文本段用 `Tokenizer::scan_text_segment` 分词，写进一个复用的 `Vec` | `prod` | D |

几点说明：

- **二进制的来源**：只用于测量的本地分支 `bench/034-segcells`，在 `build/034-segcache`（22979b9，seg 轮子的源码）上只加了测量用的钩子（feature `bench-cells`）和一个 example，不改任何现有函数，不进上游、不进 fork main。
- **轮子没有变**：完整包里的四个轮子没有变，py cell 用的仍是它们。
- **与 py cell 对表**：`C-hits` 与 py cell `C-prod.seg-on512` 的 C 段对表，每 token CPU 时间差超过 10% 时，bin cell 的数字只当机制看（第 8.4 节）。
- **详细说明**：每个模式怎样数 token 和单元、派生输入的摘要、构建方式，见 `segcells/README_segcells.zh-CN.md`。

### 3.4 输入

全部输入在进程内生成或读入，同一个 seed（0）在每台机器、每种轮子、每一遍上逐字节相同。合成输入只用 `random.Random(0).random()`（CPython 的 Mersenne Twister，各版本序列相同）推出整数。cell 把每种输入的 sha256 和第一遍摘要与 `expected.json` 核对。

| 输入 | 内容 | 每遍 |
|---|---|---|
| `dense` | 8 个串，每个由 `tokenizer.json` 的 36 个附加 token 随机拼成，≥ 200 KiB 且 < 256 KiB（低于并行切分的 256 KiB 门限），没有文本段 | 8 次 `encode`，130,371 个 token |
| `prod` | 完整包 `seed0.glm-5.2.prompts` 里每个客户端的前 64 条请求，不含预热请求，共 1024 条、265,119,614 字节（取法见 `CONTRACT.zh-CN.md` 第 7 节） | 1024 次调用，71,349,531 个 token |
| `empty` | 4096 个空串 | 4096 次 `encode("")`，0 个 token |

### 3.5 可选 cell

默认清单之外的 cell 留作有疑问时再跑，`CELL_OPTIONAL=1` 时一并运行：

- py：`B-dense.base`、`D-prod.base`（看 base 与 seg 两个轮子之差）；`C-long`、`A-short`、`F-ids`/`F-noids`、`DE-miss`（实测做不到支配，或已被默认 cell 取代）；
- bin：1 MiB 预算的写入、`CE-replay`。

## 4. 成分核对（容器实测）

### 4.1 方法

每个 cell 的验证遍在窗口内挂 `perf record`。`fold.sh` 只保留 `measure START` 到 `measure END` 之间的样本，`classify_cell.py` 再把每条栈归到 A–H 段。归段规则用 `classify_segments.py`，原样复用，另加几条：

- 主线程上取 `ids` 的 getter 之下的样本归 F；F-main 里释放列表（`list_dealloc`）也归 F；
- A-utf8 里 `str.encode` 和释放它的 bytes 归 A；
- bin cell 程序自身的帧算作入口，它的循环归 H。

判据是目标段占进程全部线程周期的比例：

- ≥ 80%：**达标**，计数遍的计数直接当作该段的；
- 60–80%：**混合**，计数要连同成分表一起给；
- < 60%：**不采信**。

目标段不含 H 的 cell，H 超过 5% 时报警。

另有三项不用 perf 的核对，结果在 `summary.md` 的核对表里：

- C-prod 和 `C-hits` 窗口内段缓存的 misses 增量为 0；
- B-dense 的 ids 数等于输入里附加 token 的个数；
- 每种输入的 sha256 和第一遍摘要，在各遍、各轮子之间相同，并与 `expected.json` 相同。

### 4.2 结果

**测量条件**：

- 机器：Apple Silicon Mac 的 Docker Desktop，aarch64 容器，manylinux_2_28 镜像，Python 3.9；
- 事件：容器没有硬件计数器，事件是 `cpu-clock`，499 Hz；
- 运行：默认设置的完整流程跑一遍（3 个计数遍加验证遍），每个 cell 的窗口 24–26 秒。

这组份额只说明负载构造得对，目标机上以验证遍的 `cycles` 为准。

| cell | 类型 | 目标段 | 目标段份额 | 判定 | 其余 |
|---|---|---|---:|---|---|
| B-dense.seg-off | py | B | 97.2% | 达标 | A 2.8% |
| C-prod.seg-on512 | py | 命中路径整体（A+B+C） | 100.0% | 达标（混合，附成分） | — |
| D-prod.seg-off | py | 未命中路径整体（A+B+D） | 100.0% | 达标（混合，附成分） | — |
| F-main.seg-off | py | F | 100.0% | 达标 | — |
| H-call.seg-off | py | 每次调用的固定开销（A+H） | 93.7% | 达标 | F 5.9% |
| A-utf8.none | py | A（A-1） | 100.0% | 达标 | — |
| E-insert.seg-on512 | bin | E | 99.2% | 达标 | C 0.8% |
| B-split.seg-off | bin | B | 100.0% | 达标 | — |
| C-hits.seg-on512 | bin | C | 96.1% | 达标 | H 3.9% |
| A-result.seg-off | bin | A（A-2） | 100.0% | 达标 | — |
| D-tokenize.seg-off | bin | D | 99.5% | 达标 | H 0.5% |

C-prod、D-prod 是两条生产路径的整体，它们的成分本身就是结论的一部分：

| cell | A | 其中 UTF-8 转换 | 其中扫描结果数组 | 其中建结果数组 | B | C | D |
|---|---:|---:|---:|---:|---:|---:|---:|
| C-prod.seg-on512 | 60.8% | 45.5% | 13.4% | 1.0% | 21.9% | 17.3% | — |
| D-prod.seg-off | 28.9% | 21.0% | 6.7% | 0.8% | 10.4% | — | 60.7% |

即在 Python 3.9 上，全命中的生产流量里：

- 绑定层的 UTF-8 转换（A-1，两次复制）约占进程周期的 45%；
- 建结果数组之后的全零扫描（A-2）约占 13%；
- 缓存命中本身（C）约占 17%。

各块分别由 A-utf8、A-result、C-hits 单独测。不属于目标段的部分：

- H-call 的 5.9% 归 F：每次调用都进一次 `prebuild_lists`，结果为空时它也做一次 `calloc` 分配；
- C-hits、D-tokenize 的 H 是二进制自己的驱动循环和写入附加 token 的 id。

对表：C-hits 每 token 的 C 段 CPU 时间比 C-prod 里的 C 段少 11.6%，超过 10%。按第 8.4 节的规则，在这台容器里 bin cell 的数字只当机制看；目标机上 `summary.md` 的核对表会重新给出这一项。

另外三项核对都通过：

- C-prod、C-hits 窗口内段缓存的 misses 都是 0。
- B-dense 的 ids 数等于放入的附加 token 数。
- 每种输入的 sha256 和第一遍摘要，在各遍、各轮子、两种 Python（3.9、3.12）之间都相同，并与 `expected.json` 相同；aarch64 与 x86_64 之间也相同（x86_64 在 Rosetta 模拟下运行）。

## 5. 怎么做的

### 5.1 一个 cell 的一次运行

全文在 `CONTRACT.zh-CN.md`，这里是要点。每个 cell 的每一遍是一个新进程，用一个新目录。

| 文件 | 何时出现 | 内容 |
|---|---|---|
| `cell.pid` | 进程启动后第一件事，在导入 fastokens 之前 | 进程号 |
| `phases.jsonl` | 每个阶段标记各一行 | `phase`、`mark`、`mono_ns`、`epoch_ns`、`pid`、`cell`、`pass`。阶段依次为 `setup`、`warmup`、`measure`、`drain`，各有 `START` 和 `END`；`mono_ns` 是 `CLOCK_MONOTONIC` |
| 标准输出 | 与 `phases.jsonl` 同时 | `PHASE <阶段> <START\|END> mono_ns=… epoch_ns=… cell=… pass=…`，每行立即刷新 |
| `ready` | `warmup END` 之后 | 此后进程睡眠等待 `go` |
| `go` | 由外层脚本创建 | 进程看到它就开始测量；最多等 `CELL_GO_WAIT_S` 秒（默认 10），超时自动开始 |
| `measure.json` | `measure END` 时立即写出 | 迭代数、token 数、调用次数、窗口墙钟、窗口内进程与主线程 CPU 时间、缓存计数增量、第一遍摘要、输入 sha256、轮子与 `_native` sha256、环境变量 |
| `exit.json` | 进程退出前最后写出 | 退出码 0、drain 实际时长；异常退出时没有，这一遍判废 |

时间线：

1. `setup`：设置自己的 fastokens 环境变量，导入轮子，建 tokenizer，读入输入；
2. `warmup`：整份输入编码一遍，算摘要，与 `expected.json` 核对；
3. 写 `ready`，睡眠等待 `go`；
4. `measure`：按迭代数遍历输入，循环里只做目标工作；结束时写 `measure END` 和 `measure.json`；
5. `drain`：忙等 `CELL_DRAIN_S` 秒（默认 10），让进程号在收尾时一直存在，不计入任何结果；
6. 写 `exit.json`，退出。

### 5.2 全流程

`capture_cells.sh` 依次做：

| 步 | 内容 |
|---|---|
| 1–5 | 与完整包 kit-tok 的单线程采集相同：目录、Python 和工具，tokenizer 与 `setup.sh`，生成并校验流量，检查 perf，kit-tok 快速自检 |
| 6 | 每个 cell 校准一次，定迭代数，窗口目标 25 秒（`plan.json`） |
| 7 | 逐遍、逐个 cell 启动新进程：计数遍 `pass1`–`pass3` 调用 top-down 挂接函数，验证遍 `flame` 调用火焰图挂接函数 |
| 8 | 折叠验证遍的调用栈，核对成分（`composition.md`），生成汇总（`summary.md`） |

结果目录 `results/cells-<架构>-<主机>-<时间>-<进程号>/`：

| 路径 | 内容 |
|---|---|
| `composition.md` / `.json` | 每个 cell 的成分、判定、A 段内部表 |
| `summary.md` / `.json` | 核对表、每 token 原始计数、三因子与每千指令事件、扣除每次调用开销 |
| `plan.json`、`cells.tsv`、`calibrate/` | 迭代数及其校准记录、本次的 cell 清单 |
| `<id>/pass<k>/` | 计数遍：第 5.1 节的文件、`runner.log`、`agent/`（agent 的输出） |
| `<id>/flame/` | 验证遍：同上，另有 `perf.data`、`record.log`、`cell.folded`、`cell.svg`（火焰图）、`composition.md` |
| `logs/` | 第 1–5 步的日志、运行前后的机器状态 |

## 6. 放置与运行

### 6.1 放置

本包放在完整包旁边，不放进完整包里。以完整包在 `/data/perf/dist-034-cpu-kit` 为例：

```bash
sha256sum -c fastokens-034-cell-kit.tar.gz.sha256
tar -xzf fastokens-034-cell-kit.tar.gz -C /data/perf
cd /data/perf/fastokens-034-cell-kit && sha256sum -c MANIFEST.sha256
```

完整包在别处时，运行前设置 `TOK_KIT_ROOT=<完整包目录>`。第 2 步照原有脚本运行 `setup.sh new-env`，会重新解开 `kit-tok/pkgs/`、重建 `kit-tok/.venv-tok` 和 `kit-tok/.tok_env`。两台机器用同一个 Python 版本：第 1 步打印版本，`compare.py` 发现两机版本不同时报警。

### 6.2 命令

x86：

```bash
bash /data/perf/fastokens-034-cell-kit/capture_cells.sh
```

ARM：

```bash
TOK_EXPECT_ARCH=aarch64 bash /data/perf/fastokens-034-cell-kit/capture_cells.sh
```

需要 perf，且 `kernel.perf_event_paranoid` ≤ 1 或以 root 运行。混合核的 Intel 机器上，脚本与 kit-tok 的单线程采集一样只在性能核上运行，事件用 `cpu_core/cycles/`，全部 cell 的每一遍都绑在这些核上。

### 6.3 设置

都是环境变量，默认值就是正式运行用的值。

| 变量 | 默认 | 作用 |
|---|---|---|
| `TOK_EXPECT_ARCH` | `x86_64` | 目标架构，ARM 上设 `aarch64` |
| `TOK_KIT_ROOT` | 本包所在目录旁的 `dist-034-cpu-kit` | 完整包目录 |
| `CELL_TARGET_S` | 25 | 测量窗口的目标秒数 |
| `CELL_COUNT_PASSES` | 3 | 计数遍的遍数；top-down 事件要分几组、每组一遍时调大 |
| `CELL_FLAME` | 1 | 0 时不跑验证遍（没有火焰图，也就核不了成分） |
| `CELL_OPTIONAL` | 0 | 1 时连可选 cell 一起跑（第 3.5 节） |
| `CELL_ONLY` | 空 | 只跑这些 cell，空格分隔的 id，例如 `"C-prod.seg-on512 C-hits.seg-on512"` |
| `CELL_GO_WAIT_S` | 10 | cell 等 `go` 的上限秒数 |
| `CELL_DRAIN_S` | 10 | 测量结束后忙等的秒数 |
| `CELL_FLAME_FREQ` | 499 | 验证遍的采样频率 |
| `CELL_READY_LIMIT_S` | 600 | 等一个 cell 就绪的上限秒数 |
| `CELL_TEST_EVENT` | 空 | 只用于没有硬件计数器的测试环境：验证遍改用这个软件事件 |

## 7. 补充加在哪里（给采集 agent）

### 7.1 挂接函数

`capture_cells.sh` 开头有两对函数，调用时机相同：cell 写出 `ready` 之后、脚本创建 `go` 之前调用 `*_attach PID CELL_DIR`，它在后台启动工具，工具生效后返回；`phases.jsonl` 出现 `measure END` 时立即调用 `*_detach PID CELL_DIR`，停止工具。cell 在 `measure END` 之后还忙等 10 秒，这段时间不能计入。调用时环境里有 `CELL_ID`（cell 的 id）和 `CELL_POOL`。

| 函数 | 在哪一遍调用 | 现状 | 应做的事 |
|---|---|---|---|
| `topdown_attach`、`topdown_detach` | 计数遍 `pass1`…`pass<CELL_COUNT_PASSES>` | **空，加在这里** | 对 `PID` 启动 `perf stat -x, … -p PID -o CELL_DIR/agent/counts.csv`，结束时发 SIGINT（函数上方有注释示例） |
| `flamegraph_attach`、`flamegraph_detach` | 验证遍 `flame` | 已有可用的默认实现：`perf record -e cycles -F 499 --call-graph dwarf,16384 -k CLOCK_MONOTONIC -p PID` | 可以整段替换；替换后要留下 `CELL_DIR/perf.data`（由 `fold.sh` 折叠）或直接留下 `CELL_DIR/cell.folded`。`CELL_FLAME=0` 时整遍不跑 |

火焰图遍保留默认实现的理由：没有它，就核不了每个 cell 的目标段到底占多少，计数遍的数字也就不知道属于哪一段。火焰图遍和计数遍分开跑，因为 DWARF 拷栈会改变计数。

### 7.2 必须同时采的计数

每个计数遍都要有下面三个，第 8.2 节的三因子靠它们：

- `task-clock`；
- `cycles`；
- `instructions`。

另外：

- x86 加 `ref-cycles`，用来算睿频倍数（`cycles ÷ ref-cycles`）；
- 最好加分支预测失败和各级缓存回填，例如 x86 的 `branch-misses`、`L1-dcache-load-misses`、`LLC-load-misses`，ARM（ARMv8 PMU）的 `r10`、`r03`、`r17`、`r37`；
- 再加 top-down 的事件组。

每组事件数不能超过这颗 CPU 能同时计数的个数，否则 perf 会轮流计数再按比例放大（复用）。判断办法是看 `perf stat -x,` 输出第 5 列的启用百分比：低于 100 就是复用了，要把这一组拆成两组、各占一遍（调大 `CELL_COUNT_PASSES`）。`compare.py` 发现复用会报警。

### 7.3 `counts.csv` 的格式

`perf stat -x,` 的原始输出，不带 `-I`、不带 `--per-thread`，写到 `<id>/pass<k>/agent/counts.csv`。每一遍可以只含本组的事件；`compare.py` 对每个事件取计到它的那几遍的平均，`task-clock` 的毫秒自动换成纳秒。事件名按第 8.2 节的对照表归一，两种架构的同类事件才能对照。

### 7.4 不用外层脚本时

agent 可以完全不用 `capture_cells.sh`，按 `CONTRACT.zh-CN.md` 第 1、5 节自己写：

1. `cell_runner.py list` 和 `segcells/cells.tsv` 是清单；
2. 每个 cell 先 `calibrate` 一次，再用 `cell_runner.py plan` 定迭代数；
3. 每一遍对每个 cell：
   - 后台启动 `run`；
   - 等 `ready`，挂计数（`-p "$(cat cell.pid)"`），创建 `go`；
   - 等 `phases.jsonl` 出现 `measure END`，停计数；
   - 等进程退出，确认 `exit.json` 存在。

目录照 `<id>/pass<k>/` 组织，`compare.py` 就能直接读。

## 8. 结果怎么分析

### 8.1 第一步：差在哪一段

对两台机器已有的 kit-tok 火焰图结果（kit-tok 单线程火焰图采集留在 `kit-tok/results/flame-*` 下的原始目录，不是导出的 `svg/single-*`）归类，并按段排出 ARM − x86 之差 Δ_s：

```bash
python3 postprocess/rank_segments.py <ARM 的 flame-* 目录> <x86 的 flame-* 目录> --out rank-arm-x86
```

`rank-arm-x86/ranking.md` 对开缓存和 base 两种状态各给一张表：

- A–G 每段两台机器的 ns/token、差 Δ_s、比值、占各段差之和的比例、样本数；
- 是否可下结论：差 ≥ 1 ns/token、≥ 10%，两边各约 1,000 个样本以上；
- 下一步看哪些 cell。

明细在同目录的 `segments.md`（`classify_segments.py` 的输出）。这一步给的是生产流量里的位置；后两步给原因。

### 8.2 第二步：为什么差

两台机器的 cell 结果都拷回后合并：

```bash
python3 postprocess/compare.py results/cells-aarch64-… results/cells-x86_64-… --out summary-arm-x86.md
```

对排在前面的段，看它对应的 cell（第 3.2、3.3 节）：

- **三因子**：每 token 时间 = 每 token 指令数 × 每指令周期 ÷ 有效频率。
  - 指令数差，说明两种架构编出的代码不同，看第三步的反汇编；
  - 每指令周期差，说明同样的指令执行得慢，看 top-down 和每千指令的分支预测失败、缓存回填；
  - 有效频率差，说明是主频，与代码无关。
- **每千指令事件**：分支预测失败、L1D/L2/末级缓存回填。事件名按下表对应，两种架构的同类事件才放进两机对照表：

  | 归一后的名字 | x86 | ARM（ARMv8 PMU） |
  |---|---|---|
  | `cycles` | `cycles` | `r11`、`cpu_cycles` |
  | `instructions` | `instructions` | `r08`、`inst_retired` |
  | `branch-misses` | `branch-misses` | `r10`、`br_mis_pred` |
  | `L1D 回填` | `L1-dcache-load-misses` | `r03`、`l1d_cache_refill` |
  | `L2 回填` | `l2_rqsts.miss` | `r17`、`l2d_cache_refill` |
  | `末级缓存未命中` | `LLC-load-misses` | `r37`、`ll_cache_miss_rd` |

- **top-down**：只在同一台机器内比较各类别（前端、后端、错误预测、退休）。两种架构的类别定义和事件口径不同，跨机器不比百分比。
- **扣除每次调用开销**：`summary.md` 里有一张表，从各 cell 扣掉「每 token 调用数 × H-call 的每次调用开销」，看去掉固定开销后的每 token 量。

### 8.3 第三步：热点指令

在采集的那台机器上，对差距最大的 cell 的验证遍做 `perf annotate`：

```bash
bash postprocess/annotate.sh results/cells-aarch64-…/C-prod.seg-on512/flame --top 5
```

输出 `<flame 目录>/annotate/index.md`：每个热点符号的自身样本份额和最热的 10 条指令，全文在同目录。

两种架构的同一函数并排反汇编：

```bash
bash postprocess/disasm.sh --kit /data/perf/dist-034-cpu-kit --function 'PyTokenizer>::single_encoding$' \
    --function 'AddedTokens>::split_with_opt$' --out disasm-arm-x86
```

- **函数名**：`--function` 是对去混淆后名字的正则。内联的函数没有自己的符号（例如 `SegmentCache::get` 内联进了 `SegmentCache::encode`），要写火焰图里显示的那个实体函数。
- **输出表**：每个函数在两种架构上的字节数、指令数、128/256/512 位向量指令、SVE 指令、原子指令、调用。
- **工具**：要能读两种架构的 objdump，即 `llvm-objdump` 或多目标的 GNU objdump；只有本机架构的 objdump 时，在两台机器上各跑一次。

### 8.4 解读注意

- **top-down 跨机器口径不同。** 两种架构的类别划分和事件定义不一样，只比同一台机器内的类别；跨机器只比三因子和能对应到共同名字的事件。
- **bin cell 是另一个二进制。** `C-hits` 与 `C-prod` 里的 C 段对表，每 token CPU 时间差超过 10% 时，bin cell 的数字只当机制看，不与 py cell 的表并列（`summary.md` 的核对表列出这一项）。
- **base 与 seg 之差不全是缓存。** 其中有 #81 的胶水改动：base 轮子的分段循环每段返回一个 `Vec` 再拷进结果，seg 轮子直接扫进结果，所以 D-prod 里 A 的份额 base 更高。比较两个轮子时要把这一块单列。
- **混合的 cell 不能当作单段。** C-prod、D-prod 的计数是「命中路径整体」「未命中路径整体」，要连同成分表看；纯净的 C、D 用 bin cell。
- **两台机器的 Python 版本不同时，A 段和 H 段不可比。**

## 9. 能说明什么，不能说明什么

能说明的：

- **达标的 cell**（目标段 ≥ 80%）：计数遍的进程级计数可以当作这一段代码在这颗 CPU 上的计数，其余不到两成的成分照成分表列出。同一 cell 在两台机器上每 token 原始计数之差，就是这一段在两台机器上的差别。
- **生产流量里差在哪一段**：第 8.1 节对已有火焰图的归类。
- **为什么差**：第 8.2、8.3 节的三因子、top-down、热点指令和反汇编。

不能说明的：

- **cell 本身不代表生产流量的比例。** cell 的负载形状是为了让目标段支配而构造的；各段在生产里占多少，看第 8.1 节的归类。
- **线程池。** 这一版全部单线程。
- **验证遍的计数。** 它挂着 DWARF 拷栈的 `perf record`，计数被改变，只用来看成分。
- **容器里得到的成分，只说明方法可行。** 目标机上以验证遍的 `cycles` 为准。
- **top-down 的百分比不能相减。** 只有原始事件计数可以相减。

## 10. 时长与空间

**容器里实测**：aarch64，默认设置的完整流程，11 个 cell（6 个 py、5 个 bin），3 个计数遍加 1 个验证遍。

- 合计 30 分 27 秒：
  - 第 1–5 步约 17 秒（流量文件已经生成过，只做校验）；
  - 校准 66 秒；
  - 4 遍共 44 次运行，1698 秒，每次 36–41 秒，平均约 39 秒。其中窗口约 25 秒，drain 10 秒，其余是建 tokenizer、读输入、预热和挂 perf；
  - 折叠与归类 46 秒。
- 11 个 `perf.data` 共 2.3 GB。

**每台机器的估计**：

- 约 35 分钟。窗口由校准定在约 25 秒，目标机慢一些时，只有读输入、预热和设置阶段变长。
- 第一次运行要生成流量，再多几分钟。
- Python ≥ 3.10 时没有 A-utf8，少约 2.5 分钟。
- top-down 事件要分组、每组一遍时，每多一个计数遍加约 7 分钟（11 次运行 × 约 39 秒）。

运行前留出约 3 GB 空间。
