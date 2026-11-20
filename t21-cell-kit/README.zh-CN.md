# t21-cell-kit：fastokens 按段 cell 测量包的源码

本目录是「fastokens 0.3.4 按段 cell 测量包」（`fastokens-034-cell-kit`）的源码、出包脚本和自带测试。测量包本身的使用说明（放置、运行、结果分析）在 `kit/README.zh-CN.md`，cell 与外层脚本之间的文件约定在 `kit/CONTRACT.zh-CN.md`。

## 1. 测什么

测量包比较 ARM（aarch64）与 x86-64 上 fastokens 一次 `encode` 调用各段的开销。一次调用划成 A–H 段：A 入口与字符串，B 附加 token 切分，C 段缓存命中，D 未命中的分词，E 段缓存写入，F Python `ids` 列表，G 线程池（本版不测），H 编码调用以外的工作。

每段由独立进程 **cell** 测量，窗口里只循环做一种工作，`perf stat` 的进程级计数因此可以归到这一段。py cell 由 `kit/cell_runner.py` 驱动，调用 fastokens 的 Python 轮子；bin cell 由 Rust 程序 `segcells` 直接调用某一段的函数。外层脚本 `kit/capture_cells.sh` 依次校准、跑 3 个计数遍和 1 个验证遍（火焰图），再做成分核对与汇总。

## 2. 目录与改哪里

| 路径 | 内容 | 什么时候改 |
|---|---|---|
| `kit/cell_runner.py` | py cell 的定义（`CELLS`）、输入生成（`make_input`）、测量循环 | 增删或调整 py cell |
| `kit/capture_cells.sh` | 外层流程、环境检查、两对挂接函数（top-down 与火焰图） | 改采集流程、加 top-down 事件 |
| `kit/CONTRACT.zh-CN.md` | cell 的调用接口、写的文件、环境变量 | 改约定（py cell 与 `segcells` 两边一起改） |
| `kit/postprocess/` | `fold.sh`、`classify_cell.py`、`classify_segments.py`（归段与成分）、`compare.py`（三因子、两机对照）、`rank_segments.py`（段排序）、`annotate.sh`、`disasm.sh` | 改结果处理 |
| `kit/expected.json` | 各输入的 sha256、第一遍 ids 摘要、token 数 | 输入或分词结果有意改变时，用 `tests/summarize_consistency.py --expected-out` 重新生成 |
| `kit/segcells/cells.tsv`、`cells.optional.tsv` | bin cell 的默认与可选清单 | 与 `segcells list`、`segcells list --all` 的输出保持一致 |
| `kit/README.zh-CN.md` | 测量包使用说明，随包发布 | 改动影响用法时同步 |
| `segcells/` | bin cell 程序的源码与编译脚本 | 见 `segcells/README_segcells.zh-CN.md` |
| `pack/` | 出包脚本 | — |
| `tests/` | 自带测试与测试镜像的 `Dockerfile` | — |

## 3. 编译二进制

`segcells` 的编译步骤见 `segcells/README_segcells.zh-CN.md`。编好后产物在 `segcells/dist/`：`README_segcells.zh-CN.md`，以及 `aarch64/`、`x86_64/` 下各自的 `segcells`、`segcells.sha256`、`BUILD_ID.txt`。

## 4. 出包

在仓库根目录执行：

```bash
bash t21-cell-kit/pack/pack.sh t21-cell-kit/out
```

- `pack.sh` 把 `kit/` 与 `SEGCELLS_DIR`（默认 `t21-cell-kit/segcells/dist`）里的上述文件拼成 `fastokens-034-cell-kit/`，核对两份 `segcells.sha256`，生成 `MANIFEST.sha256`，打出 `fastokens-034-cell-kit.tar.gz` 与同名 `.sha256`。拼装好的目录留在输出目录里，供自测使用。
- 二进制在别处时：`SEGCELLS_DIR=<目录> bash t21-cell-kit/pack/pack.sh t21-cell-kit/out`。
- macOS 的 bsdtar 与 Linux 的 GNU tar 都可以。

## 5. 自带测试

人造数据测试只需 Python 3.9 及以上（`P` 为拼装好的测量包里的 `postprocess/`，`W` 为任意空目录）：

```bash
python3 t21-cell-kit/tests/test_classify_cell.py "$P"
python3 t21-cell-kit/tests/test_compare_counts.py "$P" "$W/compare"
python3 t21-cell-kit/tests/test_rank_segments.py "$P" "$W/rank"
```

下面几项在测试容器里运行，需要已解开的完整包（fastokens 0.3.4 CPU 测试包 `dist-034-cpu-kit`），并已按它的说明运行过 `kit-tok/setup.sh new-env` 与 `kit-tok/gen_workload.sh`：

| 脚本 | 用法 | 检查什么 |
|---|---|---|
| `test_contract.py` | `python3 test_contract.py --runner <包>/cell_runner.py --kit-tok <完整包>/kit-tok --tokenizer <tokenizer.json> --py <完整包>/kit-tok/.venv-tok/bin/python --work <目录>` | 文件约定的 13 项检查 |
| `test_consistency.sh` | `TOK_KIT_ROOT=<完整包> CELL_KIT=<包> bash test_consistency.sh <输出目录>` | 每个 py cell 跑一次 |
| `summarize_consistency.py` | `python3 summarize_consistency.py aarch64=<目录> [x86_64=<目录>] [--expected-out <文件>]` | 输入 sha256、ids 摘要在各 cell、两机之间一致；全部通过时可写出 `expected.json` |
| `fake_segcells.py` | 代替 `segcells` 的忙循环程序 | 没有真实二进制时测外层脚本的 bin cell 路径 |
| `fakeperf/perf` | 代替 perf | 没有 perf 事件的环境（如模拟运行的 x86_64 容器）里跑通外层脚本 |
| `pack/make_hooked_copy.py` | `python3 make_hooked_copy.py capture_cells.sh capture_cells.hooked.sh` | 生成在 top-down 挂接点运行 `perf stat`（软件事件）的副本，测 `agent/counts.csv` 的写入与 `compare.py` 的读取；`pack.sh` 不收 `*.hooked.sh` |

## 6. 环境

| 项 | 内容 |
|---|---|
| 测试镜像 | `quay.io/pypa/manylinux_2_28_aarch64@sha256:a3e02308c822fb6ce0d12248b0c941817ba5e1a1bc9e7bb5929f29c50eaa40a9`、`quay.io/pypa/manylinux_2_28_x86_64@sha256:7e41b1c7fd64dfc69703a1124b43c404382973ee06ec5d764b85c34d2221fded`，加装 procps-ng、hostname、util-linux、perl-open，aarch64 另装 perf（`dnf install`），见 `tests/Dockerfile` |
| Python | 镜像自带的 CPython 3.9（`/opt/python/cp39-cp39/bin`）；两台机器用同一版本 |
| binutils | `c++filt` 2.36 及以上（解码 Rust v0 符号），镜像 `PATH` 里的 gcc-toolset 自带 |
| 完整包 | fastokens 0.3.4 CPU 测试包 `dist-034-cpu-kit`，与测量包相邻放置，或用 `TOK_KIT_ROOT` 指定 |
| tokenizer | GLM-5.2 `tokenizer.json`，sha256 `19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d`，放在完整包 `models/GLM-5.2-tok/` |
| 正式测量 | 目标机器需要 perf，`kernel.perf_event_paranoid` ≤ 1 或以 root 运行（`kit/README.zh-CN.md` 第 6.2 节） |
