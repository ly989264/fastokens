# segcells：二进制 cell

本节供并入附加包 README（第 2.4 节）。文件约定以 `CONTRACT.zh-CN.md` 为准，本节只写二进制 cell 自己的部分：

- 每个 cell 测什么；
- token 和单元怎么数；
- 派生输入的摘要；
- 成分核对和分配次数核对的结果。

全部 cell 都是单线程：线程池关闭（`FASTOKENS_BPE_THREADS=1`），没有多线程的模式。

## 1. 为什么另编一个程序

py cell 用的是用户在用的轮子，但有几段靠负载做不到支配，或者混着别的段：

- E（未命中的写入）：写入总跟在未命中的分词之后，分词每 token 的代价是写入的几倍；
- B 的稀疏形态：附加 token 之间的文本必然进 C 或 D；
- A 里的建结果数组：每次 `encode` 都做，但在 py cell 里和 UTF-8 转换、建对象、编码外的工作混在一起；
- 纯 D：`D-prod` 里还有 A 和 B。

`segcells` 直接调用这几段的 Rust 函数，测量循环里只有它们。另有 `C-hits` 只走命中路径，用来和 py cell `C-prod.seg-on512` 的 C 段对表。

程序的源码是 fastokens v0.3.4 加上游 #81、#83、#87 三个提交（seg 轮子的源码），再加 6 个只用于测量的补丁（源码仓库 `t21-cell-kit/segcells/patches/`）。补丁只加了三样东西，没有改任何现有函数：

- feature `bench-cells` 门控的钩子；
- `examples/segcells.rs`；
- `Cargo.toml` 里的 feature 和 example 声明。

轮子没有重编，完整包仍用 `wheels/BUILDS.tsv` 的四个轮子。这个二进制只用于下面的 cell，不是新轮子的来源。

钩子通过函数指针调用原函数，每个原函数在火焰图里都是单独的一帧，名字与轮子里相同（例如 `<fastokens::segment_cache::SegmentCache>::insert`），`classify_segments.py` 的归段规则可以原样用。原函数是：

- 缓存：`SegmentCache::insert`、`get`、`key`、`encode`；
- 切分与分词：`Tokenizer::identity_segments`、`Tokenizer::scan_text_segment`；
- 建结果：`ProcessedEncoding::from_ids`。

`A-result` 还要做绑定层那一遍扫描（见第 3 节），这一遍写在 `post_processors` 模块里的钩子 `__bench_result_arrays` 中，所以整段按规则归 A。

## 2. 文件

| 文件 | 内容 |
|---|---|
| `segcells/aarch64/segcells`、`segcells/x86_64/segcells` | 两种架构的程序，manylinux_2_28 镜像里编译，需要 glibc 2.28 |
| `segcells/<arch>/segcells.sha256` | `sha256sum -c` 格式，在 `segcells/<arch>/` 目录里核对 |
| `segcells/<arch>/BUILD_ID.txt` | 源码说明与提交、镜像 id、工具链、编译选项、编译用时 |
| `segcells/cells.tsv` | 默认清单，5 行，由 `segcells list` 生成；表头与 `cell_runner.py list` 相同 |
| `segcells/cells.optional.tsv` | 可选清单，2 行，表头相同；是 `segcells list --all` 里不在默认清单中的那几行 |

按契约第 6 节，`capture_cells.sh` 总是并入 `segcells/cells.tsv`，只在 `CELL_OPTIONAL=1` 时再并入 `segcells/cells.optional.tsv`（py cell 那边对应 `cell_runner.py list --all`）。

## 3. cell

设置全部来自 `--cell` 和 `--config`，清单的 `args` 列为 `-`。

| id | 清单 | 测量循环做什么 | 输入 | 目标段 | 角色 |
|---|---|---|---|---|---|
| `E-insert.seg-on512` | 默认 | 每遍新建一个 512 MiB 的缓存，按请求首次发送的顺序对每个不同的文本段调用 `SegmentCache::insert`，key 和 ids 在设置阶段算好；一遍结束释放这个缓存 | `prod-segments` | E | dominant |
| `B-split.seg-off` | 默认 | 对每条请求只调用 `Tokenizer::identity_segments`（附加 token 切分），不分词、不查缓存 | `prod` | B | dominant |
| `C-hits.seg-on512` | 默认 | 设置阶段按流量顺序把全部段写进一个 512 MiB 的缓存；循环里按请求顺序对每个文本段调用 `SegmentCache::encode`，全部命中 | `prod` | C | dominant |
| `A-result.seg-off` | 默认 | 对每条请求的 ids 调用 `ProcessedEncoding::from_ids`（两个全零的侧数组 `type_ids`、`special_tokens_mask`，各 4 字节 × token 数），再像绑定层 `from_processed` 那样对两个数组各做一遍 `any(x != 0)`，然后释放两个数组；ids 移进移出，不复制 | `prod` | A | dominant |
| `D-tokenize.seg-off` | 默认 | 按请求顺序，把每个文本段用 `Tokenizer::scan_text_segment` 分词，逐段写进一个复用的 `Vec`，附加 token 的 id 写在段之间 | `prod` | D | dominant |
| `E-insert.seg-on1` | 可选 | 同 `E-insert.seg-on512`，预算 1 MiB：每个分片的新一代只有 32 KiB，写满就转为旧一代并丢掉原来的旧一代；超过 16 KiB 的段只做代价检查、不写入 | `prod-segments` | E | dominant |
| `CE-replay.seg-on512` | 可选 | 每遍新建一个 512 MiB 的缓存，按请求顺序对每个文本段先查找，未命中就把预先算好的 ids 写入结果并 `insert`；不分词 | `prod` | C、E | mixed |

`A-result` 的 `n` 就是真实请求的 token 数：1024 条请求，共 71,349,531 个 token，最长的一条 149,163 个。GLM 的 post_processor 不加 token，两个侧数组全是 0，预热时核对过（`requests_with_nondefault_side_arrays` 为 0）。

`E-insert` 的两个 config 同名。按契约第 3.8 节，`CELL_OPTIONAL=1` 时 `plan` 让它们共用一个迭代数，取两者每遍时间的平均；两者每遍耗时相差约 3 倍，所以窗口会一长一短。

前一次在 aarch64 容器里这样跑过一次：迭代数 22264，512 MiB 的窗口 36.0 秒，1 MiB 的窗口 12.6 秒。默认清单里只有 512 MiB，不受影响；本次单独跑可选的两个时，1 MiB 有自己的迭代数，窗口 22.9 秒。

没有随机数：

- `E-insert` 和 `CE-replay` 用固定密钥的 SipHash 算 key。计算与 `SegmentCache::key` 相同，只是密钥固定，所以每个进程、每一遍写入的分片和顺序都相同。
- `C-hits` 用缓存自己的随机密钥，即轮子里运行的那个函数；它的各遍全部命中，结果与密钥无关。

设置阶段完成以下几步，然后才写 `setup END`：

1. 读入请求（与 py cell 的 `prod` 相同：每个客户端前 64 条，不含预热请求）；
2. 用分词器自己的切分函数切段，对每个不同的文本段单独编码一次；
3. 核对每条请求由各段 ids 和附加 token 拼出的 ids 与整条 `encode` 的结果相同，不同就以非零退出码退出。

## 4. token、字节和单元怎么数

| 输入 | 单元（`input.units`、`input.sha256` 的单元） | `tokens_per_iteration` | `bytes_per_iteration` | 第一遍 `ids_digest` 的结果 |
|---|---|---|---|---|
| `prod`（`B-split`、`C-hits`、`A-result`、`D-tokenize`、`CE-replay`） | 一条请求，即 py cell 一次 `encode` 调用的输入 | 这些请求整条编码的 id 数 | 请求的 UTF-8 字节数（`A-result` 不读文本，也按请求的字节数记） | 每条请求的 ids：`C-hits`、`CE-replay` 取预热那一遍从缓存拼出的结果，`D-tokenize` 取预热那一遍分词的结果，`A-result` 取预热那一遍经 `from_ids` 移回来的 ids，`B-split` 取设置阶段核对过的结果 |
| `prod-segments`（`E-insert`） | `prod` 里会进缓存的不同文本段，按请求首次发送的顺序 | 这些段的 id 数之和，即一遍写入的 id 数 | 这些段的字节数之和 | 每个段的 ids |

`measure.json` 另有几项：

- `ops_per_iteration`：一遍做的操作数。`E-insert`、`C-hits`、`CE-replay` 是缓存操作数，`B-split` 是切分片段数，`D-tokenize` 是分词的段数，`A-result` 是请求数。
- `iterations_identical`：各遍做的事完全相同时为 `true`。
- `segcache`：
  - `C-hits` 记那一个缓存在窗口前后的计数；
  - `E-insert` 和 `CE-replay` 每遍都是新缓存，`before` 记零，`after` 记各遍计数之和，以及最后一遍结束时的条目数和字节数；
  - `insert` 不计命中和未命中，所以 `E-insert` 的 `delta.hits` 和 `delta.misses` 是 0，命中率是 `null`；
  - `B-split`、`A-result`、`D-tokenize` 不用缓存，为 `null`。

## 5. `expected.json` 的条目

`prod` 与 py cell 相同（CONTRACT 第 7 节），`B-split`、`C-hits`、`A-result`、`D-tokenize`、`CE-replay` 都按它核对。

`prod-segments` 是二进制 cell 的派生输入（契约第 8 节），共 2451 个段、7,824,736 字节。`expected.json` 里没有这一条时，`E-insert` 照常运行，只是不核对（`matches_expected` 记 `null`）。下面三处算出的结果相同：

- Mac 原生编译；
- aarch64 容器；
- x86_64 容器（Rosetta 模拟运行）。

```json
"prod-segments": {"input_sha256": "84672e89418487d4cd69b554a3265037b8308cc1d9754c79dcb4a7c6b56db59e",
                  "ids_digest": "287d1d99b84f37dd9305c95ebe2a073f", "tokens_per_iteration": 2242869}
```

## 6. 成分核对（aarch64 容器实测）

**测量条件**：

- 环境：Mac 上的 aarch64 Docker 容器，容器里没有硬件计数器。
- 采样：`perf record -e cpu-clock -F 499 --call-graph dwarf,16384 -k CLOCK_MONOTONIC -p <pid>`，挂接方式与 `capture_cells.sh` 第 7 步相同。
- 处理：`fold.sh --phases` 只保留测量窗口内的样本，`classify_cell.py` 归段。
- 迭代数：由 `calibrate` 和 `plan` 按 25 秒窗口定出。
- 运行方式：默认的 5 个一起跑，可选的 2 个另跑一次。

这些数只说明成分，不是计时结果。

| cell | 目标段份额 | 其余 | 样本数 | 窗口 |
|---|---:|---|---:|---:|
| `E-insert.seg-on512` | E 99.2% | C 0.8% | 13073 | 27.4 秒 |
| `B-split.seg-off` | B 100.0% | — | 12180 | 24.7 秒 |
| `C-hits.seg-on512` | C 96.3% | H 3.7% | 13164 | 26.4 秒 |
| `A-result.seg-off` | A 100.0% | — | 13095 | 26.5 秒 |
| `D-tokenize.seg-off` | D 99.3% | H 0.7% | 11766 | 23.8 秒 |
| `E-insert.seg-on1`（可选） | E 98.7% | C 1.3% | 11559 | 23.2 秒 |
| `CE-replay.seg-on512`（可选） | C 与 E 合计 94.6%（C 91.2%、E 3.4%） | H 5.4% | 12199 | 24.7 秒 |

不属于目标段的部分，逐项看过：

- `E-insert` 的「C」：基本是 `__bench_segcache_insert` 这个钩子自身的一帧（经函数指针转调 `insert`）。这一帧在 `fastokens::segment_cache` 模块里，旧规则把这个模块里没点名的帧记为 C。每遍新建缓存只占 0.03% 左右。
- `C-hits`、`CE-replay`、`D-tokenize` 的「H」：
  - 主要是驱动循环本身（`segcells::pass_*`）；
  - 其次是写入附加 token 的 id；
  - `CE-replay` 里还有未命中时拷贝预先算好的 ids，它代替的是分词。

`A-result` 的 A 内部按叶子帧拆开：

- 两遍 `any(x != 0)` 扫描（钩子 `__bench_result_arrays` 自身和它的闭包）占 91.5%；
- `calloc` 里的 `memset` 清零占 8.1%；
- 分配和释放（`_int_malloc`、`_int_free`）合计 0.1%。

`classify_cell.py` 的 A 内部表认得绑定层的 `from_processed`，不认得这个钩子，所以会把扫描那 91.5% 列在「其他」。

## 7. 分配次数核对（strace）

A-2 的代价取决于两个侧数组从哪里来：

- 走 `mmap`：每次拿到新的零页，扫描时触发缺页；
- 走堆：`calloc` 要做 `memset`。

glibc 的 mmap 门限会随分配历史上调，所以要确认 `A-result` 的分配历史和 Python 进程相当。

做法：`strace -f -ttt -e trace=mmap,munmap,brk,mremap,madvise` 跟踪整个进程，再按 `phases.jsonl` 的 `measure START`、`measure END`（epoch 时间）只数窗口内的调用。Python 一侧用附加包的 `cell_runner.py`（只读使用）加 seg 轮子，跑 `C-prod.seg-on512` 和 `D-prod.seg-off`。aarch64 容器里的结果：

| 进程 | 窗口（遍数） | 窗口内 mmap / munmap / brk / mremap / madvise | 窗口内缺页（`minflt`） | 设置阶段的内存调用 | 预热阶段的内存调用 |
|---|---|---:|---:|---:|---:|
| Python `C-prod.seg-on512` | 3 遍 | 0 / 0 / 0 / 0 / 0 | 0 | 3335 | 541 |
| Python `D-prod.seg-off` | 2 遍 | 0 / 0 / 0 / 0 / 0 | 0 | 3337 | 515 |
| `A-result.seg-off` | 10 遍 | 0 / 0 / 0 / 0 / 0 | 0 | 4212 | 2 |

三个进程在窗口里都不做内存系统调用，也没有缺页：两个侧数组都从已经在内存里的堆上分配，`calloc` 走 `memset`。两边的分配历史相当，所以设置阶段不需要另做一轮分配和释放去推门限。

`A-result` 的预热阶段只有 2 次调用，因为设置阶段已经为全部请求分配过同样大小的数组。

## 8. 时长（aarch64 容器实测，目标机会不同）

| 步骤 | 每个 cell 一次 |
|---|---|
| `calibrate` | 5.1–7.1 秒 |
| 一次 `run`（默认 5 个） | 38.5–44.3 秒：设置 2.0–3.9 秒，预热 0.8 秒以内，drain 10 秒，其余是窗口 |
| 一次 `run`（可选 2 个） | `E-insert.seg-on1` 35.1–36.0 秒，`CE-replay` 38.0–39.3 秒 |

设置阶段的大头是对 1024 条请求整条编码，用来核对。

每遍耗时（`calibrate` 的 `per_iteration_s`）：

| cell | 每遍 |
|---|---:|
| `E-insert.seg-on512` | 1.43 ms |
| `B-split.seg-off` | 68.5 ms |
| `C-hits.seg-on512` | 47.0 ms |
| `A-result.seg-off` | 44.6 ms |
| `D-tokenize.seg-off` | 438 ms |
| `E-insert.seg-on1`（可选） | 0.52 ms |
| `CE-replay.seg-on512`（可选） | 51.7 ms |

默认 5 个按 3 个计数遍加 1 个验证遍估计，共约 14 分钟：校准 32.5 秒、一个计数遍 202 秒、验证遍 201 秒，都是这次容器里的实测值，计数遍乘 3。这是推算的估计，不是实测的总时长。

## 9. 构建

两种架构都在 manylinux_2_28 镜像里用 Rust 1.98.1 编译。镜像由源码仓库 `t21-cell-kit/segcells/docker/Dockerfile.<arch>` 生成：基础镜像按 digest 固定，工具链从官方 `rust:1.98.1-slim-bookworm` 镜像拷入。编译由同目录的 `build_segcells.sh` 完成，步骤见源码仓库的 `README.zh-CN.md`。

编译命令：

```
cargo build --release --locked --offline --example segcells --features bench-cells
```

编译选项：`CARGO_PROFILE_RELEASE_DEBUG=line-tables-only`、`CARGO_PROFILE_RELEASE_STRIP=none`，没有 `RUSTFLAGS`，没有 `target-cpu`。`BUILD_ID.txt` 记着源码提交、镜像和全部选项。
