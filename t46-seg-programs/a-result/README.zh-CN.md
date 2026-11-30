# a-result：A（结果数组）的独立程序

fastokens 0.3.4 + 段缓存（`build/034-segcache` `22979b9`），GLM-5.2。T21 切片测试包里 `A-result.seg-off` 这个 cell 的独立版本（本程序在清单里的 id 是 `A-result.seg-off-t46`，见第 5 节）：代码从原仓库拷出，按 GLM-5.2 的配置删去执行不到的分支，不依赖 fastokens 库，也不依赖其他程序。

## 1. 测量的是什么

**测量窗口**：对每条请求的 ids：`ProcessedEncoding::from_ids` 建两个与 ids 等长的全零数组（`type_ids`、`special_tokens_mask`），按绑定 `EncodingData::from_processed` 的做法扫描两者有没有非默认值，然后释放这两个数组；ids 放回原处供下一遍使用。一遍 1024 条请求、71,349,531 个 token。

**设置阶段**（不计入测量）：同 B-split：读请求、切段、对每个不同的文本段编码一次、整条编码核对，再按段拼出每条请求的 ids。预热那一遍经过的 ids 摘要必须等于设置阶段的结果。

目标段 A，角色「支配」（与 T21 的清单相同）。线程池关，段缓存关。

## 2. 文件

| 文件 | 内容 |
|---|---|
| `README.zh-CN.md` | 本说明 |
| `COPY_LEDGER.zh-CN.md` | 拷贝清单：保留的每个条目的来源文件与行号、与原文是否逐字相同、改动原因；没有拷的条目 |
| `COPY_DIFF.txt` | 有改动的条目与原文的逐行差异 |
| `expected.json` | 原 cell 对真实流量子集 `prod` 的结果（输入 sha256、ids 摘要、每遍 token 数），直接运行时核对用 |
| `bin/<arch>/a-result` | 程序（aarch64、x86_64 各一个），带 `.sha256` 和 `BUILD_ID.txt` |
| `segcells/cells.tsv、segcells/<arch>/segcells` | 采集方式的挂载件：清单一行；指向 `bin/<arch>/a-result` 的符号链接和它的 sha256 |
| `src/` | 源码：`core/`（拷来的库，crate 名 `fastokens`）、`bench/`（驱动）、`Cargo.lock` |

## 3. 准备

| 需要 | 直接运行 | 采集方式 |
|---|---|---|
| glibc ≥ 2.28 | 要 | 要 |
| 测试数据 | gen-data 的输出目录（默认 `../t46-data`，见 gen-data 的 README） | 完整包 `dist-034-cpu-kit` 的 `kit-tok/workload/`（`capture_cells.sh` 第 3 步生成） |
| `tokenizer.json` | gen-data 的输出目录里那份（sha256 `19e77364…`） | 完整包 `models/GLM-5.2-tok/` 里那份 |
| T21 附加包 `fastokens-034-cell-kit`、perf、c++filt ≥ 2.36 | 不要 | 要 |

`tokenizer.json` 不是 GLM-5.2 的配置时，程序在设置阶段报错退出，并说明哪一项不符（本程序只拷了 GLM-5.2 用到的代码路径）。

## 4. 直接运行

```bash
a-result/bin/$(uname -m)/a-result bench
```

不等 `go`，不 drain。依次是：设置阶段；预热一遍；逐遍计时；打印结果表；写 JSON（默认 `./a-result.bench.json`）。

| 选项 | 作用 |
|---|---|
| `--data DIR` | gen-data 的输出目录，默认是本程序目录旁边的 `t46-data` |
| `--prompts FILE`、`--tokenizer FILE` | 换成自己的请求文件（同样的记录格式）或分词器（须是 GLM-5.2 的配置） |
| `--passes N` | 计时的遍数；默认至少 5 遍且总时长至少 10 秒 |
| `--expected FILE` | 原程序结果的参照，默认本目录的 `expected.json` |
| `--out FILE` | JSON 写到哪里 |

结果表各行：程序与它的 sha256；输入名与 sha256；分词器的 sha256；规模（条数、字节数、请求数、token 数）；每遍时间的中位数、最小值、最大值；吞吐（MB/s、百万 token/s，按中位数）；每单位时间（ns/token、ns/字节、ns/请求）；结果核对。

结果核对比较 `ids_digest`、token 数、`input.sha256` 三项与原程序是否一致。只有输入是真实流量子集 `prod`、分词器就是 GLM-5.2 那份 `tokenizer.json` 时才比较；换成自己的数据或分词器时写「无参考值」。要与原程序比，用同样的数据再运行一次原 cell。

## 5. 采集方式（`capture_cells.sh` 不改）

本程序按 T21 附加包 `CONTRACT.zh-CN.md` 第 1–8 节实现 `list`、`run`、`calibrate`：`cell.pid`、`phases.jsonl`、ready/go、测量窗口、`measure.json`、drain、`exit.json`、`calibrate.json` 都与原 cell 相同。`capture_cells.sh` 对 bin cell 只认 `$CELL_ROOT/segcells/<arch>/segcells`，`CELL_ROOT` 是脚本自己所在的目录。所以要为本程序建一个采集目录，借用附加包的文件，附加包本身不改：

```bash
mkdir cap-a-result && cd cap-a-result
for f in capture_cells.sh cell_runner.py expected.json postprocess; do ln -s <附加包目录>/$f .; done
ln -s <本程序目录>/segcells segcells
TOK_EXPECT_ARCH=$(uname -m) TOK_KIT_ROOT=<完整包目录> CELL_ONLY=A-result.seg-off-t46 bash capture_cells.sh
```

`capture_cells.sh` 照常执行全部 8 步：检查环境与流量、校准并定迭代数、计数遍（调用 `topdown_attach`/`topdown_detach`）、验证遍（`perf record`）、折叠、归段、汇总。结果在 `cap-a-result/results/` 下。

本程序的 config 叫 `seg-off-t46`（含义与原 cell 的 `seg-off` 相同：段缓存关，线程池关），id 因此是 `A-result.seg-off-t46`：`capture_cells.sh` 合并清单时拒绝重复的 id，而附加包的 `cell_runner.py list` 已经列出了同名 cell 的 py 版本（D-prod、F-main），各独立程序统一加了 `-t46`。cell 名不变，迭代数的计划和归段规则照常适用。库的 crate 名、模块路径与原轮子相同，火焰图帧名也相同，附加包的归段规则不改就能用。

## 6. 结果与保真

**结果核对**（与原 cell 相同）：`input.sha256` `47d39237…`，`ids_digest` `2963ad0289ff546fcd6404d55c0d2423`，每遍 71,349,531 个 token。

**性能保真**：在同一个 aarch64 容器（Mac 上的 Docker，Apple Silicon 原生运行）里，原 cell 与本程序交替各运行 5 次 `calibrate`，比较每遍时间（`per_iteration_s`）的中位数。

| | 中位数 | 最小 | 最大 |
|---|---:|---:|---:|
| 原 cell（附加包的 bin cell `segcells/<arch>/segcells`，`--cell A-result --config seg-off`） | 44.592 ms | 44.540 ms | 44.822 ms |
| 本程序 | 44.609 ms | 44.493 ms | 44.871 ms |

本程序每遍时间的中位数是原 cell 的 1.000 倍（+0.04%），在 ±5% 门限内。场景：两边都用采集方式的 `calibrate`，单线程，段缓存关；每次 `calibrate` 是一个新进程。这是容器里的方法核对，目标机上的数以目标机为准。

x86_64 在本机只能在 Rosetta 下运行，那里的比较只作参考。在 Intel 机器上做同样的比较，步骤如下（两边交替各 5 次，取中位数之比，|比值 − 1| ≤ 5% 为通过）：

```bash
ORIG="<附加包>/segcells/x86_64/segcells"
NEW="$PWD/a-result/segcells/x86_64/segcells"
COMMON="--cell A-result --kit-tok <完整包>/kit-tok --tokenizer <完整包>/models/GLM-5.2-tok/tokenizer.json --expected <附加包>/expected.json"
for i in 1 2 3 4 5; do
  $ORIG calibrate $COMMON --config seg-off --dir cal-orig-$i
  $NEW calibrate $COMMON --config seg-off-t46 --dir cal-new-$i
done
python3 -c "import json,statistics as s
m=lambda k:s.median(json.load(open(f'cal-{k}-{i}/calibrate.json'))['per_iteration_s'] for i in range(1,6))
r=m('new')/m('orig'); print('new/orig = %.4f' % r, 'PASS' if abs(r-1)<=0.05 else 'FAIL')"
```

做计时比较时机器上不要有别的重任务。

## 7. 构建

- aarch64：a-result (aarch64): a-result, sha256 36e74c556592984f86536a4046bd72857516e229a92a8fef043fa7dfcd293277
- x86_64：a-result (x86_64): a-result, sha256 6dd593bbcd7aad0056b866267848ed76ead7f9aa8e029344aff5fab14cb0396d
- 镜像、工具链与编译选项与原轮子和 segcells 相同（rustc 1.98.1，cargo 默认的 release 配置，`CARGO_PROFILE_RELEASE_DEBUG=line-tables-only`，不 strip，无 `RUSTFLAGS`、无 `target-cpu`）；依赖版本与原 `Cargo.lock` 相同。全部来源写在各架构目录的 `BUILD_ID.txt` 里。
