# c-hits 拷贝清单

库：fastokens 0.3.4 + 段缓存（`build/034-segcache` `22979b9`）的 `src/`，加 `bench/034-segcells` `1b2b20d` 的钩子。驱动：`1b2b20d` 的 `examples/segcells.rs`。

## 删与留的规则

本程序只支持一种固定配置，下文称为配置 C：

- `tokenizer.json` 的配置与 GLM-5.2 相同：没有 normalizer；预分词器为 `Sequence[Split(cl100k 模式, Isolated), ByteLevel(不加前缀空格, use_regex=false)]`；BPE，`ignore_merges` 为真，没有 dropout、unk、byte_fallback、词缀；后处理与解码为 ByteLevel；没有截断与补齐；附加 token 全部不做规范化，也不做单词边界和左右去空白；
- 线程池关（`FASTOKENS_BPE_THREADS=1`）；分词器自身的段缓存关，输入缓存关；测量的是驱动另建的一个 512 MiB 段缓存（config `seg-on512-t46`），设置阶段写入全部文本段，窗口内只有命中；
- 驱动固定的调用参数：`add_special_tokens=false`，`split_special_tokens=false`（即附加 token 策略 All）。

按配置 C 处理代码的规则：

1. **删。** 由配置 C 决定、无论输入什么数据都走不到的分支，连同只被这些分支引用的函数、类型、字段，都不拷，也不放 `unreachable!()` 桩。
2. **留。** 走不走取决于输入数据或机器（例如 CPU 是否支持 AVX2、AVX-512BW）的分支，原样保留。
3. **只为删掉的路径服务的代码。** 执行了、但只为删掉的分支做准备或做判断的代码，随这些分支一并删去。设置阶段的例子：正则 Split 的编译、解码器、后处理器、两个 daachorse 自动机、MergeMap、SharedCache。测量窗口内的例子：`prebuild_lists`（线程池的建表快路径）在线程池关时只做长度求和、取读锁、调用 `fanout::threads()` 判断后返回全为 None 的表，整个调用删去，原产物每次 `encode` 因此多一次读锁和一次 8 字节的分配与释放。被测工作本身照原样保留，即使结果由配置决定，例如 A 段 `from_processed` 对两个全零结果数组的扫描。
4. **启动检查。** 读 `tokenizer.json` 时先核对配置 C 的第一项（`check_glm52_config`），不符就在设置阶段报错退出。构造附加 token 匹配器和 BPE 时，另外核对它们依赖的性质（预过滤、rank code、常数偏移）。

统计（自动比对，逐个条目与原文逐字比较）：共 505 条：无改动 385，有改动 69，新写 5，块头 46。

- 「无改动」：与原文同名条目逐字相同。
- 「有改动」：原因见最后一列，逐行差异见同目录的 `COPY_DIFF.txt`。
- 「新写」：原文没有这个条目。
- 「块头」：`impl` 块的首行与原文相同（块内各条目另列）。

## 与四个程序共用的母本之外拷来的代码

库 `src/core` 是四个程序共用的母本（`core-master`）去掉用不到的钩子 `__bench_scan_text_segment`，加上：

- `segment_cache.rs`（`22979b9`，钩子来自 `1b2b20d`）：分片、两代淘汰、带随机密钥的键、`SegmentCache::encode` 的命中与未命中两支（未命中一支取决于数据，保留）；
- `lib.rs` 的 `mod segment_cache`、`SegmentCacheStats` 与五个钩子的 `pub use`。

`segment_cache.rs` 里没有拷的：`from_env`、`max_bytes`、`can_cache`（只被分词器自身的段缓存调用，那部分没有拷）、测试模块、`__bench_segcache_fixed_key` 与 `__bench_segcache_get`（只被 E-insert、CE-replay 使用）。

## 保留的条目（Rust）

| 文件 | 新行 | 条目 | 来源 | 结果 | 改动原因 |
|---|---|---|---|---|---|
| src/bench/src/main.rs | 49-49 | const FORMAT_VERSION | 1b2b20d examples/segcells.rs:74-74 | 无改动 |  |
| src/bench/src/main.rs | 50-50 | const TOKENIZER_SHA256 | 1b2b20d examples/segcells.rs:75-75 | 无改动 |  |
| src/bench/src/main.rs | 51-52 | const PROMPTS | 1b2b20d examples/segcells.rs:76-77 | 无改动 |  |
| src/bench/src/main.rs | 53-54 | const PROD_PER_CLIENT | 1b2b20d examples/segcells.rs:78-79 | 无改动 |  |
| src/bench/src/main.rs | 55-55 | const CALIBRATE_S | 1b2b20d examples/segcells.rs:80-80 | 无改动 |  |
| src/bench/src/main.rs | 56-61 | const FASTOKENS_VARS | 1b2b20d examples/segcells.rs:81-86 | 无改动 |  |
| src/bench/src/main.rs | 62-64 | const LIST_COLUMNS | 1b2b20d examples/segcells.rs:87-89 | 无改动 |  |
| src/bench/src/main.rs | 66-69 | enum Mode | 1b2b20d examples/segcells.rs:91-99 | 有改动（5 行） | 只留本程序的模式（其余 cell 不在本程序里，由配置决定） |
| src/bench/src/main.rs | 71-77 | impl Mode | 1b2b20d examples/segcells.rs:101-112 | 无改动（块头） |  |
| src/bench/src/main.rs | 72-76 | fn impl Mode::name | 1b2b20d examples/segcells.rs:102-111 | 有改动（5 行） | 同上 |
| src/bench/src/main.rs | 79-94 | struct CellSpec | 1b2b20d examples/segcells.rs:114-129 | 无改动 |  |
| src/bench/src/main.rs | 96-106 | const CELLS | 1b2b20d examples/segcells.rs:131-186 | 有改动（47 行） | 只留本程序这一个 cell（条目原样） |
| src/bench/src/main.rs | 108-113 | struct Cli | 1b2b20d examples/segcells.rs:188-193 | 有改动（2 行） | about 文字改为本程序名 |
| src/bench/src/main.rs | 115-130 | enum Cmd | 1b2b20d examples/segcells.rs:195-207 | 有改动（3 行） | 新写 bench 子命令（直接运行） |
| src/bench/src/main.rs | 132-153 | struct CommonArgs | 1b2b20d examples/segcells.rs:209-230 | 无改动 |  |
| src/bench/src/main.rs | 155-164 | struct RunArgs | 1b2b20d examples/segcells.rs:232-241 | 无改动 |  |
| src/bench/src/main.rs | 168-177 | fn clock_ns | 1b2b20d examples/segcells.rs:245-254 | 无改动 |  |
| src/bench/src/main.rs | 179-181 | fn mono_ns | 1b2b20d examples/segcells.rs:256-258 | 无改动 |  |
| src/bench/src/main.rs | 183-185 | fn epoch_ns | 1b2b20d examples/segcells.rs:260-262 | 无改动 |  |
| src/bench/src/main.rs | 187-193 | struct Usage | 1b2b20d examples/segcells.rs:264-270 | 无改动 |  |
| src/bench/src/main.rs | 195-206 | fn rusage | 1b2b20d examples/segcells.rs:272-283 | 无改动 |  |
| src/bench/src/main.rs | 208-221 | fn thread_names | 1b2b20d examples/segcells.rs:285-298 | 无改动 |  |
| src/bench/src/main.rs | 223-231 | fn affinity_cpus | 1b2b20d examples/segcells.rs:300-308 | 无改动 |  |
| src/bench/src/main.rs | 233-236 | fn affinity_cpus | 1b2b20d examples/segcells.rs:310-313 | 无改动 |  |
| src/bench/src/main.rs | 238-247 | fn hostname | 1b2b20d examples/segcells.rs:315-324 | 无改动 |  |
| src/bench/src/main.rs | 249-252 | fn machine | 1b2b20d examples/segcells.rs:326-329 | 无改动 |  |
| src/bench/src/main.rs | 256-263 | struct Marks | 1b2b20d examples/segcells.rs:333-340 | 无改动 |  |
| src/bench/src/main.rs | 265-304 | impl Marks | 1b2b20d examples/segcells.rs:342-381 | 无改动（块头） |  |
| src/bench/src/main.rs | 266-284 | fn impl Marks::mark | 1b2b20d examples/segcells.rs:343-361 | 无改动 |  |
| src/bench/src/main.rs | 286-298 | fn impl Marks::phases_json | 1b2b20d examples/segcells.rs:363-375 | 无改动 |  |
| src/bench/src/main.rs | 300-303 | fn impl Marks::secs | 1b2b20d examples/segcells.rs:377-380 | 无改动 |  |
| src/bench/src/main.rs | 306-317 | fn write_atomic | 1b2b20d examples/segcells.rs:383-394 | 无改动 |  |
| src/bench/src/main.rs | 319-323 | fn write_json | 1b2b20d examples/segcells.rs:396-400 | 无改动 |  |
| src/bench/src/main.rs | 325-331 | fn env_secs | 1b2b20d examples/segcells.rs:402-408 | 无改动 |  |
| src/bench/src/main.rs | 333-350 | fn set_environment | 1b2b20d examples/segcells.rs:410-427 | 无改动 |  |
| src/bench/src/main.rs | 354-357 | struct Record | 1b2b20d examples/segcells.rs:431-434 | 无改动 |  |
| src/bench/src/main.rs | 359-399 | fn records | 1b2b20d examples/segcells.rs:436-476 | 无改动 |  |
| src/bench/src/main.rs | 403-412 | enum Occ | 1b2b20d examples/segcells.rs:480-489 | 无改动 |  |
| src/bench/src/main.rs | 414-426 | struct Prompt | 1b2b20d examples/segcells.rs:491-503 | 无改动 |  |
| src/bench/src/main.rs | 428-436 | struct Uniq | 1b2b20d examples/segcells.rs:505-513 | 无改动 |  |
| src/bench/src/main.rs | 438-443 | struct Setup | 1b2b20d examples/segcells.rs:515-520 | 无改动 |  |
| src/bench/src/main.rs | 445-470 | impl Setup | 1b2b20d examples/segcells.rs:522-551 | 无改动（块头） |  |
| src/bench/src/main.rs | 446-449 | fn impl Setup::uniq_ids | 1b2b20d examples/segcells.rs:527-530 | 无改动 |  |
| src/bench/src/main.rs | 451-460 | fn impl Setup::prompt_ids | 1b2b20d examples/segcells.rs:532-541 | 无改动 |  |
| src/bench/src/main.rs | 462-469 | fn impl Setup::cached_uniq | 1b2b20d examples/segcells.rs:543-550 | 无改动 |  |
| src/bench/src/main.rs | 472-480 | fn load_tokenizer | 1b2b20d examples/segcells.rs:553-563 | 有改动（4 行） | 删 enable_segment_cache(0)：分词器自身的段缓存没有拷（由配置决定：分词器的段缓存关；本程序测量的缓存由驱动另建） |
| src/bench/src/main.rs | 482-618 | fn setup | 1b2b20d examples/segcells.rs:565-704 | 有改动（15 行） | 新写：拒绝超过 u32::MAX 字节的请求（库里只拷了扫描器路径）；identity_segments 少一层 Option 后，「须先规范化」一臂删去 |
| src/bench/src/main.rs | 620-622 | fn secs | 1b2b20d examples/segcells.rs:706-708 | 无改动 |  |
| src/bench/src/main.rs | 624-635 | struct Input | 1b2b20d examples/segcells.rs:710-721 | 无改动 |  |
| src/bench/src/main.rs | 637-668 | fn input_of | 1b2b20d examples/segcells.rs:723-760 | 有改动（8 行） | 删 prod-segments 一臂（E-insert 的输入） |
| src/bench/src/main.rs | 670-679 | fn ids_update | 1b2b20d examples/segcells.rs:762-771 | 无改动 |  |
| src/bench/src/main.rs | 683-701 | struct PassResult | 1b2b20d examples/segcells.rs:775-793 | 无改动 |  |
| src/bench/src/main.rs | 703-709 | enum Piece | 1b2b20d examples/segcells.rs:795-801 | 无改动 |  |
| src/bench/src/main.rs | 711-718 | enum Work | 1b2b20d examples/segcells.rs:809-833 | 有改动（17 行） | 只留本模式的变体 |
| src/bench/src/main.rs | 720-725 | struct PassSize | 1b2b20d examples/segcells.rs:835-840 | 无改动 |  |
| src/bench/src/main.rs | 727-737 | fn pieces | 1b2b20d examples/segcells.rs:842-852 | 无改动 |  |
| src/bench/src/main.rs | 739-744 | fn ops_of | 1b2b20d examples/segcells.rs:854-859 | 无改动 |  |
| src/bench/src/main.rs | 746-793 | fn prepare | 1b2b20d examples/segcells.rs:861-984 | 有改动（76 行） | 只留本模式一臂，删 all_tokens（只被删掉的臂使用） |
| src/bench/src/main.rs | 795-798 | fn stats_json | 1b2b20d examples/segcells.rs:986-989 | 无改动 |  |
| src/bench/src/main.rs | 800-837 | fn pass_hits | 1b2b20d examples/segcells.rs:1084-1121 | 无改动 |  |
| src/bench/src/main.rs | 839-850 | fn run_pass | 1b2b20d examples/segcells.rs:1183-1199 | 有改动（5 行） | 只留本模式一臂 |
| src/bench/src/main.rs | 854-866 | fn main | 1b2b20d examples/segcells.rs:1203-1214 | 有改动（3 行） | 加 bench；错误前缀改为程序名 |
| src/bench/src/main.rs | 868-898 | fn list | 1b2b20d examples/segcells.rs:1216-1246 | 无改动 |  |
| src/bench/src/main.rs | 900-906 | fn budget_of | 1b2b20d examples/segcells.rs:1248-1254 | 有改动（2 行） | config 名多了 -t46 后缀，取 MiB 数前先去掉 |
| src/bench/src/main.rs | 908-1159 | fn run_cell | 1b2b20d examples/segcells.rs:1256-1532 | 有改动（43 行） | 预热核对只留本模式的臂，本模式的 if 去掉条件（恒为真）、内容原样；st0、st1 删 `_ => None` 臂（Work 只剩 Hits），计数不再包成 Option；提示与错误前缀改为程序名 |
| src/bench/src/main.rs | 1161-1168 | fn merge | 1b2b20d examples/segcells.rs:1534-1541 | 无改动 |  |
| src/bench/src/main.rs | 1170-1200 | fn segcache_json | 1b2b20d examples/segcells.rs:1543-1598 | 有改动（33 行） | 删对其他模式返回 null 的判断和 insert、replay 的逐遍求和臂（本程序恒有窗口前后两份计数）；参数 st0、st1 随之从 Option 改为计数本身；counted 只剩 C-hits 的取值 |
| src/bench/src/main.rs | 1202-1215 | fn env_json | 1b2b20d examples/segcells.rs:1600-1613 | 无改动 |  |
| src/bench/src/main.rs | 1217-1227 | fn loaded_facts | 1b2b20d examples/segcells.rs:1615-1625 | 有改动（2 行） | build 字段改为程序名与构建标识（T46_BUILD_ID） |
| src/bench/src/main.rs | 1229-1240 | fn file_sha256 | 1b2b20d examples/segcells.rs:1627-1638 | 无改动 |  |
| src/bench/src/main.rs | 1242-1244 | fn hex | 1b2b20d examples/segcells.rs:1640-1642 | 无改动 |  |
| src/bench/src/main.rs | 1248-1253 | struct Sha256 | 1b2b20d examples/segcells.rs:1646-1651 | 无改动 |  |
| src/bench/src/main.rs | 1255-1264 | const K256 | 1b2b20d examples/segcells.rs:1653-1662 | 无改动 |  |
| src/bench/src/main.rs | 1266-1352 | impl Sha256 | 1b2b20d examples/segcells.rs:1664-1750 | 无改动（块头） |  |
| src/bench/src/main.rs | 1267-1277 | fn impl Sha256::new | 1b2b20d examples/segcells.rs:1665-1675 | 无改动 |  |
| src/bench/src/main.rs | 1279-1316 | fn impl Sha256::block | 1b2b20d examples/segcells.rs:1677-1714 | 无改动 |  |
| src/bench/src/main.rs | 1318-1337 | fn impl Sha256::update | 1b2b20d examples/segcells.rs:1716-1735 | 无改动 |  |
| src/bench/src/main.rs | 1339-1351 | fn impl Sha256::finish | 1b2b20d examples/segcells.rs:1737-1749 | 无改动 |  |
| src/bench/src/main.rs | 1356-1365 | const B2_IV | 1b2b20d examples/segcells.rs:1754-1763 | 无改动 |  |
| src/bench/src/main.rs | 1367-1380 | const B2_SIGMA | 1b2b20d examples/segcells.rs:1765-1778 | 无改动 |  |
| src/bench/src/main.rs | 1382-1388 | struct Blake2b | 1b2b20d examples/segcells.rs:1780-1786 | 无改动 |  |
| src/bench/src/main.rs | 1390-1471 | impl Blake2b | 1b2b20d examples/segcells.rs:1788-1869 | 无改动（块头） |  |
| src/bench/src/main.rs | 1391-1402 | fn impl Blake2b::new | 1b2b20d examples/segcells.rs:1789-1800 | 无改动 |  |
| src/bench/src/main.rs | 1404-1440 | fn impl Blake2b::compress | 1b2b20d examples/segcells.rs:1802-1838 | 无改动 |  |
| src/bench/src/main.rs | 1442-1457 | fn impl Blake2b::update | 1b2b20d examples/segcells.rs:1840-1855 | 无改动 |  |
| src/bench/src/main.rs | 1459-1470 | fn impl Blake2b::finish | 1b2b20d examples/segcells.rs:1857-1868 | 无改动 |  |
| src/bench/src/main.rs | 1475-1500 | struct BenchArgs | — | 新写 | 新写：bench 子命令的参数 |
| src/bench/src/main.rs | 1502-1506 | fn program_dir | — | 新写 | 新写：bench 默认数据目录要用的程序目录 |
| src/bench/src/main.rs | 1508-1519 | fn grouped | — | 新写 | 新写：结果表的千位分隔 |
| src/bench/src/main.rs | 1521-1671 | fn bench | — | 新写 | 新写：直接运行（不等 go、不 drain，逐遍计时，打印结果表并写 JSON） |
| src/core/src/added_tokens.rs | 8-54 | struct AddedTokens | 22979b9 src/added_tokens.rs:19-85 | 有改动（20 行） | 删字段 daac、ac_scan、configs、prefilter、id_to_content、flags、special_ids：只被删掉的代码读（全文扫描、并行切分、ac_scan、add_tokens 重建、resolve_match、skip_special） |
| src/core/src/added_tokens.rs | 57-59 | const QUAD_MAX | 22979b9 src/added_tokens.rs:98-100 | 无改动 |  |
| src/core/src/added_tokens.rs | 61-63 | const AC_SCAN_MIN_TOKENS | 22979b9 src/added_tokens.rs:102-104 | 无改动 |  |
| src/core/src/added_tokens.rs | 65-74 | enum Segment | 22979b9 src/added_tokens.rs:106-115 | 无改动 |  |
| src/core/src/added_tokens.rs | 76-424 | impl AddedTokens | 22979b9 src/added_tokens.rs:125-654 | 无改动（块头） |  |
| src/core/src/added_tokens.rs | 77-219 | fn impl AddedTokens::from_configs | 22979b9 src/added_tokens.rs:126-286 | 有改动（32 行） | 删 daac、id_to_content、flags、special_ids 的构造（结果只被删掉的代码使用）；新写：附加 token 集合需要的不是预过滤、非 ac_scan 的切分时报错（GLM-5.2 的 36 个 token 走预过滤） |
| src/core/src/added_tokens.rs | 221-229 | fn impl AddedTokens::contents | 22979b9 src/added_tokens.rs:306-314 | 无改动 |  |
| src/core/src/added_tokens.rs | 231-252 | fn impl AddedTokens::split_with_opt | 22979b9 src/added_tokens.rs:373-416 | 有改动（32 行） | 删全文扫描、并行、ac_scan 三支（由配置决定：GLM-5.2 的 token 集合走预过滤，线程池关）；Teddy 与首字节候选两支保留（Teddy 能否建成取决于 CPU） |
| src/core/src/added_tokens.rs | 254-273 | fn impl AddedTokens::teddy_candidates | 22979b9 src/added_tokens.rs:418-437 | 无改动 |  |
| src/core/src/added_tokens.rs | 275-333 | fn impl AddedTokens::candidates | 22979b9 src/added_tokens.rs:439-497 | 无改动 |  |
| src/core/src/added_tokens.rs | 335-343 | fn impl AddedTokens::quad_ok | 22979b9 src/added_tokens.rs:499-507 | 无改动 |  |
| src/core/src/added_tokens.rs | 345-381 | fn impl AddedTokens::hits | 22979b9 src/added_tokens.rs:509-545 | 无改动 |  |
| src/core/src/added_tokens.rs | 383-421 | fn impl AddedTokens::segments_from_hits | 22979b9 src/added_tokens.rs:547-587 | 有改动（12 行） | 删 skip_special 一支（由程序固定：policy All）；resolve_match 在 GLM-5.2 的 token（单词边界、左右去空白均为假，启动检查）下原样返回，调用化简为 (pos, end) |
| src/core/src/added_tokens.rs | 426-433 | impl fmt::Debug for AddedTokens | 22979b9 src/added_tokens.rs:656-663 | 无改动（块头） |  |
| src/core/src/added_tokens.rs | 427-432 | fn impl fmt::Debug for AddedTokens::fmt | 22979b9 src/added_tokens.rs:657-662 | 无改动 |  |
| src/core/src/huge.rs | 19-19 | const HUGE_PAGE | 22979b9 src/huge.rs:19-19 | 无改动 |  |
| src/core/src/huge.rs | 21-28 | struct HugeTable | 22979b9 src/huge.rs:21-28 | 无改动 |  |
| src/core/src/huge.rs | 35-100 | impl<T: Copy> HugeTable<T> | 22979b9 src/huge.rs:35-100 | 无改动（块头） |  |
| src/core/src/huge.rs | 36-44 | fn impl<T: Copy> HugeTable<T>::new | 22979b9 src/huge.rs:36-44 | 无改动 |  |
| src/core/src/huge.rs | 46-53 | fn impl<T: Copy> HugeTable<T>::from_slice | 22979b9 src/huge.rs:46-53 | 无改动 |  |
| src/core/src/huge.rs | 55-84 | fn impl<T: Copy> HugeTable<T>::alloc | 22979b9 src/huge.rs:55-84 | 无改动 |  |
| src/core/src/huge.rs | 86-99 | fn impl<T: Copy> HugeTable<T>::layout | 22979b9 src/huge.rs:86-99 | 无改动 |  |
| src/core/src/huge.rs | 102-115 | impl<T: Copy> Drop for HugeTable<T> | 22979b9 src/huge.rs:102-115 | 无改动（块头） |  |
| src/core/src/huge.rs | 103-114 | fn impl<T: Copy> Drop for HugeTable<T>::drop | 22979b9 src/huge.rs:103-114 | 无改动 |  |
| src/core/src/huge.rs | 117-125 | impl<T: Copy> Deref for HugeTable<T> | 22979b9 src/huge.rs:117-125 | 无改动（块头） |  |
| src/core/src/huge.rs | 118-118 | type impl<T: Copy> Deref for HugeTable<T>::Target | 22979b9 src/huge.rs:118-118 | 无改动 |  |
| src/core/src/huge.rs | 120-124 | fn impl<T: Copy> Deref for HugeTable<T>::deref | 22979b9 src/huge.rs:120-124 | 无改动 |  |
| src/core/src/huge.rs | 127-133 | impl<T: Copy> DerefMut for HugeTable<T> | 22979b9 src/huge.rs:127-133 | 无改动（块头） |  |
| src/core/src/huge.rs | 128-132 | fn impl<T: Copy> DerefMut for HugeTable<T>::deref_mut | 22979b9 src/huge.rs:128-132 | 无改动 |  |
| src/core/src/huge.rs | 135-139 | impl<T: Copy> Clone for HugeTable<T> | 22979b9 src/huge.rs:135-139 | 无改动（块头） |  |
| src/core/src/huge.rs | 136-138 | fn impl<T: Copy> Clone for HugeTable<T>::clone | 22979b9 src/huge.rs:136-138 | 无改动 |  |
| src/core/src/huge.rs | 141-145 | impl<T: Copy> From<Vec<T>> for HugeTable<T> | 22979b9 src/huge.rs:141-145 | 无改动（块头） |  |
| src/core/src/huge.rs | 142-144 | fn impl<T: Copy> From<Vec<T>> for HugeTable<T>::from | 22979b9 src/huge.rs:142-144 | 无改动 |  |
| src/core/src/huge.rs | 147-183 | fn map_huge | 22979b9 src/huge.rs:147-183 | 无改动 |  |
| src/core/src/huge.rs | 185-188 | fn map_huge | 22979b9 src/huge.rs:185-188 | 无改动 |  |
| src/core/src/huge.rs | 190-195 | fn unmap_huge | 22979b9 src/huge.rs:190-195 | 无改动 |  |
| src/core/src/huge.rs | 197-200 | fn unmap_huge | 22979b9 src/huge.rs:197-200 | 无改动 |  |
| src/core/src/json_structs.rs | 5-30 | struct AddedTokenConfig | 22979b9 src/json_structs.rs:9-34 | 无改动 |  |
| src/core/src/json_structs.rs | 32-42 | struct TokenizerJson | 22979b9 src/json_structs.rs:88-107 | 有改动（17 行） | 删 normalizer、pre_tokenizer、post_processor、decoder、truncation、padding 六个有类型的字段和 extra：这些步骤的代码没有拷，启动检查在原始 JSON 上核对它们 |
| src/core/src/json_structs.rs | 44-50 | enum ModelConfig | 22979b9 src/json_structs.rs:382-414 | 有改动（28 行） | 只留 BPE 变体，去掉 strum 的 ModelKind 和 Clone、Debug（只用于其他模型和不执行的 trait） |
| src/core/src/lib.rs | 1-1 | mod added_tokens | 22979b9 src/lib.rs:1-1 | 无改动 |  |
| src/core/src/lib.rs | 2-2 | mod huge | 22979b9 src/lib.rs:5-5 | 无改动 |  |
| src/core/src/lib.rs | 3-3 | mod json_structs | 22979b9 src/lib.rs:6-6 | 无改动 |  |
| src/core/src/lib.rs | 4-4 | mod models | 22979b9 src/lib.rs:7-7 | 无改动 |  |
| src/core/src/lib.rs | 5-5 | mod post_processors | 22979b9 src/lib.rs:9-9 | 无改动 |  |
| src/core/src/lib.rs | 6-6 | mod pre_tokenized | 22979b9 src/lib.rs:10-10 | 无改动 |  |
| src/core/src/lib.rs | 7-7 | mod pre_tokenizers | 22979b9 src/lib.rs:11-11 | 无改动 |  |
| src/core/src/lib.rs | 8-8 | mod segment_cache | 22979b9 src/lib.rs:12-12 | 无改动 |  |
| src/core/src/lib.rs | 9-9 | mod tiktoken | 22979b9 src/lib.rs:13-13 | 无改动 |  |
| src/core/src/lib.rs | 18-35 | fn __bench_identity_segments | 1b2b20d src/lib.rs:55-74 | 有改动（8 行） | 去掉 feature 门控；返回类型少一层 Option（没有 normalizer） |
| src/core/src/lib.rs | 49-61 | enum Error | 22979b9 src/lib.rs:379-412 | 有改动（27 行） | 删八个变体（产生它们的代码没有拷）；新写 NotGlm52（启动检查的错误） |
| src/core/src/lib.rs | 63-67 | struct TokenizerOptions | 22979b9 src/lib.rs:618-622 | 无改动 |  |
| src/core/src/lib.rs | 69-82 | enum AddedTokenPolicy | 22979b9 src/lib.rs:639-652 | 无改动 |  |
| src/core/src/lib.rs | 84-91 | struct Tokenizer | 22979b9 src/lib.rs:720-756 | 有改动（37 行） | 删字段：值由配置决定（None、常量）或只被删掉的代码读；added_tokens、scan_kind 改为非 Option |
| src/core/src/lib.rs | 93-256 | impl Tokenizer | 22979b9 src/lib.rs:824-2221 | 无改动（块头） |  |
| src/core/src/lib.rs | 94-111 | fn impl Tokenizer::build_with_options | 22979b9 src/lib.rs:830-893 | 有改动（62 行） | 删 tokenizer_config 合并、normalizer、正则 Split、后处理器、解码器、NormSplit、needs_vocab_splitting、段缓存与输入缓存的构造（由配置决定，或结果只被删掉的代码使用）；scan_kind 直接取 Cl100k（启动检查确认的预分词器） |
| src/core/src/lib.rs | 113-118 | fn impl Tokenizer::from_json_with_options | 22979b9 src/lib.rs:970-974 | 有改动（3 行） | 新写一行：先做 GLM-5.2 配置检查 |
| src/core/src/lib.rs | 120-145 | fn impl Tokenizer::vocab_size | 22979b9 src/lib.rs:2057-2082 | 有改动（10 行） | added_tokens 非 Option 后去掉 map_or |
| src/core/src/lib.rs | 147-161 | fn impl Tokenizer::identity_segments | 22979b9 src/lib.rs:1610-1647 | 有改动（35 行） | 删 normalizer 检查与 NormSplit 两段式分支（由配置决定）；返回类型少一层 Option |
| src/core/src/lib.rs | 163-173 | fn impl Tokenizer::encode_unpadded | 22979b9 src/lib.rs:1681-1691 | 无改动 |  |
| src/core/src/lib.rs | 175-183 | fn impl Tokenizer::truncate_and_post_process | 22979b9 src/lib.rs:1693-1709 | 有改动（10 行） | 删截断分支（由配置决定：没有 truncation） |
| src/core/src/lib.rs | 185-190 | fn impl Tokenizer::post_process | 22979b9 src/lib.rs:1962-1969 | 有改动（6 行） | 删后处理器调用（由配置与调用参数决定：ByteLevel，add_special_tokens 为 false 时原样返回） |
| src/core/src/lib.rs | 192-223 | fn impl Tokenizer::encode_pipeline | 22979b9 src/lib.rs:1722-1779 | 有改动（60 行） | 删扫描器路径的三个条件、段缓存一臂和整个非扫描器流水线（由配置决定）；不含附加 token 的请求走 encode_scanned，取决于数据，保留 |
| src/core/src/lib.rs | 225-242 | fn impl Tokenizer::encode_scanned | 22979b9 src/lib.rs:1555-1608 | 有改动（36 行） | 删输入缓存分支（由配置决定：输入缓存关） |
| src/core/src/lib.rs | 244-255 | fn impl Tokenizer::scan_text_segment | 22979b9 src/lib.rs:1781-1804 | 有改动（22 行） | 删分块路径和 scans_whole 判断（由配置决定：线程池关，scans_whole 恒为真） |
| src/core/src/lib.rs | 258-263 | fn ids_capacity | 22979b9 src/lib.rs:2223-2228 | 无改动 |  |
| src/core/src/lib.rs | 265-321 | fn check_glm52_config | — | 新写 | 新写：8.1 的启动配置检查 |
| src/core/src/models.rs | 1-1 | mod bpe | 22979b9 src/models.rs:1-1 | 无改动 |  |
| src/core/src/models.rs | 6-6 | type Result | 22979b9 src/models.rs:6-6 | 无改动 |  |
| src/core/src/models.rs | 8-11 | enum Model | 22979b9 src/models.rs:8-12 | 有改动（1 行） | 去掉 derive(Debug)（不执行的 trait） |
| src/core/src/models.rs | 13-50 | impl Model | 22979b9 src/models.rs:14-164 | 无改动（块头） |  |
| src/core/src/models.rs | 14-22 | fn impl Model::from_config | 22979b9 src/models.rs:15-37 | 有改动（14 行） | 删无 type 的旧格式臂和其他模型的报错臂（由配置决定：model.type 为 BPE） |
| src/core/src/models.rs | 24-35 | fn impl Model::tokenize_scanned_segment | 22979b9 src/models.rs:93-104 | 无改动 |  |
| src/core/src/models.rs | 37-42 | fn impl Model::token_to_id | 22979b9 src/models.rs:128-133 | 无改动 |  |
| src/core/src/models.rs | 44-49 | fn impl Model::vocab_size | 22979b9 src/models.rs:135-140 | 无改动 |  |
| src/core/src/post_processors.rs | 1-7 | trait Encoding | 22979b9 src/post_processors.rs:36-51 | 有改动（9 行） | trait 只留 from_ids（其余方法只被 TemplateProcessing 等删掉的代码调用） |
| src/core/src/post_processors.rs | 9-13 | impl Encoding for Vec<u32> | 22979b9 src/post_processors.rs:53-69 | 无改动（块头） |  |
| src/core/src/post_processors.rs | 10-12 | fn impl Encoding for Vec<u32>::from_ids | 22979b9 src/post_processors.rs:54-56 | 无改动 |  |
| src/core/src/post_processors.rs | 15-23 | struct ProcessedEncoding | 22979b9 src/post_processors.rs:71-79 | 无改动 |  |
| src/core/src/post_processors.rs | 25-35 | impl Encoding for ProcessedEncoding | 22979b9 src/post_processors.rs:81-117 | 无改动（块头） |  |
| src/core/src/post_processors.rs | 26-34 | fn impl Encoding for ProcessedEncoding::from_ids | 22979b9 src/post_processors.rs:82-90 | 无改动 |  |
| src/core/src/pre_tokenized.rs | 1-16 | fn tokenize_scanned | 22979b9 src/pre_tokenized.rs:259-290 | 有改动（24 行） | 删 scans_whole 之后的分块与线程池部分（由配置决定：线程池关）；参数 kind 改名 _kind（不再使用） |
| src/core/src/pre_tokenizers.rs | 1-1 | mod byte_level | 22979b9 src/pre_tokenizers.rs:1-1 | 无改动 |  |
| src/core/src/pre_tokenizers.rs | 2-2 | mod scan | 22979b9 src/pre_tokenizers.rs:2-2 | 无改动 |  |
| src/core/src/pre_tokenizers.rs | 3-3 | mod scan_simd | 22979b9 src/pre_tokenizers.rs:3-3 | 无改动 |  |
| src/core/src/pre_tokenizers.rs | 4-4 | mod split | 22979b9 src/pre_tokenizers.rs:4-4 | 无改动 |  |
| src/core/src/pre_tokenizers.rs | 5-5 | mod unicode_class | 22979b9 src/pre_tokenizers.rs:5-5 | 无改动 |  |
| src/core/src/segment_cache.rs | 47-48 | const SHARDS | 22979b9 src/segment_cache.rs:47-48 | 无改动 |  |
| src/core/src/segment_cache.rs | 50-60 | const ENTRY_OVERHEAD | 22979b9 src/segment_cache.rs:50-60 | 无改动 |  |
| src/core/src/segment_cache.rs | 62-107 | fn hash_bytes | 22979b9 src/segment_cache.rs:62-107 | 无改动 |  |
| src/core/src/segment_cache.rs | 109-111 | struct PassThrough | 22979b9 src/segment_cache.rs:109-111 | 无改动 |  |
| src/core/src/segment_cache.rs | 113-125 | impl Hasher for PassThrough | 22979b9 src/segment_cache.rs:113-125 | 无改动（块头） |  |
| src/core/src/segment_cache.rs | 114-116 | fn impl Hasher for PassThrough::finish | 22979b9 src/segment_cache.rs:114-116 | 无改动 |  |
| src/core/src/segment_cache.rs | 117-121 | fn impl Hasher for PassThrough::write | 22979b9 src/segment_cache.rs:117-121 | 无改动 |  |
| src/core/src/segment_cache.rs | 122-124 | fn impl Hasher for PassThrough::write_u64 | 22979b9 src/segment_cache.rs:122-124 | 无改动 |  |
| src/core/src/segment_cache.rs | 127-127 | type HashMapU64 | 22979b9 src/segment_cache.rs:127-127 | 无改动 |  |
| src/core/src/segment_cache.rs | 129-132 | struct Entry | 22979b9 src/segment_cache.rs:129-132 | 无改动 |  |
| src/core/src/segment_cache.rs | 134-138 | impl Entry | 22979b9 src/segment_cache.rs:134-138 | 无改动（块头） |  |
| src/core/src/segment_cache.rs | 135-137 | fn impl Entry::cost | 22979b9 src/segment_cache.rs:135-137 | 无改动 |  |
| src/core/src/segment_cache.rs | 140-143 | fn cost_of | 22979b9 src/segment_cache.rs:140-143 | 无改动 |  |
| src/core/src/segment_cache.rs | 145-158 | struct Shard | 22979b9 src/segment_cache.rs:145-158 | 无改动 |  |
| src/core/src/segment_cache.rs | 160-227 | impl Shard | 22979b9 src/segment_cache.rs:160-227 | 无改动（块头） |  |
| src/core/src/segment_cache.rs | 161-186 | fn impl Shard::insert_young | 22979b9 src/segment_cache.rs:161-186 | 无改动 |  |
| src/core/src/segment_cache.rs | 188-192 | fn impl Shard::remove_old | 22979b9 src/segment_cache.rs:188-192 | 无改动 |  |
| src/core/src/segment_cache.rs | 194-226 | fn impl Shard::get | 22979b9 src/segment_cache.rs:194-226 | 无改动 |  |
| src/core/src/segment_cache.rs | 229-253 | struct SegmentCacheStats | 22979b9 src/segment_cache.rs:229-253 | 无改动 |  |
| src/core/src/segment_cache.rs | 255-266 | struct SegmentCache | 22979b9 src/segment_cache.rs:255-266 | 无改动 |  |
| src/core/src/segment_cache.rs | 268-357 | impl SegmentCache | 22979b9 src/segment_cache.rs:268-368 | 无改动（块头） |  |
| src/core/src/segment_cache.rs | 269-277 | fn impl SegmentCache::new | 22979b9 src/segment_cache.rs:269-277 | 无改动 |  |
| src/core/src/segment_cache.rs | 279-296 | fn impl SegmentCache::encode | 22979b9 src/segment_cache.rs:284-301 | 无改动 |  |
| src/core/src/segment_cache.rs | 298-304 | fn impl SegmentCache::key | 22979b9 src/segment_cache.rs:309-315 | 无改动 |  |
| src/core/src/segment_cache.rs | 306-309 | fn impl SegmentCache::shard | 22979b9 src/segment_cache.rs:317-320 | 无改动 |  |
| src/core/src/segment_cache.rs | 311-320 | fn impl SegmentCache::get | 22979b9 src/segment_cache.rs:322-331 | 无改动 |  |
| src/core/src/segment_cache.rs | 322-339 | fn impl SegmentCache::insert | 22979b9 src/segment_cache.rs:333-350 | 无改动 |  |
| src/core/src/segment_cache.rs | 341-356 | fn impl SegmentCache::stats | 22979b9 src/segment_cache.rs:352-367 | 无改动 |  |
| src/core/src/segment_cache.rs | 359-406 | mod bench | 1b2b20d src/segment_cache.rs:486-565 | 有改动（36 行） | 去掉 feature 门控；删 __bench_segcache_fixed_key、__bench_segcache_get 两个钩子（只被 E-insert、CE-replay 使用）和只供它们用的导入 |
| src/core/src/segment_cache.rs | 369-370 | struct mod bench::BenchSegmentCache | 1b2b20d src/segment_cache.rs:501-502 | 无改动 |  |
| src/core/src/segment_cache.rs | 372-375 | fn mod bench::__bench_segcache_new | 1b2b20d src/segment_cache.rs:504-507 | 无改动 |  |
| src/core/src/segment_cache.rs | 377-381 | fn mod bench::__bench_segcache_key | 1b2b20d src/segment_cache.rs:517-521 | 无改动 |  |
| src/core/src/segment_cache.rs | 383-387 | fn mod bench::__bench_segcache_insert | 1b2b20d src/segment_cache.rs:542-546 | 无改动 |  |
| src/core/src/segment_cache.rs | 389-400 | fn mod bench::__bench_segcache_hit | 1b2b20d src/segment_cache.rs:548-559 | 无改动 |  |
| src/core/src/segment_cache.rs | 402-405 | fn mod bench::__bench_segcache_stats | 1b2b20d src/segment_cache.rs:561-564 | 无改动 |  |
| src/core/src/tiktoken.rs | 4-17 | const CL100K_BASE_PATTERN | 22979b9 src/tiktoken.rs:29-42 | 无改动 |  |
| src/core/src/models/bpe.rs | 18-18 | type ParsedMergeMap | 22979b9 src/models/bpe.rs:21-21 | 无改动 |  |
| src/core/src/models/bpe.rs | 19-19 | type Vocab | 22979b9 src/models/bpe.rs:22-22 | 无改动 |  |
| src/core/src/models/bpe.rs | 21-21 | const INVALID_TOKEN | 22979b9 src/models/bpe.rs:24-24 | 无改动 |  |
| src/core/src/models/bpe.rs | 23-26 | const SMALL_MERGE_MAX | 22979b9 src/models/bpe.rs:26-29 | 无改动 |  |
| src/core/src/models/bpe.rs | 27-32 | const PV_ID_MASK | 22979b9 src/models/bpe.rs:30-35 | 无改动 |  |
| src/core/src/models/bpe.rs | 33-33 | const PV_SAFE | 22979b9 src/models/bpe.rs:36-36 | 无改动 |  |
| src/core/src/models/bpe.rs | 35-36 | const SMALL_KEY_BITS | 22979b9 src/models/bpe.rs:38-39 | 无改动 |  |
| src/core/src/models/bpe.rs | 37-37 | const SMALL_KEY_MASK | 22979b9 src/models/bpe.rs:40-40 | 无改动 |  |
| src/core/src/models/bpe.rs | 38-42 | const _ | 22979b9 src/models/bpe.rs:41-45 | 无改动 |  |
| src/core/src/models/bpe.rs | 44-46 | const CODE_GRID_DIM | 22979b9 src/models/bpe.rs:53-55 | 无改动 |  |
| src/core/src/models/bpe.rs | 50-52 | struct FxBuildHasher | 22979b9 src/models/bpe.rs:174-176 | 无改动 |  |
| src/core/src/models/bpe.rs | 54-59 | impl std::hash::BuildHasher for FxBuildHasher | 22979b9 src/models/bpe.rs:178-183 | 无改动（块头） |  |
| src/core/src/models/bpe.rs | 55-55 | type impl std::hash::BuildHasher for FxBuildHasher::Hasher | 22979b9 src/models/bpe.rs:179-179 | 无改动 |  |
| src/core/src/models/bpe.rs | 56-58 | fn impl std::hash::BuildHasher for FxBuildHasher::build_hasher | 22979b9 src/models/bpe.rs:180-182 | 无改动 |  |
| src/core/src/models/bpe.rs | 61-61 | struct FxStrHasher | 22979b9 src/models/bpe.rs:185-185 | 无改动 |  |
| src/core/src/models/bpe.rs | 63-86 | impl std::hash::Hasher for FxStrHasher | 22979b9 src/models/bpe.rs:187-210 | 无改动（块头） |  |
| src/core/src/models/bpe.rs | 64-67 | fn impl std::hash::Hasher for FxStrHasher::finish | 22979b9 src/models/bpe.rs:188-191 | 无改动 |  |
| src/core/src/models/bpe.rs | 69-85 | fn impl std::hash::Hasher for FxStrHasher::write | 22979b9 src/models/bpe.rs:193-209 | 无改动 |  |
| src/core/src/models/bpe.rs | 88-88 | type FxHashMap | 22979b9 src/models/bpe.rs:212-212 | 无改动 |  |
| src/core/src/models/bpe.rs | 113-113 | const PRETOKEN_CACHE_MIN_BITS | 22979b9 src/models/bpe.rs:394-394 | 无改动 |  |
| src/core/src/models/bpe.rs | 114-114 | const PRETOKEN_CACHE_MAX_BITS | 22979b9 src/models/bpe.rs:395-395 | 无改动 |  |
| src/core/src/models/bpe.rs | 115-115 | const PT_INLINE | 22979b9 src/models/bpe.rs:396-396 | 无改动 |  |
| src/core/src/models/bpe.rs | 117-119 | const SPILL_COPY | 22979b9 src/models/bpe.rs:398-400 | 无改动 |  |
| src/core/src/models/bpe.rs | 121-130 | fn long_uncached | 22979b9 src/models/bpe.rs:402-411 | 无改动 |  |
| src/core/src/models/bpe.rs | 132-133 | const ATOM_ID_BITS | 22979b9 src/models/bpe.rs:413-414 | 无改动 |  |
| src/core/src/models/bpe.rs | 134-134 | const ATOM_ID_MASK | 22979b9 src/models/bpe.rs:415-415 | 无改动 |  |
| src/core/src/models/bpe.rs | 136-145 | const KEEP_LOW_BYTES | 22979b9 src/models/bpe.rs:417-426 | 无改动 |  |
| src/core/src/models/bpe.rs | 147-158 | const KEEP_LOW_HALVES | 22979b9 src/models/bpe.rs:428-439 | 无改动 |  |
| src/core/src/models/bpe.rs | 160-172 | fn prefetch_l2 | 22979b9 src/models/bpe.rs:441-453 | 无改动 |  |
| src/core/src/models/bpe.rs | 174-194 | fn prefetch_read | 22979b9 src/models/bpe.rs:455-475 | 无改动 |  |
| src/core/src/models/bpe.rs | 196-205 | struct PtEntry | 22979b9 src/models/bpe.rs:477-486 | 无改动 |  |
| src/core/src/models/bpe.rs | 207-207 | const _ | 22979b9 src/models/bpe.rs:488-488 | 无改动 |  |
| src/core/src/models/bpe.rs | 209-218 | impl PtEntry | 22979b9 src/models/bpe.rs:490-499 | 无改动（块头） |  |
| src/core/src/models/bpe.rs | 210-217 | const impl PtEntry::empty | 22979b9 src/models/bpe.rs:491-498 | 无改动 |  |
| src/core/src/models/bpe.rs | 220-239 | struct LongCache | 22979b9 src/models/bpe.rs:501-520 | 无改动 |  |
| src/core/src/models/bpe.rs | 241-249 | struct LongSlot | 22979b9 src/models/bpe.rs:522-530 | 无改动 |  |
| src/core/src/models/bpe.rs | 251-251 | const LONG_CACHE_MIN_BITS | 22979b9 src/models/bpe.rs:532-532 | 无改动 |  |
| src/core/src/models/bpe.rs | 252-252 | const LONG_CACHE_MAX_BITS | 22979b9 src/models/bpe.rs:533-533 | 无改动 |  |
| src/core/src/models/bpe.rs | 253-254 | const LONG_CACHE_MAX_BYTES | 22979b9 src/models/bpe.rs:534-535 | 无改动 |  |
| src/core/src/models/bpe.rs | 256-397 | impl LongCache | 22979b9 src/models/bpe.rs:537-678 | 无改动（块头） |  |
| src/core/src/models/bpe.rs | 257-266 | fn impl LongCache::new | 22979b9 src/models/bpe.rs:538-547 | 无改动 |  |
| src/core/src/models/bpe.rs | 268-275 | fn impl LongCache::clear | 22979b9 src/models/bpe.rs:549-556 | 无改动 |  |
| src/core/src/models/bpe.rs | 277-315 | fn impl LongCache::hash | 22979b9 src/models/bpe.rs:558-596 | 无改动 |  |
| src/core/src/models/bpe.rs | 317-322 | fn impl LongCache::prefetch | 22979b9 src/models/bpe.rs:598-603 | 无改动 |  |
| src/core/src/models/bpe.rs | 324-343 | fn impl LongCache::get | 22979b9 src/models/bpe.rs:605-624 | 无改动 |  |
| src/core/src/models/bpe.rs | 345-364 | fn impl LongCache::insert | 22979b9 src/models/bpe.rs:626-645 | 无改动 |  |
| src/core/src/models/bpe.rs | 366-379 | fn impl LongCache::place | 22979b9 src/models/bpe.rs:647-660 | 无改动 |  |
| src/core/src/models/bpe.rs | 381-396 | fn impl LongCache::grow_or_clear | 22979b9 src/models/bpe.rs:662-677 | 无改动 |  |
| src/core/src/models/bpe.rs | 399-407 | impl LongSlot | 22979b9 src/models/bpe.rs:680-688 | 无改动（块头） |  |
| src/core/src/models/bpe.rs | 400-406 | const impl LongSlot::EMPTY | 22979b9 src/models/bpe.rs:681-687 | 无改动 |  |
| src/core/src/models/bpe.rs | 409-420 | struct PtSeed | 22979b9 src/models/bpe.rs:690-701 | 无改动 |  |
| src/core/src/models/bpe.rs | 422-438 | struct PretokenCache | 22979b9 src/models/bpe.rs:703-719 | 无改动 |  |
| src/core/src/models/bpe.rs | 440-733 | impl PretokenCache | 22979b9 src/models/bpe.rs:721-1041 | 无改动（块头） |  |
| src/core/src/models/bpe.rs | 441-454 | fn impl PretokenCache::new | 22979b9 src/models/bpe.rs:722-735 | 无改动 |  |
| src/core/src/models/bpe.rs | 456-464 | fn impl PretokenCache::clear | 22979b9 src/models/bpe.rs:737-745 | 无改动 |  |
| src/core/src/models/bpe.rs | 466-500 | fn impl PretokenCache::reset_for | 22979b9 src/models/bpe.rs:747-781 | 无改动 |  |
| src/core/src/models/bpe.rs | 502-514 | fn impl PretokenCache::pack_key | 22979b9 src/models/bpe.rs:783-795 | 无改动 |  |
| src/core/src/models/bpe.rs | 516-546 | fn impl PretokenCache::pack_key_at | 22979b9 src/models/bpe.rs:797-827 | 无改动 |  |
| src/core/src/models/bpe.rs | 548-558 | fn impl PretokenCache::hash | 22979b9 src/models/bpe.rs:829-839 | 无改动 |  |
| src/core/src/models/bpe.rs | 560-588 | fn impl PretokenCache::get_or_vacancy | 22979b9 src/models/bpe.rs:856-884 | 无改动 |  |
| src/core/src/models/bpe.rs | 590-648 | fn impl PretokenCache::get_or_vacancy_promote | 22979b9 src/models/bpe.rs:886-944 | 无改动 |  |
| src/core/src/models/bpe.rs | 650-663 | fn impl PretokenCache::insert_at | 22979b9 src/models/bpe.rs:946-959 | 无改动 |  |
| src/core/src/models/bpe.rs | 665-672 | fn impl PretokenCache::insert_by_key | 22979b9 src/models/bpe.rs:971-978 | 无改动 |  |
| src/core/src/models/bpe.rs | 674-691 | fn impl PretokenCache::build_entry | 22979b9 src/models/bpe.rs:980-997 | 无改动 |  |
| src/core/src/models/bpe.rs | 693-699 | fn impl PretokenCache::place | 22979b9 src/models/bpe.rs:999-1005 | 无改动 |  |
| src/core/src/models/bpe.rs | 701-713 | fn impl PretokenCache::place_hashed | 22979b9 src/models/bpe.rs:1007-1019 | 无改动 |  |
| src/core/src/models/bpe.rs | 715-732 | fn impl PretokenCache::grow_or_clear | 22979b9 src/models/bpe.rs:1021-1040 | 有改动（2 行） | 删 cfg(feature = "diag") 的计时（feature 不开，原产物里也不编译） |
| src/core/src/models/bpe.rs | 744-745 | const PARKED_CACHES | 22979b9 src/models/bpe.rs:1187-1188 | 无改动 |  |
| src/core/src/models/bpe.rs | 747-752 | fn __bench_reset_thread_caches | 22979b9 src/models/bpe.rs:1190-1195 | 无改动 |  |
| src/core/src/models/bpe.rs | 755-763 | struct RawBpe | 22979b9 src/models/bpe.rs:1245-1262 | 有改动（9 行） | 删 dropout、unk_token、end_of_word_suffix、fuse_unk、byte_fallback、ignore_merges 字段：只写不读（启动检查确认其值） |
| src/core/src/models/bpe.rs | 765-766 | static BPE_ID_COUNTER | 22979b9 src/models/bpe.rs:1264-1265 | 无改动 |  |
| src/core/src/models/bpe.rs | 768-775 | struct MergeEntry | 22979b9 src/models/bpe.rs:1267-1274 | 无改动 |  |
| src/core/src/models/bpe.rs | 777-800 | impl MergeEntry | 22979b9 src/models/bpe.rs:1276-1299 | 无改动（块头） |  |
| src/core/src/models/bpe.rs | 778-784 | fn impl MergeEntry::new | 22979b9 src/models/bpe.rs:1277-1283 | 无改动 |  |
| src/core/src/models/bpe.rs | 786-789 | fn impl MergeEntry::pos | 22979b9 src/models/bpe.rs:1285-1288 | 无改动 |  |
| src/core/src/models/bpe.rs | 791-794 | fn impl MergeEntry::left_c | 22979b9 src/models/bpe.rs:1290-1293 | 无改动 |  |
| src/core/src/models/bpe.rs | 796-799 | fn impl MergeEntry::right_c | 22979b9 src/models/bpe.rs:1295-1298 | 无改动 |  |
| src/core/src/models/bpe.rs | 802-807 | impl Ord for MergeEntry | 22979b9 src/models/bpe.rs:1301-1306 | 无改动（块头） |  |
| src/core/src/models/bpe.rs | 803-806 | fn impl Ord for MergeEntry::cmp | 22979b9 src/models/bpe.rs:1302-1305 | 无改动 |  |
| src/core/src/models/bpe.rs | 809-814 | impl PartialOrd for MergeEntry | 22979b9 src/models/bpe.rs:1308-1313 | 无改动（块头） |  |
| src/core/src/models/bpe.rs | 810-813 | fn impl PartialOrd for MergeEntry::partial_cmp | 22979b9 src/models/bpe.rs:1309-1312 | 无改动 |  |
| src/core/src/models/bpe.rs | 816-822 | struct MergeSymbol | 22979b9 src/models/bpe.rs:1315-1321 | 无改动 |  |
| src/core/src/models/bpe.rs | 824-828 | struct MergeScratch | 22979b9 src/models/bpe.rs:1323-1331 | 有改动（4 行） | 删 dropout 用的 skipped、rng 字段（由配置决定：dropout 为 null） |
| src/core/src/models/bpe.rs | 830-838 | impl MergeScratch | 22979b9 src/models/bpe.rs:1333-1343 | 无改动（块头） |  |
| src/core/src/models/bpe.rs | 831-837 | fn impl MergeScratch::new | 22979b9 src/models/bpe.rs:1334-1342 | 有改动（2 行） | 同上 |
| src/core/src/models/bpe.rs | 844-889 | struct CharAtoms | 22979b9 src/models/bpe.rs:1349-1394 | 无改动 |  |
| src/core/src/models/bpe.rs | 891-912 | struct AtomRule | 22979b9 src/models/bpe.rs:1396-1417 | 无改动 |  |
| src/core/src/models/bpe.rs | 914-1043 | impl CharAtoms | 22979b9 src/models/bpe.rs:1419-1548 | 无改动（块头） |  |
| src/core/src/models/bpe.rs | 915-926 | fn impl CharAtoms::empty | 22979b9 src/models/bpe.rs:1420-1431 | 无改动 |  |
| src/core/src/models/bpe.rs | 928-951 | fn impl CharAtoms::pays_off | 22979b9 src/models/bpe.rs:1433-1456 | 无改动 |  |
| src/core/src/models/bpe.rs | 953-957 | fn impl CharAtoms::bigram_bit | 22979b9 src/models/bpe.rs:1458-1462 | 无改动 |  |
| src/core/src/models/bpe.rs | 959-966 | fn impl CharAtoms::joinable | 22979b9 src/models/bpe.rs:1464-1471 | 无改动 |  |
| src/core/src/models/bpe.rs | 968-971 | fn impl CharAtoms::bit | 22979b9 src/models/bpe.rs:1473-1476 | 无改动 |  |
| src/core/src/models/bpe.rs | 973-974 | const impl CharAtoms::FRAG_MAX | 22979b9 src/models/bpe.rs:1478-1479 | 无改动 |  |
| src/core/src/models/bpe.rs | 976-994 | fn impl CharAtoms::head_at | 22979b9 src/models/bpe.rs:1481-1499 | 无改动 |  |
| src/core/src/models/bpe.rs | 996-1014 | fn impl CharAtoms::tail_at | 22979b9 src/models/bpe.rs:1501-1519 | 无改动 |  |
| src/core/src/models/bpe.rs | 1016-1042 | fn impl CharAtoms::atom_at | 22979b9 src/models/bpe.rs:1521-1547 | 无改动 |  |
| src/core/src/models/bpe.rs | 1045-1047 | const LONG_ATOM_RUN | 22979b9 src/models/bpe.rs:1550-1552 | 无改动 |  |
| src/core/src/models/bpe.rs | 1049-1059 | struct Pending | 22979b9 src/models/bpe.rs:1554-1564 | 无改动 |  |
| src/core/src/models/bpe.rs | 1061-1064 | const LONG_KEY | 22979b9 src/models/bpe.rs:1566-1569 | 无改动 |  |
| src/core/src/models/bpe.rs | 1066-1067 | const SPAN_CHUNK | 22979b9 src/models/bpe.rs:1571-1572 | 无改动 |  |
| src/core/src/models/bpe.rs | 1069-1071 | const SPAN_CHUNK_RESERVE | 22979b9 src/models/bpe.rs:1574-1576 | 无改动 |  |
| src/core/src/models/bpe.rs | 1073-1074 | const PROBE_AHEAD | 22979b9 src/models/bpe.rs:1578-1579 | 无改动 |  |
| src/core/src/models/bpe.rs | 1076-1080 | const PEEK_AHEAD | 22979b9 src/models/bpe.rs:1581-1585 | 无改动 |  |
| src/core/src/models/bpe.rs | 1082-1089 | struct SpanChunk | 22979b9 src/models/bpe.rs:1587-1594 | 无改动 |  |
| src/core/src/models/bpe.rs | 1091-1134 | impl SpanChunk | 22979b9 src/models/bpe.rs:1596-1639 | 无改动（块头） |  |
| src/core/src/models/bpe.rs | 1092-1097 | fn impl SpanChunk::new | 22979b9 src/models/bpe.rs:1597-1602 | 无改动 |  |
| src/core/src/models/bpe.rs | 1099-1133 | fn impl SpanChunk::harvest | 22979b9 src/models/bpe.rs:1604-1638 | 无改动 |  |
| src/core/src/models/bpe.rs | 1136-1156 | struct FoldTable | 22979b9 src/models/bpe.rs:1641-1661 | 无改动 |  |
| src/core/src/models/bpe.rs | 1158-1162 | struct FoldBucket | 22979b9 src/models/bpe.rs:1663-1667 | 无改动 |  |
| src/core/src/models/bpe.rs | 1164-1242 | impl FoldTable | 22979b9 src/models/bpe.rs:1669-1747 | 无改动（块头） |  |
| src/core/src/models/bpe.rs | 1165-1172 | fn impl FoldTable::empty | 22979b9 src/models/bpe.rs:1670-1677 | 无改动 |  |
| src/core/src/models/bpe.rs | 1174-1181 | fn impl FoldTable::home | 22979b9 src/models/bpe.rs:1679-1686 | 无改动 |  |
| src/core/src/models/bpe.rs | 1183-1210 | fn impl FoldTable::from_entries | 22979b9 src/models/bpe.rs:1688-1715 | 无改动 |  |
| src/core/src/models/bpe.rs | 1212-1222 | fn impl FoldTable::prefetch | 22979b9 src/models/bpe.rs:1717-1727 | 无改动 |  |
| src/core/src/models/bpe.rs | 1224-1241 | fn impl FoldTable::get | 22979b9 src/models/bpe.rs:1729-1746 | 无改动 |  |
| src/core/src/models/bpe.rs | 1244-1247 | const PAIR_FILTER_BITS | 22979b9 src/models/bpe.rs:1749-1752 | 无改动 |  |
| src/core/src/models/bpe.rs | 1249-1257 | struct PairFilter | 22979b9 src/models/bpe.rs:1754-1762 | 无改动 |  |
| src/core/src/models/bpe.rs | 1259-1284 | impl PairFilter | 22979b9 src/models/bpe.rs:1764-1789 | 无改动（块头） |  |
| src/core/src/models/bpe.rs | 1260-1267 | fn impl PairFilter::new | 22979b9 src/models/bpe.rs:1765-1772 | 无改动 |  |
| src/core/src/models/bpe.rs | 1269-1275 | fn impl PairFilter::bit | 22979b9 src/models/bpe.rs:1774-1780 | 无改动 |  |
| src/core/src/models/bpe.rs | 1277-1283 | fn impl PairFilter::may_merge | 22979b9 src/models/bpe.rs:1782-1788 | 无改动 |  |
| src/core/src/models/bpe.rs | 1286-1306 | struct MergeAdjacency | 22979b9 src/models/bpe.rs:1791-1811 | 无改动 |  |
| src/core/src/models/bpe.rs | 1308-1312 | struct PackedBucket | 22979b9 src/models/bpe.rs:1813-1817 | 无改动 |  |
| src/core/src/models/bpe.rs | 1314-1315 | const PACKED_CODE_BITS | 22979b9 src/models/bpe.rs:1819-1820 | 无改动 |  |
| src/core/src/models/bpe.rs | 1317-1318 | const _ | 22979b9 src/models/bpe.rs:1822-1823 | 无改动 |  |
| src/core/src/models/bpe.rs | 1320-1326 | struct PairBucket | 22979b9 src/models/bpe.rs:1825-1831 | 无改动 |  |
| src/core/src/models/bpe.rs | 1328-1328 | const PAIR_EMPTY | 22979b9 src/models/bpe.rs:1833-1833 | 无改动 |  |
| src/core/src/models/bpe.rs | 1330-1553 | impl MergeAdjacency | 22979b9 src/models/bpe.rs:1835-2058 | 无改动（块头） |  |
| src/core/src/models/bpe.rs | 1331-1344 | fn impl MergeAdjacency::empty | 22979b9 src/models/bpe.rs:1836-1849 | 无改动 |  |
| src/core/src/models/bpe.rs | 1346-1370 | fn impl MergeAdjacency::get_code | 22979b9 src/models/bpe.rs:1851-1875 | 无改动 |  |
| src/core/src/models/bpe.rs | 1372-1378 | fn impl MergeAdjacency::prefetch | 22979b9 src/models/bpe.rs:1877-1883 | 无改动 |  |
| src/core/src/models/bpe.rs | 1380-1388 | fn impl MergeAdjacency::lookup | 22979b9 src/models/bpe.rs:1885-1893 | 无改动 |  |
| src/core/src/models/bpe.rs | 1390-1424 | fn impl MergeAdjacency::from_parsed | 22979b9 src/models/bpe.rs:1895-1929 | 无改动 |  |
| src/core/src/models/bpe.rs | 1426-1455 | fn impl MergeAdjacency::packed_from | 22979b9 src/models/bpe.rs:1931-1960 | 无改动 |  |
| src/core/src/models/bpe.rs | 1457-1460 | fn impl MergeAdjacency::packed_key | 22979b9 src/models/bpe.rs:1962-1965 | 无改动 |  |
| src/core/src/models/bpe.rs | 1462-1491 | fn impl MergeAdjacency::get_packed_compact | 22979b9 src/models/bpe.rs:1967-1996 | 无改动 |  |
| src/core/src/models/bpe.rs | 1493-1496 | fn impl MergeAdjacency::key | 22979b9 src/models/bpe.rs:1998-2001 | 无改动 |  |
| src/core/src/models/bpe.rs | 1498-1504 | fn impl MergeAdjacency::home | 22979b9 src/models/bpe.rs:2003-2009 | 无改动 |  |
| src/core/src/models/bpe.rs | 1506-1510 | fn impl MergeAdjacency::next | 22979b9 src/models/bpe.rs:2011-2015 | 无改动 |  |
| src/core/src/models/bpe.rs | 1512-1525 | fn impl MergeAdjacency::insert | 22979b9 src/models/bpe.rs:2017-2030 | 无改动 |  |
| src/core/src/models/bpe.rs | 1527-1552 | fn impl MergeAdjacency::get_packed | 22979b9 src/models/bpe.rs:2032-2057 | 无改动 |  |
| src/core/src/models/bpe.rs | 1555-1566 | fn min_rank_involving | 22979b9 src/models/bpe.rs:2060-2071 | 无改动 |  |
| src/core/src/models/bpe.rs | 1568-1584 | fn pack_merge_value | 22979b9 src/models/bpe.rs:2073-2089 | 无改动 |  |
| src/core/src/models/bpe.rs | 1586-1588 | const RANK_SUB_BITS | 22979b9 src/models/bpe.rs:2091-2093 | 无改动 |  |
| src/core/src/models/bpe.rs | 1589-1591 | const PACKED_ID_BITS | 22979b9 src/models/bpe.rs:2094-2096 | 无改动 |  |
| src/core/src/models/bpe.rs | 1593-1602 | fn rank_code | 22979b9 src/models/bpe.rs:2098-2107 | 无改动 |  |
| src/core/src/models/bpe.rs | 1604-1631 | fn rank_codes_valid | 22979b9 src/models/bpe.rs:2109-2136 | 无改动 |  |
| src/core/src/models/bpe.rs | 1633-1634 | type LongVocab | 22979b9 src/models/bpe.rs:2138-2139 | 无改动 |  |
| src/core/src/models/bpe.rs | 1636-1639 | type CompactGrid | 22979b9 src/models/bpe.rs:2141-2144 | 有改动（2 行） | 随 merge_grid 删去 |
| src/core/src/models/bpe.rs | 1641-1708 | fn build_compact_grid | 22979b9 src/models/bpe.rs:2146-2223 | 有改动（12 行） | 删 merge_grid 的构造和 min_rank 参数（只被删掉的非 code 引擎读） |
| src/core/src/models/bpe.rs | 1710-1754 | struct Bpe | 22979b9 src/models/bpe.rs:2225-2307 | 有改动（44 行） | 删字段：daac、merge_map、unmerge_map、next_prefix_map、token_lens、byte_fallback_token_ids、single_char_token、any_unsafe、bigram_bridge_table、shared_cache、shared_pt（只被删掉的代码读）；merge_grid、ignore_merges、byte_fallback、unk_token、fuse_unk、两个词缀、dropout（值由配置决定）；code_grid、pair_filter、unmap_offset 改为非 Option |
| src/core/src/models/bpe.rs | 1756-1768 | impl TryFrom<RawBpe> for Bpe | 22979b9 src/models/bpe.rs:2309-2338 | 无改动（块头） |  |
| src/core/src/models/bpe.rs | 1757-1757 | type impl TryFrom<RawBpe> for Bpe::Error | 22979b9 src/models/bpe.rs:2310-2310 | 无改动 |  |
| src/core/src/models/bpe.rs | 1759-1767 | fn impl TryFrom<RawBpe> for Bpe::try_from | 22979b9 src/models/bpe.rs:2312-2337 | 有改动（19 行） | 删 dropout 检查与六个只写不读字段的赋值 |
| src/core/src/models/bpe.rs | 1770-1793 | fn parse_merges | 22979b9 src/models/bpe.rs:2391-2414 | 无改动 |  |
| src/core/src/models/bpe.rs | 1795-1814 | fn parse_merge_entry | 22979b9 src/models/bpe.rs:2416-2435 | 无改动 |  |
| src/core/src/models/bpe.rs | 1816-3460 | impl Bpe | 22979b9 src/models/bpe.rs:2481-5015 | 无改动（块头） |  |
| src/core/src/models/bpe.rs | 1818-1996 | fn impl Bpe::new_inner | 22979b9 src/models/bpe.rs:2486-2745 | 有改动（107 行） | 删只被删掉的代码使用的构造（unmerge_map、孤儿 token 分解、DAAC、token_lens、next_prefix_map、MergeMap、byte_fallback 与单字符表、any_unsafe、bigram 桥表）；ignore_merges、atoms.bmp 非空两个条件恒真，去掉条件；新写：缺 rank code、code grid 或常数偏移时报错 |
| src/core/src/models/bpe.rs | 1998-2230 | fn impl Bpe::build_char_atoms | 22979b9 src/models/bpe.rs:2747-2979 | 无改动 |  |
| src/core/src/models/bpe.rs | 2232-2259 | fn impl Bpe::build_long_vocab | 22979b9 src/models/bpe.rs:2981-3008 | 无改动 |  |
| src/core/src/models/bpe.rs | 2261-2276 | fn impl Bpe::miss_value_into | 22979b9 src/models/bpe.rs:3010-3027 | 有改动（4 行） | ignore_merges 恒真，去掉条件 |
| src/core/src/models/bpe.rs | 2278-2319 | fn impl Bpe::bind_cache | 22979b9 src/models/bpe.rs:3029-3070 | 无改动 |  |
| src/core/src/models/bpe.rs | 2321-2347 | fn impl Bpe::warm_merge_tables | 22979b9 src/models/bpe.rs:3072-3103 | 有改动（9 行） | code_grid、pair_filter 恒有：去掉 match 与 if let；merge_grid 一支删去 |
| src/core/src/models/bpe.rs | 2349-2358 | fn impl Bpe::pt_seed | 22979b9 src/models/bpe.rs:3105-3117 | 有改动（3 行） | 删 in_parallel_task 检查（由配置决定：线程池关） |
| src/core/src/models/bpe.rs | 2360-2424 | fn impl Bpe::build_pt_seed | 22979b9 src/models/bpe.rs:3119-3183 | 无改动 |  |
| src/core/src/models/bpe.rs | 2426-2456 | fn impl Bpe::build_fold | 22979b9 src/models/bpe.rs:3185-3215 | 无改动 |  |
| src/core/src/models/bpe.rs | 2458-2491 | fn impl Bpe::lookup_c | 22979b9 src/models/bpe.rs:3488-3543 | 有改动（40 行） | code_grid 恒有、merge_adj 用紧凑布局：删 merge_grid 一支和 get_packed 一支 |
| src/core/src/models/bpe.rs | 2493-2505 | fn impl Bpe::merge_lookup | 22979b9 src/models/bpe.rs:3545-3557 | 无改动 |  |
| src/core/src/models/bpe.rs | 2507-2525 | fn impl Bpe::min_key | 22979b9 src/models/bpe.rs:3559-3577 | 无改动 |  |
| src/core/src/models/bpe.rs | 2527-2614 | fn impl Bpe::merge_small_raw_by | 22979b9 src/models/bpe.rs:3671-3758 | 无改动 |  |
| src/core/src/models/bpe.rs | 2616-2643 | fn impl Bpe::merge_all_raw_into | 22979b9 src/models/bpe.rs:3788-3815 | 无改动 |  |
| src/core/src/models/bpe.rs | 2645-2738 | fn impl Bpe::merge_with_atoms | 22979b9 src/models/bpe.rs:3817-3910 | 无改动 |  |
| src/core/src/models/bpe.rs | 2740-2791 | fn impl Bpe::merge_segment | 22979b9 src/models/bpe.rs:3912-3965 | 有改动（6 行） | code_grid 恒有、buckets 为空：条件只剩 n <= 16 |
| src/core/src/models/bpe.rs | 2793-2808 | fn impl Bpe::merge_segment_codes | 22979b9 src/models/bpe.rs:3967-3982 | 无改动 |  |
| src/core/src/models/bpe.rs | 2810-2871 | fn impl Bpe::merge_ids_codes | 22979b9 src/models/bpe.rs:3984-4052 | 有改动（11 行） | unmap_offset 恒为 Some(0)：删查 unmap 表的一支 |
| src/core/src/models/bpe.rs | 2873-2911 | fn impl Bpe::merge_segment_by | 22979b9 src/models/bpe.rs:4054-4092 | 无改动 |  |
| src/core/src/models/bpe.rs | 2913-2932 | fn impl Bpe::merge_small_into | 22979b9 src/models/bpe.rs:4094-4122 | 有改动（13 行） | code_grid 恒有、buckets 为空：删 pair_initial 引擎（merge_small_raw）一支 |
| src/core/src/models/bpe.rs | 2934-2948 | fn impl Bpe::code_of | 22979b9 src/models/bpe.rs:4124-4140 | 有改动（6 行） | pair_filter 恒有：去掉 if let |
| src/core/src/models/bpe.rs | 2950-2964 | fn impl Bpe::prefetch_code | 22979b9 src/models/bpe.rs:4142-4156 | 有改动（6 行） | pair_filter 恒有：is_none_or 化简为直接调用 |
| src/core/src/models/bpe.rs | 2966-3041 | fn impl Bpe::merge_small_codes | 22979b9 src/models/bpe.rs:4158-4240 | 有改动（11 行） | unmap_offset 恒为 Some(0)：删查 unmap 表的一支 |
| src/core/src/models/bpe.rs | 3043-3092 | fn impl Bpe::merge_all_raw_heap_into | 22979b9 src/models/bpe.rs:4242-4291 | 无改动 |  |
| src/core/src/models/bpe.rs | 3094-3153 | fn impl Bpe::run_merge_loop_c | 22979b9 src/models/bpe.rs:4293-4352 | 无改动 |  |
| src/core/src/models/bpe.rs | 3156-3186 | fn impl Bpe::process_miss | 22979b9 src/models/bpe.rs:4535-4600 | 有改动（37 行） | ignore_merges 恒真去掉条件；删 in_parallel_task 一支（线程池关）和 cfg(feature = "diag") 计数 |
| src/core/src/models/bpe.rs | 3188-3224 | fn impl Bpe::process_long_span | 22979b9 src/models/bpe.rs:4602-4652 | 有改动（16 行） | ignore_merges 恒真：删 else 支 |
| src/core/src/models/bpe.rs | 3226-3256 | fn impl Bpe::__check_atoms | 22979b9 src/models/bpe.rs:4654-4684 | 无改动 |  |
| src/core/src/models/bpe.rs | 3258-3275 | fn impl Bpe::__bench_merge_words | 22979b9 src/models/bpe.rs:4686-4703 | 无改动 |  |
| src/core/src/models/bpe.rs | 3278-3366 | fn impl Bpe::tokenize_scanned_segment | 22979b9 src/models/bpe.rs:4732-4820 | 无改动 |  |
| src/core/src/models/bpe.rs | 3368-3431 | fn impl Bpe::probe_emit | 22979b9 src/models/bpe.rs:4822-4885 | 有改动（2 行） | ignore_merges 恒真，去掉条件 |
| src/core/src/models/bpe.rs | 3433-3451 | fn impl Bpe::process_pending_slow | 22979b9 src/models/bpe.rs:4887-4925 | 有改动（20 行） | 删 cfg(feature = "diag") 计数（feature 不开） |
| src/core/src/models/bpe.rs | 3453-3455 | fn impl Bpe::token_to_id | 22979b9 src/models/bpe.rs:5008-5010 | 无改动 |  |
| src/core/src/models/bpe.rs | 3457-3459 | fn impl Bpe::vocab_size | 22979b9 src/models/bpe.rs:5012-5014 | 无改动 |  |
| src/core/src/pre_tokenizers/byte_level.rs | 1-6 | const BYTE_TO_CHAR | 22979b9 src/pre_tokenizers/byte_level.rs:8-13 | 无改动 |  |
| src/core/src/pre_tokenizers/byte_level.rs | 8-30 | const build_byte_to_char | 22979b9 src/pre_tokenizers/byte_level.rs:15-37 | 无改动 |  |
| src/core/src/pre_tokenizers/scan.rs | 16-22 | enum ScanKind | 22979b9 src/pre_tokenizers/scan.rs:17-42 | 有改动（25 行） | 只留 Cl100k（GLM-5.2 的模式，启动检查） |
| src/core/src/pre_tokenizers/scan_simd.rs | 24-49 | struct Classes | 22979b9 src/pre_tokenizers/scan_simd.rs:24-49 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 51-52 | const HI | 22979b9 src/pre_tokenizers/scan_simd.rs:51-52 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 53-54 | const LO | 22979b9 src/pre_tokenizers/scan_simd.rs:53-54 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 56-62 | fn movemask8 | 22979b9 src/pre_tokenizers/scan_simd.rs:56-62 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 64-72 | fn in_range | 22979b9 src/pre_tokenizers/scan_simd.rs:64-72 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 74-115 | fn classify_block_swar | 22979b9 src/pre_tokenizers/scan_simd.rs:98-139 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 117-131 | fn read_word | 22979b9 src/pre_tokenizers/scan_simd.rs:141-155 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 133-161 | struct BulkClasses | 22979b9 src/pre_tokenizers/scan_simd.rs:238-266 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 163-271 | fn classify_block_bulk | 22979b9 src/pre_tokenizers/scan_simd.rs:268-376 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 273-355 | fn classify_full_block_bulk | 22979b9 src/pre_tokenizers/scan_simd.rs:378-460 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 357-377 | fn classify_block_bulk | 22979b9 src/pre_tokenizers/scan_simd.rs:462-482 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 379-416 | fn classify_block_bulk_portable | 22979b9 src/pre_tokenizers/scan_simd.rs:484-521 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 418-426 | fn han_mask | 22979b9 src/pre_tokenizers/scan_simd.rs:523-531 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 428-444 | fn unsafe_bulk_classify | 22979b9 src/pre_tokenizers/scan_simd.rs:533-549 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 448-462 | fn contraction_len | 22979b9 src/pre_tokenizers/scan_simd.rs:630-644 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 466-469 | struct Bitmap | 22979b9 src/pre_tokenizers/scan_simd.rs:763-766 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 479-481 | const BITMAP_POOL_MAX | 22979b9 src/pre_tokenizers/scan_simd.rs:776-778 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 482-482 | const BITMAP_POOL_MAX_WORDS | 22979b9 src/pre_tokenizers/scan_simd.rs:779-779 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 484-526 | impl Bitmap | 22979b9 src/pre_tokenizers/scan_simd.rs:781-823 | 无改动（块头） |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 485-487 | fn impl Bitmap::zeros | 22979b9 src/pre_tokenizers/scan_simd.rs:782-784 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 489-500 | fn impl Bitmap::with_capacity | 22979b9 src/pre_tokenizers/scan_simd.rs:786-797 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 502-505 | fn impl Bitmap::push | 22979b9 src/pre_tokenizers/scan_simd.rs:799-802 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 507-516 | fn impl Bitmap::zeroed_words | 22979b9 src/pre_tokenizers/scan_simd.rs:804-813 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 517-520 | fn impl Bitmap::get | 22979b9 src/pre_tokenizers/scan_simd.rs:814-817 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 521-525 | fn impl Bitmap::set | 22979b9 src/pre_tokenizers/scan_simd.rs:818-822 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 528-541 | impl Drop for Bitmap | 22979b9 src/pre_tokenizers/scan_simd.rs:825-838 | 无改动（块头） |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 529-540 | fn impl Drop for Bitmap::drop | 22979b9 src/pre_tokenizers/scan_simd.rs:826-837 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 543-553 | fn fill_forward | 22979b9 src/pre_tokenizers/scan_simd.rs:840-850 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 555-574 | fn punct_trailing_runs | 22979b9 src/pre_tokenizers/scan_simd.rs:852-871 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 576-605 | fn newline_split | 22979b9 src/pre_tokenizers/scan_simd.rs:873-902 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 607-620 | fn first_non_ascii | 22979b9 src/pre_tokenizers/scan_simd.rs:908-921 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 622-632 | struct BulkStarts | 22979b9 src/pre_tokenizers/scan_simd.rs:967-977 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 634-640 | impl Drop for BulkStarts | 22979b9 src/pre_tokenizers/scan_simd.rs:979-985 | 无改动（块头） |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 635-639 | fn impl Drop for BulkStarts::drop | 22979b9 src/pre_tokenizers/scan_simd.rs:980-984 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 642-653 | impl BulkStarts | 22979b9 src/pre_tokenizers/scan_simd.rs:987-1009 | 无改动（块头） |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 643-651 | fn impl BulkStarts::starts_and_runs | 22979b9 src/pre_tokenizers/scan_simd.rs:988-996 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 656-696 | fn bulk_starts | 22979b9 src/pre_tokenizers/scan_simd.rs:1049-1147 | 有改动（64 行） | 只留 Cl100k 的两臂（纯 ASCII、转码后） |
| src/core/src/pre_tokenizers/scan_simd.rs | 698-710 | fn cl100k_rep | 22979b9 src/pre_tokenizers/scan_simd.rs:1159-1171 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 712-719 | struct RepTable | 22979b9 src/pre_tokenizers/scan_simd.rs:1173-1180 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 721-753 | impl RepTable | 22979b9 src/pre_tokenizers/scan_simd.rs:1182-1214 | 无改动（块头） |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 722-744 | fn impl RepTable::build | 22979b9 src/pre_tokenizers/scan_simd.rs:1183-1205 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 746-752 | fn impl RepTable::get | 22979b9 src/pre_tokenizers/scan_simd.rs:1207-1213 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 756-769 | fn cl100k_reps | 22979b9 src/pre_tokenizers/scan_simd.rs:1262-1275 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 772-806 | fn scan_fast | 22979b9 src/pre_tokenizers/scan_simd.rs:1323-1425 | 有改动（76 行） | 只留 Cl100k 的路径（bulk_starts 返回 None 时的回退，取决于数据，保留） |
| src/core/src/pre_tokenizers/scan_simd.rs | 816-818 | type TranscodeBufs | 22979b9 src/pre_tokenizers/scan_simd.rs:1541-1543 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 820-823 | type SideBits | 22979b9 src/pre_tokenizers/scan_simd.rs:1545-1548 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 825-825 | const REP_MARK | 22979b9 src/pre_tokenizers/scan_simd.rs:1553-1553 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 832-842 | struct MbRun | 22979b9 src/pre_tokenizers/scan_simd.rs:1560-1570 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 844-851 | struct ByteMap | 22979b9 src/pre_tokenizers/scan_simd.rs:1572-1579 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 853-880 | impl<'a> ByteMap<'a> | 22979b9 src/pre_tokenizers/scan_simd.rs:1581-1608 | 无改动（块头） |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 854-861 | fn impl<'a> ByteMap<'a>::new | 22979b9 src/pre_tokenizers/scan_simd.rs:1582-1589 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 863-879 | fn impl<'a> ByteMap<'a>::byte | 22979b9 src/pre_tokenizers/scan_simd.rs:1591-1607 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 882-898 | fn transcode | 22979b9 src/pre_tokenizers/scan_simd.rs:1632-1648 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 900-1008 | fn transcode_opt | 22979b9 src/pre_tokenizers/scan_simd.rs:1650-1758 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 1010-1040 | fn scan_cl100k_transcoded | 22979b9 src/pre_tokenizers/scan_simd.rs:1760-1790 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 1049-1060 | mod prof | 22979b9 src/pre_tokenizers/scan_simd.rs:2380-2400 | 有改动（9 行） | 删 PHASES 常量（只被删掉的 bench 函数使用） |
| src/core/src/pre_tokenizers/scan_simd.rs | 1055-1055 | static mod prof::ENABLED | 22979b9 src/pre_tokenizers/scan_simd.rs:2386-2386 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 1062-1078 | fn try_scan_cl100k_bulk_cap | 22979b9 src/pre_tokenizers/scan_simd.rs:2416-2432 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 1080-1093 | fn cl100k_bulk_starts | 22979b9 src/pre_tokenizers/scan_simd.rs:2434-2447 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 1095-1381 | fn cl100k_bulk_starts_multipass | 22979b9 src/pre_tokenizers/scan_simd.rs:2449-2735 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 1383-1407 | fn emit_spans | 22979b9 src/pre_tokenizers/scan_simd.rs:2737-2761 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 1409-1441 | fn emit_spans_mapped | 22979b9 src/pre_tokenizers/scan_simd.rs:2763-2795 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 1443-1466 | fn try_scan_o200k_bulk | 22979b9 src/pre_tokenizers/scan_simd.rs:2809-2832 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 1468-1490 | fn o200k_bulk_starts | 22979b9 src/pre_tokenizers/scan_simd.rs:2834-2856 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 1492-1499 | enum Fused | 22979b9 src/pre_tokenizers/scan_simd.rs:2874-2881 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 1501-1517 | struct OWord | 22979b9 src/pre_tokenizers/scan_simd.rs:2883-2899 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 1519-1874 | fn family_starts_fused | 22979b9 src/pre_tokenizers/scan_simd.rs:2901-3256 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 1876-2167 | fn o200k_bulk_starts_multipass | 22979b9 src/pre_tokenizers/scan_simd.rs:3258-3549 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 2169-2180 | fn scan_o200k_bulk | 22979b9 src/pre_tokenizers/scan_simd.rs:3551-3562 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 2182-2186 | fn hd_zero | 22979b9 src/pre_tokenizers/scan_simd.rs:3564-3568 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 2188-2192 | fn hnl_zero | 22979b9 src/pre_tokenizers/scan_simd.rs:3570-3574 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 2196-2327 | mod avx2 | 22979b9 src/pre_tokenizers/scan_simd.rs:3578-3765 | 有改动（58 行） | 删 classify_block（x86 上未被使用）和 DeepSeek 的 classify_block_ds（由配置决定） |
| src/core/src/pre_tokenizers/scan_simd.rs | 2208-2212 | fn mod avx2::available | 22979b9 src/pre_tokenizers/scan_simd.rs:3590-3594 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 2214-2236 | fn mod avx2::load | 22979b9 src/pre_tokenizers/scan_simd.rs:3596-3618 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 2238-2243 | fn mod avx2::mm | 22979b9 src/pre_tokenizers/scan_simd.rs:3620-3625 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 2245-2249 | fn mod avx2::eq | 22979b9 src/pre_tokenizers/scan_simd.rs:3627-3631 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 2251-2260 | fn mod avx2::range | 22979b9 src/pre_tokenizers/scan_simd.rs:3633-3642 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 2262-2267 | fn mod avx2::alpha | 22979b9 src/pre_tokenizers/scan_simd.rs:3644-3649 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 2269-2274 | fn mod avx2::ws | 22979b9 src/pre_tokenizers/scan_simd.rs:3651-3656 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 2276-2281 | fn mod avx2::nl | 22979b9 src/pre_tokenizers/scan_simd.rs:3658-3663 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 2291-2325 | fn mod avx2::classify_block_bulk | 22979b9 src/pre_tokenizers/scan_simd.rs:3692-3726 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 2329-2396 | mod avx512 | 22979b9 src/pre_tokenizers/scan_simd.rs:3767-3834 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 2339-2343 | fn mod avx512::available | 22979b9 src/pre_tokenizers/scan_simd.rs:3777-3781 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 2345-2350 | fn mod avx512::eq | 22979b9 src/pre_tokenizers/scan_simd.rs:3783-3788 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 2352-2361 | fn mod avx512::range | 22979b9 src/pre_tokenizers/scan_simd.rs:3790-3799 | 无改动 |  |
| src/core/src/pre_tokenizers/scan_simd.rs | 2363-2395 | fn mod avx512::classify_block_bulk | 22979b9 src/pre_tokenizers/scan_simd.rs:3801-3833 | 无改动 |  |
| src/core/src/pre_tokenizers/split.rs | 5-13 | struct Pcre2Limits | 22979b9 src/pre_tokenizers/split.rs:40-48 | 无改动 |  |
| src/core/src/pre_tokenizers/unicode_class.rs | 14-17 | struct ClassSet | 22979b9 src/pre_tokenizers/unicode_class.rs:14-17 | 无改动 |  |
| src/core/src/pre_tokenizers/unicode_class.rs | 19-43 | impl ClassSet | 22979b9 src/pre_tokenizers/unicode_class.rs:19-43 | 无改动（块头） |  |
| src/core/src/pre_tokenizers/unicode_class.rs | 20-37 | fn impl ClassSet::from_pattern | 22979b9 src/pre_tokenizers/unicode_class.rs:20-37 | 无改动 |  |
| src/core/src/pre_tokenizers/unicode_class.rs | 39-42 | fn impl ClassSet::contains | 22979b9 src/pre_tokenizers/unicode_class.rs:39-42 | 无改动 |  |
| src/core/src/pre_tokenizers/unicode_class.rs | 45-50 | struct Tables | 22979b9 src/pre_tokenizers/unicode_class.rs:45-54 | 有改动（4 行） | 删 han、ugroup、lgroup、psym 四个类（只被 o200k、Kimi、Qwen3.5、DeepSeek 的扫描器使用） |
| src/core/src/pre_tokenizers/unicode_class.rs | 52-65 | impl Tables | 22979b9 src/pre_tokenizers/unicode_class.rs:56-88 | 无改动（块头） |  |
| src/core/src/pre_tokenizers/unicode_class.rs | 53-56 | fn impl Tables::is_letter | 22979b9 src/pre_tokenizers/unicode_class.rs:57-60 | 无改动 |  |
| src/core/src/pre_tokenizers/unicode_class.rs | 57-60 | fn impl Tables::is_number | 22979b9 src/pre_tokenizers/unicode_class.rs:61-64 | 无改动 |  |
| src/core/src/pre_tokenizers/unicode_class.rs | 61-64 | fn impl Tables::is_ws | 22979b9 src/pre_tokenizers/unicode_class.rs:65-68 | 无改动 |  |
| src/core/src/pre_tokenizers/unicode_class.rs | 67-75 | fn tables | 22979b9 src/pre_tokenizers/unicode_class.rs:98-110 | 有改动（4 行） | 同上：不再构造这四个类 |

## 原文件里没有拷的条目
| 文件 | 来源 | 条目 | 原行 |
|---|---|---|---|
| src/bench/src/main.rs | 1b2b20d examples/segcells.rs | fn impl Setup::uniq_text | 523-525 |
| src/bench/src/main.rs | 1b2b20d examples/segcells.rs | struct InsertWork | 803-807 |
| src/bench/src/main.rs | 1b2b20d examples/segcells.rs | fn pass_insert | 991-1017 |
| src/bench/src/main.rs | 1b2b20d examples/segcells.rs | fn pass_replay | 1019-1065 |
| src/bench/src/main.rs | 1b2b20d examples/segcells.rs | fn pass_split | 1067-1082 |
| src/bench/src/main.rs | 1b2b20d examples/segcells.rs | fn pass_result | 1123-1148 |
| src/bench/src/main.rs | 1b2b20d examples/segcells.rs | fn pass_tokenize | 1150-1181 |
| src/core/src/added_tokens.rs | 22979b9 src/added_tokens.rs | const PARALLEL_SPLIT_MIN | 9-17 |
| src/core/src/added_tokens.rs | 22979b9 src/added_tokens.rs | struct MatchFlags | 87-96 |
| src/core/src/added_tokens.rs | 22979b9 src/added_tokens.rs | struct AddedTokenInfo | 117-123 |
| src/core/src/added_tokens.rs | 22979b9 src/added_tokens.rs | fn impl AddedTokens::configs | 288-294 |
| src/core/src/added_tokens.rs | 22979b9 src/added_tokens.rs | fn impl AddedTokens::id_to_token | 296-299 |
| src/core/src/added_tokens.rs | 22979b9 src/added_tokens.rs | fn impl AddedTokens::token_to_id | 301-304 |
| src/core/src/added_tokens.rs | 22979b9 src/added_tokens.rs | fn impl AddedTokens::is_special | 316-319 |
| src/core/src/added_tokens.rs | 22979b9 src/added_tokens.rs | fn impl AddedTokens::len | 321-324 |
| src/core/src/added_tokens.rs | 22979b9 src/added_tokens.rs | fn impl AddedTokens::is_empty | 326-329 |
| src/core/src/added_tokens.rs | 22979b9 src/added_tokens.rs | fn impl AddedTokens::iter | 331-343 |
| src/core/src/added_tokens.rs | 22979b9 src/added_tokens.rs | fn impl AddedTokens::split | 345-353 |
| src/core/src/added_tokens.rs | 22979b9 src/added_tokens.rs | fn impl AddedTokens::split_with | 355-371 |
| src/core/src/added_tokens.rs | 22979b9 src/added_tokens.rs | fn impl AddedTokens::resolve_match | 589-625 |
| src/core/src/added_tokens.rs | 22979b9 src/added_tokens.rs | fn impl AddedTokens::split_full_scan | 627-653 |
| src/core/src/json_structs.rs | 22979b9 src/json_structs.rs | struct TokenizerConfig | 36-43 |
| src/core/src/json_structs.rs | 22979b9 src/json_structs.rs | fn impl TokenizerConfig::added_token_configs | 46-65 |
| src/core/src/json_structs.rs | 22979b9 src/json_structs.rs | fn impl TokenizerConfig::tokenizer_class | 67-71 |
| src/core/src/json_structs.rs | 22979b9 src/json_structs.rs | fn impl TokenizerConfig::auto_map_tokenizer | 73-85 |
| src/core/src/json_structs.rs | 22979b9 src/json_structs.rs | enum Direction | 126-133 |
| src/core/src/json_structs.rs | 22979b9 src/json_structs.rs | enum TruncationStrategy | 152-161 |
| src/core/src/json_structs.rs | 22979b9 src/json_structs.rs | struct TruncationConfig | 163-175 |
| src/core/src/json_structs.rs | 22979b9 src/json_structs.rs | enum PaddingStrategy | 177-183 |
| src/core/src/json_structs.rs | 22979b9 src/json_structs.rs | struct PaddingConfig | 185-195 |
| src/core/src/json_structs.rs | 22979b9 src/json_structs.rs | struct RawPaddingConfig | 197-216 |
| src/core/src/json_structs.rs | 22979b9 src/json_structs.rs | fn impl From<RawPaddingConfig> for PaddingConfig::from | 219-232 |
| src/core/src/json_structs.rs | 22979b9 src/json_structs.rs | fn impl TruncationConfig::truncate | 236-256 |
| src/core/src/json_structs.rs | 22979b9 src/json_structs.rs | fn default_pad_token | 259-261 |
| src/core/src/json_structs.rs | 22979b9 src/json_structs.rs | fn impl PaddingConfig::target | 264-275 |
| src/core/src/json_structs.rs | 22979b9 src/json_structs.rs | fn impl PaddingConfig::pad | 277-288 |
| src/core/src/json_structs.rs | 22979b9 src/json_structs.rs | enum NormalizerConfig | 291-343 |
| src/core/src/json_structs.rs | 22979b9 src/json_structs.rs | enum PreTokenizerConfig | 345-376 |
| src/core/src/json_structs.rs | 22979b9 src/json_structs.rs | fn default_meta_replacement | 378-380 |
| src/core/src/json_structs.rs | 22979b9 src/json_structs.rs | enum PostProcessorConfig | 416-455 |
| src/core/src/json_structs.rs | 22979b9 src/json_structs.rs | enum DecoderConfig | 457-511 |
| src/core/src/json_structs.rs | 22979b9 src/json_structs.rs | fn default_wp_prefix | 513-515 |
| src/core/src/json_structs.rs | 22979b9 src/json_structs.rs | fn default_space | 517-519 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn __bench_scan_only | 17-36 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn __bench_scan_cl100k_simd | 38-48 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn __bench_scan_cl100k_bulk | 50-63 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn __bench_bulk_prof_reset | 65-73 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn __bench_bulk_prof_report | 75-88 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn __bench_scan_spans | 96-111 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn __bench_scan_fast | 113-128 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn __bench_classify_only | 130-145 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn mod hf_hub_support::make_api | 191-199 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn mod hf_hub_support::validate_model_id | 201-209 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn mod hf_hub_support::from_model_with_token | 211-215 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn mod hf_hub_support::from_model_with_token_and_options | 217-266 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn mod hf_hub_support::from_tiktoken_repo | 268-366 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn mod hf_hub_support::download_tokenizer_json | 368-376 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Error::is_not_found | 415-448 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | const PREFIX_CACHE_MIN_LCP | 451-454 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | const PREFIX_CACHE_MIN_REUSE_TOKENS | 455-457 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | struct PrefixEntry | 459-470 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | struct Reuse | 472-479 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | struct InputCache | 481-502 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn common_prefix_len | 504-521 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn is_hard_reuse_byte | 523-529 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl InputCache::new | 532-537 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl InputCache::clear | 539-543 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl InputCache::reuse_plan | 545-593 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl InputCache::insert | 595-605 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn input_cache_from_env | 608-616 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | struct EncodeSegment | 624-637 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | struct NewToken | 654-676 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl NewToken::new | 679-690 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl NewToken::special | 692-699 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl<'a> EncodeSegment<'a>::special | 703-709 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl<'a> EncodeSegment<'a>::ordinary | 711-717 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | struct NormSplit | 758-769 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl NormSplit::build | 772-805 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl NormSplit::split_raw | 807-813 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl NormSplit::split_norm | 815-821 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::build | 825-828 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::detect_scan_kind | 895-931 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::pre_tokenizer_contains_byte_level | 933-944 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::detect_fused_byte_level | 946-962 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::from_json | 964-968 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::from_file | 976-986 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::from_tiktoken_ranks | 988-1017 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::from_tiktoken_ranks_with_added_tokens | 1019-1082 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::from_tiktoken_str | 1084-1089 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::from_tiktoken_file | 1091-1096 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::from_file_with_options | 1098-1108 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::from_model | 1110-1119 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::from_model_with_options | 1121-1125 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::from_model_with_token | 1127-1133 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::from_model_with_token_and_options | 1135-1143 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::download_tokenizer_json | 1145-1151 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::normalizer | 1153-1156 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::merge_added_tokens | 1158-1202 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::pre_tokenizer | 1204-1207 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::post_processor | 1209-1212 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::model | 1214-1217 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::added_tokens | 1219-1222 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::added_token_configs | 1224-1227 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::add_tokens | 1229-1329 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::decoder | 1331-1334 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::encode | 1338-1342 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::enable_input_cache | 1344-1351 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::enable_segment_cache | 1353-1363 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::share_segment_cache_from | 1365-1379 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::segment_cache_stats | 1381-1384 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::encode_with_special_tokens | 1386-1399 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::__bench_distinct_words | 1401-1433 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::__check_atoms | 1435-1441 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::__bench_merge_distinct | 1443-1478 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::encode_ordinary | 1480-1482 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::encode_with_policy | 1484-1496 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::encode_segments | 1498-1519 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::encode_segments_unpadded | 1521-1553 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::truncation | 1649-1652 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::set_truncation | 1654-1657 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::padding | 1659-1662 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::set_padding | 1664-1667 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::encode_inner | 1669-1679 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::pad | 1711-1720 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::tokenize_pre_tokenized | 1806-1882 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::tokenize_splits_cached | 1884-1894 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::tokenize_split | 1896-1911 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::encode_batch | 1913-1920 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::encode_batch_with_policy | 1922-1934 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::encode_batch_unpadded | 1936-1949 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::set_post_processor | 1951-1955 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::set_normalizer | 1957-1960 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::num_special_tokens_to_add | 1971-1975 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::decode | 1979-2005 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::decode_tokens | 2007-2017 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::decode_batch | 2019-2029 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::id_to_token | 2033-2042 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::token_to_id | 2044-2055 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::is_special_token | 2084-2089 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::build_pre_tokenized | 2093-2097 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::build_pre_tokenized_with | 2099-2150 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::build_pre_tokenized_two_stage | 2152-2199 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl Tokenizer::build_pre_tokenized_ordinary | 2201-2220 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn split_on_unbridgeable_bigrams | 2230-2281 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | struct DecodeStream | 2287-2296 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl DecodeStream::new | 2299-2306 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn impl DecodeStream::step | 2308-2321 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn decode_stream_step | 2324-2389 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn mod local_tests::is_not_found_detects_io_not_found | 2404-2408 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn mod local_tests::is_not_found_rejects_other_io_and_error_kinds | 2410-2416 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn mod local_tests::from_json_with_options_propagates_pcre2_limits | 2418-2448 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn mod local_tests::vocab_size_of | 2450-2457 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn mod local_tests::vocab_size_matches_huggingface_across_added_token_overlaps | 2459-2508 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn mod local_tests::duplicate_added_token_contents_are_rejected_at_construction | 2510-2535 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn mod local_tests::vocab_size_only_counts_resolvable_ids | 2537-2562 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn mod local_tests::tokenizer_json | 2566-2609 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn mod local_tests::tokenizer_of | 2611-2613 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn mod local_tests::add_tokens_pads_a_tokenizer_up_to_an_embedding_count | 2615-2640 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn mod local_tests::add_tokens_matches_huggingface | 2642-2693 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn mod local_tests::lowercase_normalizer_matches_huggingface | 2695-2724 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn mod local_tests::add_tokens_is_idempotent | 2726-2755 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn mod local_tests::add_tokens_collapses_repeats_within_one_batch | 2757-2772 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn mod local_tests::add_tokens_promotes_an_existing_token_to_special | 2774-2787 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn mod local_tests::add_tokens_keeps_the_id_of_a_string_the_model_already_has | 2789-2801 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn mod local_tests::added_tokens_are_recognized_when_encoding | 2803-2818 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn mod local_tests::input_cache_clear_drops_entries | 2820-2828 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn mod local_tests::encode_policy_skips_only_special_added_tokens | 2832-2862 |
| src/core/src/lib.rs | 22979b9 src/lib.rs | fn mod local_tests::encode_policy_default_is_unchanged_behavior | 2864-2873 |
| src/core/src/lib.rs | 1b2b20d src/lib.rs | fn __bench_scan_text_segment | 28-53 |
| src/core/src/lib.rs | 1b2b20d src/lib.rs | fn __bench_scan_only | 76-95 |
| src/core/src/lib.rs | 1b2b20d src/lib.rs | fn __bench_scan_cl100k_simd | 97-107 |
| src/core/src/lib.rs | 1b2b20d src/lib.rs | fn __bench_scan_cl100k_bulk | 109-122 |
| src/core/src/lib.rs | 1b2b20d src/lib.rs | fn __bench_bulk_prof_reset | 124-132 |
| src/core/src/lib.rs | 1b2b20d src/lib.rs | fn __bench_bulk_prof_report | 134-147 |
| src/core/src/lib.rs | 1b2b20d src/lib.rs | fn __bench_scan_spans | 155-170 |
| src/core/src/lib.rs | 1b2b20d src/lib.rs | fn __bench_scan_fast | 172-187 |
| src/core/src/lib.rs | 1b2b20d src/lib.rs | fn __bench_classify_only | 189-204 |
| src/core/src/models.rs | 22979b9 src/models.rs | fn impl Model::tokenize | 39-44 |
| src/core/src/models.rs | 22979b9 src/models.rs | fn impl Model::tokenize_into | 46-53 |
| src/core/src/models.rs | 22979b9 src/models.rs | fn impl Model::tokenize_into_fused | 55-63 |
| src/core/src/models.rs | 22979b9 src/models.rs | fn impl Model::tokenize_batch_fused | 65-77 |
| src/core/src/models.rs | 22979b9 src/models.rs | fn impl Model::__check_atoms | 79-85 |
| src/core/src/models.rs | 22979b9 src/models.rs | fn impl Model::__bench_merge_words | 87-91 |
| src/core/src/models.rs | 22979b9 src/models.rs | fn impl Model::tokenize_scanned_segment_rec | 106-119 |
| src/core/src/models.rs | 22979b9 src/models.rs | fn impl Model::id_to_token | 121-126 |
| src/core/src/models.rs | 22979b9 src/models.rs | fn impl Model::supports_fused_byte_level | 142-148 |
| src/core/src/models.rs | 22979b9 src/models.rs | fn impl Model::has_dropout | 150-155 |
| src/core/src/models.rs | 22979b9 src/models.rs | fn impl Model::bigram_bridge_table | 157-163 |
| src/core/src/post_processors.rs | 22979b9 src/post_processors.rs | enum Error | 8-18 |
| src/core/src/post_processors.rs | 22979b9 src/post_processors.rs | enum SequenceId | 22-27 |
| src/core/src/post_processors.rs | 22979b9 src/post_processors.rs | enum TemplatePiece | 29-34 |
| src/core/src/post_processors.rs | 22979b9 src/post_processors.rs | fn impl Encoding for Vec<u32>::ids | 57-59 |
| src/core/src/post_processors.rs | 22979b9 src/post_processors.rs | fn impl Encoding for Vec<u32>::with_capacity | 60-62 |
| src/core/src/post_processors.rs | 22979b9 src/post_processors.rs | fn impl Encoding for Vec<u32>::extend_sequence | 63-65 |
| src/core/src/post_processors.rs | 22979b9 src/post_processors.rs | fn impl Encoding for Vec<u32>::extend_special | 66-68 |
| src/core/src/post_processors.rs | 22979b9 src/post_processors.rs | fn impl Encoding for ProcessedEncoding::ids | 91-93 |
| src/core/src/post_processors.rs | 22979b9 src/post_processors.rs | fn impl Encoding for ProcessedEncoding::with_capacity | 94-100 |
| src/core/src/post_processors.rs | 22979b9 src/post_processors.rs | fn impl Encoding for ProcessedEncoding::extend_sequence | 101-108 |
| src/core/src/post_processors.rs | 22979b9 src/post_processors.rs | fn impl Encoding for ProcessedEncoding::extend_special | 109-116 |
| src/core/src/post_processors.rs | 22979b9 src/post_processors.rs | struct SpecialTokenDef | 119-128 |
| src/core/src/post_processors.rs | 22979b9 src/post_processors.rs | struct TemplateProcessing | 130-141 |
| src/core/src/post_processors.rs | 22979b9 src/post_processors.rs | fn impl TemplateProcessing::from_config | 144-182 |
| src/core/src/post_processors.rs | 22979b9 src/post_processors.rs | fn impl TemplateProcessing::apply_single | 184-206 |
| src/core/src/post_processors.rs | 22979b9 src/post_processors.rs | enum PostProcessor | 211-221 |
| src/core/src/post_processors.rs | 22979b9 src/post_processors.rs | fn impl PostProcessor::from_config | 224-255 |
| src/core/src/post_processors.rs | 22979b9 src/post_processors.rs | fn impl PostProcessor::post_process_single | 257-272 |
| src/core/src/post_processors.rs | 1b2b20d src/post_processors.rs | fn mod bench::__bench_result_arrays | 282-294 |
| src/core/src/pre_tokenized.rs | 22979b9 src/pre_tokenized.rs | fn parallel_job_count | 3-10 |
| src/core/src/pre_tokenized.rs | 22979b9 src/pre_tokenized.rs | const CHUNKS_PER_THREAD | 12-20 |
| src/core/src/pre_tokenized.rs | 22979b9 src/pre_tokenized.rs | const MIN_CHUNK_BYTES | 22-23 |
| src/core/src/pre_tokenized.rs | 22979b9 src/pre_tokenized.rs | fn chunk_count | 25-30 |
| src/core/src/pre_tokenized.rs | 22979b9 src/pre_tokenized.rs | fn job_range | 32-38 |
| src/core/src/pre_tokenized.rs | 22979b9 src/pre_tokenized.rs | const PARALLEL_CONCAT_MIN | 40-41 |
| src/core/src/pre_tokenized.rs | 22979b9 src/pre_tokenized.rs | fn concat_parts | 43-77 |
| src/core/src/pre_tokenized.rs | 22979b9 src/pre_tokenized.rs | struct Split | 79-90 |
| src/core/src/pre_tokenized.rs | 22979b9 src/pre_tokenized.rs | struct PreTokenizedString | 92-101 |
| src/core/src/pre_tokenized.rs | 22979b9 src/pre_tokenized.rs | fn impl PreTokenizedString::from_text | 104-120 |
| src/core/src/pre_tokenized.rs | 22979b9 src/pre_tokenized.rs | fn impl PreTokenizedString::new | 122-125 |
| src/core/src/pre_tokenized.rs | 22979b9 src/pre_tokenized.rs | fn impl PreTokenizedString::buffer | 127-130 |
| src/core/src/pre_tokenized.rs | 22979b9 src/pre_tokenized.rs | fn impl PreTokenizedString::splits | 132-135 |
| src/core/src/pre_tokenized.rs | 22979b9 src/pre_tokenized.rs | fn impl PreTokenizedString::split_text | 137-140 |
| src/core/src/pre_tokenized.rs | 22979b9 src/pre_tokenized.rs | fn impl PreTokenizedString::set_buffer | 142-149 |
| src/core/src/pre_tokenized.rs | 22979b9 src/pre_tokenized.rs | fn impl PreTokenizedString::refine_splits | 151-157 |
| src/core/src/pre_tokenized.rs | 22979b9 src/pre_tokenized.rs | fn impl PreTokenizedString::tokenize | 159-192 |
| src/core/src/pre_tokenized.rs | 22979b9 src/pre_tokenized.rs | fn impl PreTokenizedString::tokenize_batched | 194-219 |
| src/core/src/pre_tokenized.rs | 22979b9 src/pre_tokenized.rs | fn impl PreTokenizedString::tokenize_sequential_pub | 221-227 |
| src/core/src/pre_tokenized.rs | 22979b9 src/pre_tokenized.rs | fn impl PreTokenizedString::tokenize_sequential | 229-246 |
| src/core/src/pre_tokenized.rs | 22979b9 src/pre_tokenized.rs | const SCAN_FUSED_PARALLEL_MIN | 249-250 |
| src/core/src/pre_tokenized.rs | 22979b9 src/pre_tokenized.rs | fn scans_whole | 252-257 |
| src/core/src/pre_tokenized.rs | 22979b9 src/pre_tokenized.rs | type IdsWithBounds | 292-294 |
| src/core/src/pre_tokenized.rs | 22979b9 src/pre_tokenized.rs | fn tokenize_scanned_with_bounds | 296-346 |
| src/core/src/pre_tokenizers.rs | 22979b9 src/pre_tokenizers.rs | enum Error | 19-35 |
| src/core/src/pre_tokenizers.rs | 22979b9 src/pre_tokenizers.rs | enum PreTokenizer | 37-43 |
| src/core/src/pre_tokenizers.rs | 22979b9 src/pre_tokenizers.rs | fn impl PreTokenizer::from_config | 46-49 |
| src/core/src/pre_tokenizers.rs | 22979b9 src/pre_tokenizers.rs | fn impl PreTokenizer::from_config_with_limits | 51-76 |
| src/core/src/pre_tokenizers.rs | 22979b9 src/pre_tokenizers.rs | fn impl PreTokenizer::pre_tokenize | 78-90 |
| src/core/src/segment_cache.rs | 22979b9 src/segment_cache.rs | fn impl SegmentCache::max_bytes | 279-282 |
| src/core/src/segment_cache.rs | 22979b9 src/segment_cache.rs | fn impl SegmentCache::can_cache | 303-307 |
| src/core/src/segment_cache.rs | 22979b9 src/segment_cache.rs | fn from_env | 370-378 |
| src/core/src/segment_cache.rs | 1b2b20d src/segment_cache.rs | fn mod bench::__bench_segcache_fixed_key | 509-515 |
| src/core/src/segment_cache.rs | 1b2b20d src/segment_cache.rs | fn mod bench::__bench_segcache_get | 523-540 |
| src/core/src/tiktoken.rs | 22979b9 src/tiktoken.rs | const QWEN2_PATTERN | 44-54 |
| src/core/src/tiktoken.rs | 22979b9 src/tiktoken.rs | const QWEN35_PATTERN | 56-66 |
| src/core/src/tiktoken.rs | 22979b9 src/tiktoken.rs | const TEKKEN_PATTERN | 68-79 |
| src/core/src/tiktoken.rs | 22979b9 src/tiktoken.rs | const O200K_BASE_PATTERN | 81-91 |
| src/core/src/tiktoken.rs | 22979b9 src/tiktoken.rs | const KIMI_PATTERN | 93-115 |
| src/core/src/tiktoken.rs | 22979b9 src/tiktoken.rs | const KIMI_RESERVED_SPECIAL_TOKENS | 117-120 |
| src/core/src/tiktoken.rs | 22979b9 src/tiktoken.rs | const DEEPSEEK_SPLIT1_PATTERN | 122-132 |
| src/core/src/tiktoken.rs | 22979b9 src/tiktoken.rs | const DEEPSEEK_SPLIT2_PATTERN | 133-135 |
| src/core/src/tiktoken.rs | 22979b9 src/tiktoken.rs | const DEEPSEEK_SPLIT3_PATTERN | 136-140 |
| src/core/src/tiktoken.rs | 22979b9 src/tiktoken.rs | enum TiktokenFamily | 142-152 |
| src/core/src/tiktoken.rs | 22979b9 src/tiktoken.rs | fn impl TiktokenFamily::detect | 155-169 |
| src/core/src/tiktoken.rs | 22979b9 src/tiktoken.rs | struct TiktokenConfig | 172-188 |
| src/core/src/tiktoken.rs | 22979b9 src/tiktoken.rs | fn impl TiktokenConfig::new | 191-197 |
| src/core/src/tiktoken.rs | 22979b9 src/tiktoken.rs | fn impl TiktokenConfig::cl100k_base | 199-211 |
| src/core/src/tiktoken.rs | 22979b9 src/tiktoken.rs | fn impl TiktokenConfig::o200k_base | 213-222 |
| src/core/src/tiktoken.rs | 22979b9 src/tiktoken.rs | fn impl TiktokenConfig::kimi | 224-260 |
| src/core/src/tiktoken.rs | 22979b9 src/tiktoken.rs | fn impl TiktokenConfig::from_preset | 262-273 |
| src/core/src/tiktoken.rs | 22979b9 src/tiktoken.rs | fn parse_tiktoken_model | 276-306 |
| src/core/src/tiktoken.rs | 22979b9 src/tiktoken.rs | fn base64_decode | 308-342 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | type TokenId | 20-20 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | const MERGE_GRID_DIM | 47-51 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | struct MergeMap | 57-63 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | const EMPTY_KEY | 65-65 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl MergeMap::new | 68-74 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl MergeMap::from_parsed | 76-100 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl MergeMap::get | 102-120 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl MergeMap::len | 122-124 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | struct BigramBridgeTable | 127-137 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl BigramBridgeTable::is_bridgeable | 140-144 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn build_bigram_bridge_table | 147-162 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn pack_pair | 164-167 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn fx_hash | 169-172 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | const FLAT_CACHE_BITS | 214-214 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | const EMPTY_SLOT | 215-215 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | struct CacheSlot | 217-225 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | struct FlatCache | 227-235 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl FlatCache::new | 238-240 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl FlatCache::with_bits | 242-264 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl FlatCache::clear | 266-273 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl FlatCache::hash_str | 275-295 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl FlatCache::get | 297-319 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl FlatCache::insert | 321-369 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl PretokenCache::get | 841-849 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl PretokenCache::get_by_key | 851-854 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl PretokenCache::insert | 961-969 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn push_symbol | 1043-1054 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | struct GrowTimer | 1056-1057 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl Drop for GrowTimer::drop | 1060-1067 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | const SHARED_PT_BITS | 1070-1073 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | struct SharedPtSlot | 1075-1085 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | struct SharedPretokenCache | 1087-1100 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl SharedPretokenCache::new | 1103-1116 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl SharedPretokenCache::get | 1118-1143 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl SharedPretokenCache::insert | 1145-1174 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | const CACHE_SHARDS | 1197-1197 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | const SHARED_SHARD_BITS | 1199-1200 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | struct SharedCache | 1202-1210 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl SharedCache::new | 1213-1219 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl SharedCache::shard_index | 1221-1226 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl SharedCache::get_into | 1228-1234 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl SharedCache::insert | 1236-1242 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | enum Decomposition | 2340-2344 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn encoding_decomposition | 2346-2389 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn tiktoken_split | 2437-2479 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl Bpe::new | 2482-2484 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl Bpe::from_tiktoken_ranks | 3217-3266 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl Bpe::is_compatible_token_pair | 3268-3303 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl Bpe::next_match | 3305-3308 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl Bpe::tokenize | 3310-3314 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl Bpe::tokenize_into | 3316-3385 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl Bpe::merge_all_encoded_into | 3387-3413 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl Bpe::push_initial_symbols | 3415-3486 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl Bpe::merge_small_raw | 3579-3669 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl Bpe::whole_pretoken_id | 3760-3786 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl Bpe::merge_all_raw_ext_ref | 4354-4379 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl Bpe::init_merge_heap | 4381-4391 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl Bpe::run_merge_loop | 4393-4472 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl Bpe::tokenize_into_fused | 4474-4512 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl Bpe::fused_one | 4514-4533 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl Bpe::tokenize_batch_fused | 4705-4730 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl Bpe::tokenize_scanned_segment_rec | 4927-4967 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl Bpe::splittable_bigram_bridge_table | 4969-4984 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl Bpe::supports_fused_byte_level | 4986-4991 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl Bpe::has_dropout | 4993-4995 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl Bpe::has_word_affixes | 4997-5002 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl Bpe::id_to_token | 5004-5006 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl Clone for Bpe::clone | 5018-5056 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl fmt::Debug for Bpe::fmt | 5060-5065 |
| src/core/src/models/bpe.rs | 22979b9 src/models/bpe.rs | fn impl PartialEq for Bpe::eq | 5069-5082 |
| src/core/src/pre_tokenizers/byte_level.rs | 22979b9 src/pre_tokenizers/byte_level.rs | const BYTE_TO_UTF8 | 39-43 |
| src/core/src/pre_tokenizers/byte_level.rs | 22979b9 src/pre_tokenizers/byte_level.rs | const BYTE_TO_UTF8_LEN | 45-46 |
| src/core/src/pre_tokenizers/byte_level.rs | 22979b9 src/pre_tokenizers/byte_level.rs | const build_byte_to_utf8 | 48-61 |
| src/core/src/pre_tokenizers/byte_level.rs | 22979b9 src/pre_tokenizers/byte_level.rs | const build_byte_to_utf8_len | 63-72 |
| src/core/src/pre_tokenizers/byte_level.rs | 22979b9 src/pre_tokenizers/byte_level.rs | fn encode_bytes_bulk | 74-92 |
| src/core/src/pre_tokenizers/byte_level.rs | 22979b9 src/pre_tokenizers/byte_level.rs | fn encode_bytes_into | 94-102 |
| src/core/src/pre_tokenizers/byte_level.rs | 22979b9 src/pre_tokenizers/byte_level.rs | fn encode_bytes | 104-111 |
| src/core/src/pre_tokenizers/byte_level.rs | 22979b9 src/pre_tokenizers/byte_level.rs | const GPT2_PATTERN | 113-125 |
| src/core/src/pre_tokenizers/byte_level.rs | 22979b9 src/pre_tokenizers/byte_level.rs | fn default_true | 127-129 |
| src/core/src/pre_tokenizers/byte_level.rs | 22979b9 src/pre_tokenizers/byte_level.rs | struct ByteLevelRaw | 131-140 |
| src/core/src/pre_tokenizers/byte_level.rs | 22979b9 src/pre_tokenizers/byte_level.rs | struct ByteLevel | 142-162 |
| src/core/src/pre_tokenizers/byte_level.rs | 22979b9 src/pre_tokenizers/byte_level.rs | type impl TryFrom<ByteLevelRaw> for ByteLevel::Error | 165-165 |
| src/core/src/pre_tokenizers/byte_level.rs | 22979b9 src/pre_tokenizers/byte_level.rs | fn impl TryFrom<ByteLevelRaw> for ByteLevel::try_from | 167-178 |
| src/core/src/pre_tokenizers/byte_level.rs | 22979b9 src/pre_tokenizers/byte_level.rs | fn impl ByteLevel::from_config | 182-198 |
| src/core/src/pre_tokenizers/byte_level.rs | 22979b9 src/pre_tokenizers/byte_level.rs | fn impl ByteLevel::is_bulk_only | 200-205 |
| src/core/src/pre_tokenizers/byte_level.rs | 22979b9 src/pre_tokenizers/byte_level.rs | fn impl ByteLevel::is_gpt2_regex_only | 207-212 |
| src/core/src/pre_tokenizers/byte_level.rs | 22979b9 src/pre_tokenizers/byte_level.rs | fn impl ByteLevel::pre_tokenize | 214-288 |
| src/core/src/pre_tokenizers/byte_level.rs | 22979b9 src/pre_tokenizers/byte_level.rs | fn impl ByteLevel::pre_tokenize_bulk | 290-322 |
| src/core/src/pre_tokenizers/scan.rs | 22979b9 src/pre_tokenizers/scan.rs | fn recognize | 44-62 |
| src/core/src/pre_tokenizers/scan.rs | 22979b9 src/pre_tokenizers/scan.rs | fn recognize_deepseek | 64-73 |
| src/core/src/pre_tokenizers/scan.rs | 22979b9 src/pre_tokenizers/scan.rs | fn is_ds_cjk | 75-84 |
| src/core/src/pre_tokenizers/scan.rs | 22979b9 src/pre_tokenizers/scan.rs | fn is_letter | 87-95 |
| src/core/src/pre_tokenizers/scan.rs | 22979b9 src/pre_tokenizers/scan.rs | fn is_number | 96-104 |
| src/core/src/pre_tokenizers/scan.rs | 22979b9 src/pre_tokenizers/scan.rs | fn is_ws | 105-113 |
| src/core/src/pre_tokenizers/scan.rs | 22979b9 src/pre_tokenizers/scan.rs | fn is_han | 114-118 |
| src/core/src/pre_tokenizers/scan.rs | 22979b9 src/pre_tokenizers/scan.rs | fn is_ugroup | 119-130 |
| src/core/src/pre_tokenizers/scan.rs | 22979b9 src/pre_tokenizers/scan.rs | fn is_lgroup | 131-142 |
| src/core/src/pre_tokenizers/scan.rs | 22979b9 src/pre_tokenizers/scan.rs | fn run_member | 143-148 |
| src/core/src/pre_tokenizers/scan.rs | 22979b9 src/pre_tokenizers/scan.rs | fn is_mark | 149-154 |
| src/core/src/pre_tokenizers/scan.rs | 22979b9 src/pre_tokenizers/scan.rs | fn is_prefix | 155-159 |
| src/core/src/pre_tokenizers/scan.rs | 22979b9 src/pre_tokenizers/scan.rs | fn is_punct | 160-164 |
| src/core/src/pre_tokenizers/scan.rs | 22979b9 src/pre_tokenizers/scan.rs | fn contraction_len | 166-179 |
| src/core/src/pre_tokenizers/scan.rs | 22979b9 src/pre_tokenizers/scan.rs | fn char_at | 181-192 |
| src/core/src/pre_tokenizers/scan.rs | 22979b9 src/pre_tokenizers/scan.rs | const SWAR_HI | 194-195 |
| src/core/src/pre_tokenizers/scan.rs | 22979b9 src/pre_tokenizers/scan.rs | fn ascii_lower_run_end | 197-229 |
| src/core/src/pre_tokenizers/scan.rs | 22979b9 src/pre_tokenizers/scan.rs | fn ascii_alpha_run_end | 231-267 |
| src/core/src/pre_tokenizers/scan.rs | 22979b9 src/pre_tokenizers/scan.rs | const punct_trailing_bytes | 269-285 |
| src/core/src/pre_tokenizers/scan.rs | 22979b9 src/pre_tokenizers/scan.rs | fn newline_chunk_bounds | 287-391 |
| src/core/src/pre_tokenizers/scan.rs | 22979b9 src/pre_tokenizers/scan.rs | fn space_boundary | 393-412 |
| src/core/src/pre_tokenizers/scan.rs | 22979b9 src/pre_tokenizers/scan.rs | fn scan_core | 414-720 |
| src/core/src/pre_tokenizers/scan.rs | 22979b9 src/pre_tokenizers/scan.rs | fn gpt2_contraction_len | 722-731 |
| src/core/src/pre_tokenizers/scan.rs | 22979b9 src/pre_tokenizers/scan.rs | fn scan_core_gpt2 | 733-805 |
| src/core/src/pre_tokenizers/scan.rs | 22979b9 src/pre_tokenizers/scan.rs | fn scan_core_deepseek | 807-1043 |
| src/core/src/pre_tokenizers/scan.rs | 22979b9 src/pre_tokenizers/scan.rs | fn scan_seq | 1045-1056 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | fn classify_block | 74-96 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | fn classify_block_neon | 157-236 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | struct BlockCache | 553-559 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | fn impl BlockCache::new | 562-569 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | fn impl BlockCache::at | 570-580 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | fn run_end | 583-604 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | fn last_nl_in | 606-628 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | fn class_bit | 646-650 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | fn scan_cl100k_ascii | 652-741 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | fn run_end_trailing_nl | 743-759 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | const MIN_BULK_STRETCH | 904-906 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | fn is_word_cut | 923-939 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | fn cut_before | 941-952 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | fn cut_after | 954-965 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | fn impl BulkStarts::spans | 998-1008 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | struct SpanIter | 1011-1020 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | type impl Iterator for SpanIter<'_>::Item | 1023-1023 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | fn impl Iterator for SpanIter<'_>::next | 1025-1046 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | fn qwen35_rep | 1149-1157 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | fn o200k_family_rep | 1216-1223 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | fn o200k_family_reps | 1225-1254 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | fn cl100k_rep_fast | 1256-1260 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | fn deepseek_rep_fast | 1277-1281 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | fn deepseek_reps | 1283-1296 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | fn deepseek_rep | 1298-1321 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | fn next_o200k_hard | 1427-1444 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | fn o200k_hard | 1446-1457 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | fn kimi_rep | 1459-1471 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | fn o200k_easy_rep | 1473-1491 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | fn scan_o200k_easy | 1493-1532 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | const REP_BOTH | 1550-1552 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | fn decode_multibyte | 1610-1630 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | fn gpt2_bulk_starts | 1794-1896 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | const DS_VL | 1900-1903 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | const DS_VP | 1904-1904 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | const DS_CL | 1905-1905 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | const DS_CP | 1906-1906 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | const DS_CG | 1907-1907 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | struct DsClasses | 1909-1927 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | fn classify_block_ds | 1929-1998 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | fn classify_block_ds | 2000-2009 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | fn classify_block_ds_scalar | 2011-2053 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | fn digit_groups_of_3 | 2055-2122 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | fn try_scan_deepseek_bulk | 2124-2160 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | fn deepseek_bulk_starts | 2162-2323 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | fn scan_deepseek_transcoded | 2325-2345 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | fn __bench_transcode_phases | 2347-2378 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | const mod prof::PHASES | 2387-2395 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | fn try_scan_cl100k_bulk | 2402-2414 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | fn scan_cl100k_bulk | 2797-2807 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | fn o200k_bulk_starts_side | 2858-2872 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | fn mod avx2::classify_block | 3672-3690 |
| src/core/src/pre_tokenizers/scan_simd.rs | 22979b9 src/pre_tokenizers/scan_simd.rs | fn mod avx2::classify_block_ds | 3728-3764 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | struct SplitCache | 20-28 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | const INCREMENTAL_MIN_PREFIX | 30-31 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | const LOOKAHEAD_MARGIN | 33-38 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | fn impl Pcre2Limits::has_any | 51-56 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | fn impl Pcre2Limits::apply_to_source | 58-75 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | struct Pcre2Regex | 78-85 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | fn impl std::fmt::Debug for Pcre2Regex::fmt | 93-95 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | fn impl Clone for Pcre2Regex::clone | 99-115 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | const MIN_CHUNK_SIZE | 118-120 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | fn max_parallel | 122-132 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | const CHUNK_OVERLAP | 134-141 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | enum Pattern | 143-150 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | fn impl Pattern::source | 153-159 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | enum SplitBehavior | 162-177 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | struct SplitConfig | 179-187 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | static SPLIT_ID_COUNTER | 189-190 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | struct Split | 192-221 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | fn try_compile_pcre2_regexes | 223-263 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | fn has_class_intersection | 265-305 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | fn is_escaped | 307-315 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | fn compile_regexes | 317-324 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | type impl TryFrom<SplitConfig> for Split::Error | 327-327 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | fn impl TryFrom<SplitConfig> for Split::try_from | 329-331 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | fn impl Split::from_parts | 335-353 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | fn impl Split::isolated_source | 355-360 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | fn impl Split::scan_kind | 362-380 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | fn impl Split::from_split_config_with_limits | 382-394 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | fn impl Split::from_config | 396-402 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | fn impl Split::from_config_with_limits | 404-415 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | fn impl Split::pre_tokenize | 417-467 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | fn impl Split::pre_tokenize_pcre2_isolated | 469-565 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | fn impl Split::find_matches_pcre2_parallel | 567-633 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | fn impl Split::split | 635-649 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | fn impl Split::find_segments | 651-671 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | fn impl Split::find_segments_seq | 673-703 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | fn impl Split::find_matches_fancy_parallel | 705-776 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | fn impl Split::apply_behavior | 778-843 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | struct ChunkScan | 846-855 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | fn stitch_chunk_matches | 857-927 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | fn chunk_trusted_end | 929-938 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | fn matches_to_segments | 940-960 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | fn lookahead_safe_limit | 962-986 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | fn common_prefix_len | 988-1010 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | fn find_matches_pcre2 | 1012-1015 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | fn scan_pcre2 | 1017-1070 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | fn next_match_pcre2 | 1072-1086 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | fn find_matches_pcre2_from | 1088-1102 |
| src/core/src/pre_tokenizers/split.rs | 22979b9 src/pre_tokenizers/split.rs | fn snap_char_ceil | 1104-1111 |
| src/core/src/pre_tokenizers/unicode_class.rs | 22979b9 src/pre_tokenizers/unicode_class.rs | fn impl Tables::is_han | 69-72 |
| src/core/src/pre_tokenizers/unicode_class.rs | 22979b9 src/pre_tokenizers/unicode_class.rs | fn impl Tables::is_ugroup | 73-77 |
| src/core/src/pre_tokenizers/unicode_class.rs | 22979b9 src/pre_tokenizers/unicode_class.rs | fn impl Tables::is_lgroup | 78-82 |
| src/core/src/pre_tokenizers/unicode_class.rs | 22979b9 src/pre_tokenizers/unicode_class.rs | fn impl Tables::is_psym | 83-87 |
| src/core/src/pre_tokenizers/unicode_class.rs | 22979b9 src/pre_tokenizers/unicode_class.rs | fn is_word_char | 90-96 |
