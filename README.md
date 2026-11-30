# fastokens 分段性能分析

本分支收录 fastokens 0.3.4（加段缓存）分段性能分析用到的两套代码，用于比较 ARM（aarch64）与 x86-64 两台机器上一次 `encode` 调用各段的开销。两套代码各在一个目录里，互不依赖。

| 目录 | 内容 | 从哪里看起 |
|---|---|---|
| `t21-cell-kit/` | 按段 cell 测量包：一次调用划成 A–H 段，每段由一个独立进程（cell）测量，配合 `perf stat` 与火焰图得到每段的计数与成分。包括 Python 驱动、外层采集脚本、结果处理脚本、Rust 二进制单元 `segcells` 的源码，以及出包脚本和自带测试 | `t21-cell-kit/README.zh-CN.md` |
| `t46-seg-programs/` | 切段独立程序：B-split、D-tokenize、A-result、C-hits、D-prod、F-main 六个程序各自带一份所需的 fastokens 源码，不依赖 fastokens crate；另有生成测试数据的 `gen-data` | `t46-seg-programs/README.zh-CN.md`；讲义 `t46-seg-programs/fastokens-seg-programs.zh-CN.html` |

两套代码测的都是单线程（线程池关闭），使用同一份 GLM-5.2 模拟 agent 流量。
