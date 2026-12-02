# DeepEP-Ascend 通信原理

基于 DeepEP-Ascend V1.1 源码，提交 `f5ea3045ba7f5c181b10f804f1eabd572db7b431`。本文以 MoE 的 EP Dispatch / Combine 为主，兼顾 Bucket、PP 和 Engram。结论来自源码、测试逻辑与示例推演，未在昇腾设备上实测。

DeepEP-Ascend 把 MoE 的动态 all-to-all 实现为设备侧的一组直接写入。Dispatch 把一个 token 发给它命中的各个 rank，每个 rank 接收一份，再展开到本地专家。Combine 把这些专家的结果按 token 在本 rank 先合成一份，再发回 token 的源 rank 做最终求和。路由和收发位置由内核计算，接收方通过预先注册的通信缓冲区承接数据。当前这条 EP 路径要求整个 EP group 在同一 scale-up 域。 [Dispatch 路由](../deep_ep/include/deep_ep/impls/ep/dispatch.hpp#L164) · [Combine 入口检查](../csrc/buffers/ep.hpp#L595)

## Rank 是什么

`rank` 是一个进程在某个通信组里的编号，从 `0` 开始。通信组（`ProcessGroup`）是一组参与同一批通信操作的进程。DeepEP 的常见部署是每个进程绑定一张 NPU，因此「向 rank 1 发数据」就是把数据发到当前组内编号为 1 的进程所使用的 NPU。 [测试进程与 NPU 的绑定](../deep_ep/utils/envs.py#L94)

- **全局 rank** 是进程在整个分布式任务中的编号，由 `dist.get_rank()` 取得。
- **EP 组内 rank** 是同一进程在专家并行组中的编号，由 `ep_group.rank()` 取得。`EPBuffer` 将它保存为 `rank_idx`，将 `ep_group.size()` 保存为 `num_ranks`。 [EPBuffer 读取组内编号](../deep_ep/buffers/ep.py#L209)
- **本机 NPU 编号** 是进程在本机选择的设备索引，例如 `npu:1`。仓库的测试用本机进程编号 `local_rank` 来选择 NPU。 [测试设备选择](../deep_ep/utils/envs.py#L99)

例如，两台机器各运行 4 个进程，每个进程按本机编号绑定 NPU。如果 EP 组只包含全局 rank 5 和 6，同一进程的三种编号可以分别是 `5`、`0` 和 `1`。

```text
                  Global rank     EP group rank     Device on node 1
  Process A           5                 0                 npu:1
  Process B           6                 1                 npu:2
```

本文的 Dispatch 和 Combine 都用 **EP 组内 rank** 表示通信两端。源 rank 指 token 原来所在的进程，目标 rank 指持有所选专家的进程。例如，进程 A 的 token 命中进程 B 的专家时，Dispatch 从 EP rank 0 发往 EP rank 1，Combine 把专家结果送回 EP rank 0。

## 1. 建链、寻址与数据搬运

Python 的 `EPBuffer` 把 PyTorch `ProcessGroup` 交给 C++ 扩展。初始化时，各 rank 发现拓扑、分配 NPU 内存、经由 `ProcessGroup` 交换端点信息，再通过 HCOMM 注册缓冲区、建立通道并把远端地址和队列信息放进设备侧 `DeviceContext`。后续由 DeepJIT 按 rank 数、top-k、数据类型等参数特化并启动 Ascend C 内核，token 数据由设备侧直接搬运。 [ProcessGroup 信息交换](../csrc/comm/process_group.hpp#L19) · [HCOMM 初始化](../csrc/kernels/comm/hcomm.hpp#L92) · [Dispatch 内核启动](../csrc/kernels/ep/dispatch.hpp#L20)

```text
Initialization
  Python EPBuffer -> C++ Context -> discover topology and allocate NPU memory
                                  -> exchange endpoint metadata via ProcessGroup
                                  -> register memory and open HCOMM channels
                                  -> upload peer addresses and queues to NPU

Data path
  NPU A: input GM -> URMA write -------------------> NPU B: registered recv GM
         counters -> UBMEM mapped store / atomic -->        workspace counters
         local x -> local copy via UB -------------> NPU A: local recv GM
```

GM 是设备全局内存，UB 是向量核的本地缓冲区，UBMEM 是让内核访问对端已注册显存的映射能力。缓冲区之所以称为「对称」，是因为各 rank 按协议使用相同的布局和偏移，且各自的基地址可通过注册信息查到。比如本地某计数槽到缓冲区锚点的偏移是 `delta`，对端同一计数槽的地址就是 `peer_base + delta`。对称寻址既用于 UBMEM 直接访问，也用于计算 URMA 请求里的远端地址。 [设备侧对称寻址](../deep_ep/include/deep_ep/layout/common/context.hpp#L29) · [URMA 远端地址计算](../deep_ep/include/deep_ep/comm/handle.hpp#L247)

| 范围 | 访问方式 | 在本仓库中的用途 |
| --- | --- | --- |
| 同一 rank | 本地显存读写或经 UB 搬运 | 给自己的 EP token 或合并结果走本地路径 |
| 同一 scale-up 域的不同 rank | `UB_MEM` 映射，或 `UBC_CTP` 上的 URMA | EP 用映射写入计数和发同步信号，用 URMA 传 token 和结果 |
| 不同 scale-up 域的对应 rank | `UB_RTP` 上的 URMA | 支持跨域的 Bucket 等算子可使用，EP Dispatch / Combine 要求单一 scale-up 域 |

scale-up 域由设备拓扑和 group 的 rank 排布确定。设域内有 `S` 个 rank，连续的 `S` 个 group rank 形成一块，`r / S` 是域号，`r % S` 是域内编号。跨域通道连接不同域中域内编号相同的 rank。因此，是否走 `UB_RTP` 取决于是否跨 scale-up 域。 [拓扑探测与约束](../csrc/comm/topology.cpp#L89) · [scale-out 端点](../csrc/kernels/comm/hcomm.hpp#L234) · [scale-up 端点及映射](../csrc/kernels/comm/hcomm.hpp#L250) · [跨域配对](../csrc/kernels/comm/hcomm.hpp#L290)

```text
                 scale-up: UBMEM or UBC_CTP / URMA
  Domain 0       [rank 0] <--------------------> [rank 1]
                     ^                              ^
                     |     scale-out: UB_RTP        |
                     v                              v
  Domain 1       [rank 2] <--------------------> [rank 3]
                 scale-up: UBMEM or UBC_CTP / URMA
```

URMA 请求走设备发送队列。源码通过 `HcommJetty` 管理这类队列。AIV（AI Vector Core）把操作、地址和长度等字段写入 SQE（发送队列条目）。SGE（scatter/gather 条目）描述一段内存，Dispatch 可用成对的 SGE 把分开存放的 hidden 和元数据写进同一个远端 token 槽。内核敲 doorbell 通知硬件消费队列，再轮询 CQ（完成队列）以回收已完成的请求。 [SQE 提交](../deep_ep/include/deep_ep/comm/handle.hpp#L400) · [CQ 轮询](../deep_ep/include/deep_ep/comm/handle.hpp#L468) · [Dispatch SGE 构造](../deep_ep/include/deep_ep/impls/ep/dispatch.hpp#L392)

## 2. Dispatch 如何把 token 发给专家

### Token 进入 MoE 层时

进入 MoE 层的每个 token 已经表示为一行 hidden 向量。设本 rank 有 `T` 个 token，每行有 `H` 个元素，模型把它们组成形状为 `[T, H]` 的张量 `x`。模型里的路由器（router）为每行选出最多 `K` 个专家，生成形状为 `[T, K]` 的 `topk_idx` 和对应的路由权重 `topk_weights`。调用方把 `x`、专家编号和可选权重交给 `EPBuffer.dispatch()`。`x` 可以是 BF16 张量，也可以是调用方提供的 FP8 张量和配套缩放因子。 [Dispatch 参数](../deep_ep/buffers/ep.py#L379) · [调用示例](../README.md#L175)

```text
  MoE input: x[T, H]                  (one row per token)
       |
       +--> model router --> topk_idx[T, K] and topk_weights[T, K]
       |                                  |
       v                                  v
  EPBuffer.dispatch(x, topk_idx, topk_weights)
       |
       v
  Send each token once per destination rank
       |
       v
  Destination rank: expand into one row per selected local expert
       |
       v
  Expert computation on recv_x --> Combine --> output in input token order
```

接收 rank 根据专家编号挑出属于自己的路由，把同一个 token 的向量分别放入命中的本地专家输入段，权重也放在对应位置。模型随后按专家段计算。仓库的正向示例在专家计算阶段应用路由权重，再调用 Combine 把结果送回源 rank 的原 token 位置。 [接收端展开](../deep_ep/include/deep_ep/impls/ep/dispatch_copy_epilogue.hpp#L472) · [专家计算与 Combine](../README.md#L185)

### 设备侧怎样分配和搬运

令 `P` 为 EP rank 数，`E` 为专家总数，`M` 为每个 rank 的 token 容量。专家按编号连续均分，专家 `e` 的目标 rank 是 `e / (E / P)`（整数除法）。`topk_idx[t, j]` 给出 token `t` 在第 `j` 个路由槽选中的专家，`-1` 表示该槽被屏蔽。当前 API 要求 `do_expand=True`。 [参数与张量检查](../csrc/buffers/ep.hpp#L279) · [设备侧专家到 rank 映射](../deep_ep/include/deep_ep/impls/ep/dispatch.hpp#L182)

1. **计数并分配发送槽。** 内核同时统计两类量。按 expert 统计的是每一次有效路由，用于确定专家输出段的起点和有效长度。按目标 rank 统计的是去重 token 数，用于确定通信收包数。每个向量核对目标 rank 的计数做前缀分配，得到该 token 在目的地接收段里的唯一槽位。各 rank 通过 UBMEM 发布 rank 计数并聚合 expert 计数。 [计数与分槽](../deep_ep/include/deep_ep/impls/ep/dispatch.hpp#L164) · [目标槽计算](../deep_ep/include/deep_ep/impls/ep/dispatch.hpp#L225) · [计数交换](../deep_ep/include/deep_ep/impls/ep/dispatch.hpp#L316) · [expert 聚合](../deep_ep/include/deep_ep/impls/ep/dispatch.hpp#L452)
2. **写入目标 rank 的接收缓冲区。** 每个目标 rank 为每个源 rank 预留容量为 `M` 的一段。一个 token 发给某目的地的记录包含 hidden、FP8 时的 scale packs、权重槽，以及普通 Dispatch 时的 top-k 索引和源 token ID。这个 ID 等于 `source_rank * M + local_token_idx`。远端通过 URMA 写入，本 rank 命中则本地拷贝。 [记录与缓冲区布局](../deep_ep/include/deep_ep/layout/ep/token.hpp#L9) · [接收段寻址](../deep_ep/include/deep_ep/impls/ep/dispatch.hpp#L621) · [源 ID](../deep_ep/include/deep_ep/impls/ep/dispatch.hpp#L785) · [本地数据拷贝](../deep_ep/include/deep_ep/impls/ep/dispatch.hpp#L815)
3. **在接收端按专家展开。** Copy epilogue 按源 rank 遍历实际收到的记录，把同一份 hidden 和对应 scale 复制进每个命中的本地专家段，并把对应路由权重放进同一位置。假设专家 `j` 真实收到 `c[j]` 条路由，且对齐量为 `A`，其段起点为 `sum(align_up(c[i], A), i < j)`，有效范围到 `起点 + c[j]` 为止。`do_zero_padding=True` 可将专家段尾的对齐填充清零。 [收包遍历](../deep_ep/include/deep_ep/impls/ep/dispatch_copy_epilogue.hpp#L289) · [展开与回传元数据](../deep_ep/include/deep_ep/impls/ep/dispatch_copy_epilogue.hpp#L460) · [API 参数](../deep_ep/buffers/ep.py#L408)

Dispatch 产生两种顺序。通信记录按源 rank 分段，`psum_num_recv_tokens_per_rank` 是这些段的实际计数前缀和。专家计算输入 `recv_x` 按本地专家分段，`psum_num_recv_tokens_per_expert` 保存各专家段的有效右边界。同一个 token 的通信记录可以指向多个专家槽。`recv_src_metadata` 每行保存 `[K 个展开槽索引或 -1, 源 token ID, 最后一个本地 top-k 槽]`，把两种顺序连起来。`deterministic=True` 时，额外按源 token ID 排序每个专家段内的有效行，并重写对应的槽索引，通信记录仍按原顺序放置。 [EPHandle 字段](../deep_ep/buffers/ep.py#L20) · [确定性排序](../deep_ep/buffers/ep.py#L99)

`do_cpu_sync=True` 时，扩展会轮询映射到设备地址空间的主机计数区，按实际收包数量和对齐后的专家段大小分配输出。`False` 时按上界预分配，设备上的前缀和及各专家实际计数仍用于界定有效数据。复用 `EPHandle` 做 cached dispatch 时，直接复用原路由的计数、发送槽和展开槽，跳过布局重算和计数交换，新的 hidden、scale 和权重仍要传输。缓存依赖同一轮路由及其配置，`topk_idx` 在 handle 使用期间需保持内容稳定。 [主机计数区映射](../csrc/buffers/ep.hpp#L56) · [输出分配](../csrc/buffers/ep.hpp#L451) · [缓存参数](../deep_ep/buffers/ep.py#L441) · [缓存发送槽](../deep_ep/include/deep_ep/impls/ep/dispatch.hpp#L133) · [缓存接收记录](../deep_ep/include/deep_ep/impls/ep/dispatch_copy_epilogue.hpp#L476)

## 3. Combine 如何把结果带回源 rank

1. **在专家所在 rank 局部求和。** Combine 根据 `EPHandle` 的 `recv_src_metadata` 找到本 rank 为同一个源 token 计算的所有专家输出，形成一个 BF16 部分和。多路 BF16 输出在加法时用 FP32 累加（2 路局部求和走直接 BF16 向量加法快路径），并在回传前写成 BF16。只有一路远端结果时，内核可以直接从该专家输出读取并发送。 [读专家槽和构造回传地址](../deep_ep/include/deep_ep/impls/ep/combine.hpp#L69) · [局部归约](../deep_ep/include/deep_ep/impls/ep/combine.hpp#L306) · [向量归约](../deep_ep/include/deep_ep/impls/ep/combine_utils.hpp#L17)
2. **回写源 rank 的归约缓冲区。** 每个产出 rank 为某个源 token 写一项部分和，本 rank 上的部分和直接写本地，其他项由 URMA 回写。不同产出 rank 使用不同槽，槽偏移为 `slot_group * M + local_token_idx`。当 `P < K` 时，`slot_group` 取产出 rank 编号，否则取该产出 rank 对应的最后一个 top-k 槽。 [回传槽计算](../deep_ep/include/deep_ep/impls/ep/combine.hpp#L127) · [本地归约缓冲区写入](../deep_ep/include/deep_ep/impls/ep/combine.hpp#L306)
3. **在源 rank 最终求和。** Reduce epilogue 根据原始 `topk_idx` 找出需要读取的各 rank 部分和，加上可选的 BF16 `bias`，为每个原始 token 写回一行。默认输出 BF16，也可以请求 FP32 最终输出。`combine(topk_weights=...)` 的权重参数用于把各专家槽的权重值按原始 top-k 位置带回，hidden 的求和独立进行。MoE 正向中的路由权重乘法由调用方配合专家计算完成。 [最终归约及权重恢复](../deep_ep/include/deep_ep/impls/ep/combine_reduce_epilogue.hpp#L95) · [正向使用示例](../README.md#dispatch-and-combine) · [测试对照](../tests/ep/test_ep.py#L303)

### 一个 token 的往返

设 `P=2, E=4, K=3`，rank 0 持有专家 `e0/e1`，rank 1 持有 `e2/e3`。只看 rank 0 的第一个 token `t0`，它的 `topk_idx` 是 `[e0, e2, e3]`。图中专家对齐量为 2，且没有其他有效 token。

```text
DISPATCH
  rank 0 / t0 -> [e0, e2, e3]
      |
      +-- local copy --> rank 0 recv: [t0] -> e0: [t0, pad]
      |
      +-- URMA write --> rank 1 recv: [t0] -> e2: [t0, pad]
                                         \-> e3: [t0, pad]

  rank 1 recv_src_metadata for t0: [-1, 0, 2 | 0 | 2]
                                   \-------/   |   `- last local top-k slot
                                    e0 e2 e3   `----- source token ID

COMBINE
                                              rank 0 reduce GM
  rank 0 / e0: y0 -- local write --------> partial[0, t0] --+
                                                            |
  rank 1 / e2: y2 --+                                       +--> sum --> out[t0]
                    +-- sum -- URMA ----> partial[1, t0] ---+        = y0+(y2+y3)
  rank 1 / e3: y3 --+
```

rank 1 的通信计数是 **1 个 token**，专家计算量里却有 **2 条有效路由**。两个专家结果在 rank 1 本地归约，所以 Combine 同样只有一份远端 hidden 回写。公式省略了 BF16 舍入和可选 bias。

## 4. 发出、完成和可读是不同阶段

前置 barrier 让本轮各 rank 的通信缓冲区进入可写状态。默认配置下，主内核把 URMA 请求提交给硬件后可以退出。尾部 epilogue 等待本地搬运和 Jetty 请求完成，再用 rank 间 barrier 确认对端也到达该阶段，最后执行接收端展开或最终归约。单个发送端 CQ 的进度只表明自己的请求处理到了哪里。在 AICore 路径中，scale-up 的 barrier 通过 UBMEM 对信号槽做远端原子加并轮询本地信号（AICPU 路径则经 UBMEM 向各对端独立槽写入轮次值），scale-out 的 barrier 则通过 URMA 发布轮次值并检查各对端的槽。 [Epilogue barrier](../deep_ep/include/deep_ep/impls/ep/dispatch_copy_epilogue.hpp#L201) · [完成队列 drain](../deep_ep/include/deep_ep/comm/barrier.hpp#L234) · [域内与跨域信号](../deep_ep/include/deep_ep/comm/barrier.hpp#L126) · [AICPU 域内信号](../deep_ep/include/deep_ep/comm/barrier.hpp#L362)

```text
  time ------------------------------------------------------------->

  current NPU stream: [entry barrier + issue] [independent compute] [epilogue]
                                            |                        |
  URMA hardware:                            +-- peer writes ------->|
                                                                     v
                                            drain -> rank barrier -> copy/reduce
```

上图对应显式开启 `defer_epilogue=True, async_with_compute_stream=True` 的情况。EP 在当前 NPU stream 发起工作，记录 event 后返回 `EventOverlap`。`.wait()` 给当前 stream 建立 event 依赖并执行尾处理 hook。后续同一 stream 可按顺序消费输出。若同时启用 `do_cpu_sync=True`，Dispatch 的 host 计数轮询也会推迟到 `.wait()`。把 epilogue 延迟入队后，可以把独立计算插在主内核与尾处理之间，与仍在传输的 URMA 数据重叠。仓库另有 `set_barrier_in_prologue` 调试开关，可把 drain 和完成 barrier 移到主内核末尾。 [延迟与立即启动分支](../csrc/buffers/ep.hpp#L564) · [EventOverlap.wait](../deep_ep/utils/event.py#L54) · [默认开关值](../csrc/runtime/jit.hpp#L21) · [Dispatch 主内核尾部](../deep_ep/include/deep_ep/impls/ep/dispatch.hpp#L859)

## 5. 同一通信设施上的其他算子

Bucket 把通信发到独立的 comm stream，PP 和 Engram 则用当前 stream。README 将这三类接口列为实验性功能。 [接口及使用说明](../README.md#other-buffer-interfaces)

| 功能 | 实现方式 | 拓扑或执行约束 |
| --- | --- | --- |
| Bucket `all_gather` | URMA 把每个 rank 的 shard 写进其他 rank 的对应输出区。混合域先沿同域内编号跨域写入，再在各 scale-up 域转发已到达的数据。 | `num_sms=0` 用 AICPU，`num_sms>0` 用 AIV。 [算法](../deep_ep/include/deep_ep/impls/bucket/all_gather/urma.hpp#L104) · [分支](../csrc/buffers/bucket.hpp#L396) |
| Bucket `reduce_scatter` | 每个 rank 用 URMA `READ_REDUCE` 读取其他 rank 的对应 FP32 shard，并累加进本地 shard。 | 支持纯 scale-up 或纯 scale-out。 [域约束](../deep_ep/include/deep_ep/impls/bucket/reduce_scatter/urma.hpp#L18) · [归约内核](../deep_ep/include/deep_ep/impls/bucket/reduce_scatter/urma.hpp#L39) |
| Bucket `all_reduce` | 纯域使用 NHR（非均匀分层环）调度 `READ_REDUCE` 和 `READ`。混合域按「域内 reduce-scatter → 跨域 reduce-scatter / all-gather → 域内 all-gather」推进。 | AICPU 提交通信，AIV epilogue 排空队列、同步并可做乘法缩放。 [路径选择](../csrc/kernels/bucket/all_reduce.hpp#L19) · [纯域](../deep_ep/include/deep_ep/impls/bucket/all_reduce/urma.hpp#L17) · [混合域](../deep_ep/include/deep_ep/impls/bucket/all_reduce/hybrid.hpp#L20) |
| Bucket `send_recv` / `ring_send_recv` | 前者按 `(目标 rank, 字节偏移)` 批量写入注册缓冲区，后者按 `rank + shift` 直发，可选环绕。 | 前者支持纯 scale-up 或纯 scale-out，后者限单一 scale-up 域。 [双向收发](../csrc/kernels/bucket/send_recv.hpp#L18) · [环形位移](../csrc/buffers/bucket.hpp#L429) |
| `PPBuffer` | 向相邻流水线 rank 发 URMA 写请求，把数据和已到达序号发布到对端环形队列。接收者读到对应序号后拷贝数据，再返回 credit 允许复用槽。 | 走 scale-up 通道，队列容量决定可并行在途的张量数。 [PP 写入与计数协议](../deep_ep/include/deep_ep/impls/pp/pp_send_recv.hpp#L25) |
| `EngramBuffer` | 用全局条目 ID 算出存储 rank，经 UBMEM 映射从对端表读取 BF16 或 FP8 数据及可选 scale。 | 查表目标要在当前 scale-up 域，调用方通过每层 hook 取得结果。 [远端查表](../deep_ep/include/deep_ep/impls/engram/engram_fetch.hpp#L61) · [层级 hook](../csrc/buffers/engram.hpp#L203) |

EP 的专家负载均衡也复用这些原语。`lb_get_redundancy_mapping` 通过对称地址交换计数并重映射路由，`lb_prefetch_weights` 用 URMA 写入冗余专家的权重槽，`lb_reduce_grads` 用 URMA `READ_REDUCE` 等操作归并 FP32 梯度。这三条路径同样要求单 scale-up 域。 [Host 侧约束](../csrc/buffers/ep.hpp#L102) · [计数交换](../deep_ep/include/deep_ep/impls/ep/lb_get_redundancy_mapping.hpp#L119) · [路由重映射](../deep_ep/include/deep_ep/impls/ep/lb_get_redundancy_mapping.hpp#L393) · [权重预取](../deep_ep/include/deep_ep/impls/ep/prefetch_weights.hpp#L50) · [梯度归约](../deep_ep/include/deep_ep/impls/ep/reduce_grads.hpp#L39)
