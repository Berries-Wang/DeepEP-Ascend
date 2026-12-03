# DeepEP-Ascend 通信原理

基于 DeepEP-Ascend V1.1 源码，提交 `f5ea3045ba7f5c181b10f804f1eabd572db7b431`。本文以 MoE 的 EP Dispatch / Combine 为主，兼顾 Bucket、PP 和 Engram。结论来自源码、测试逻辑与示例推演，未在昇腾设备上实测。各节先给概览，再用「工作内容」列出实际执行的步骤、用「详细原理」解释机制；图中的数值例子是按源码逻辑手算的结果。

DeepEP-Ascend 把 MoE 的动态 all-to-all 实现为设备侧的一组直接写入。Dispatch 把一个 token 发给它命中的各个 rank，每个 rank 接收一份，再展开到本地专家。Combine 把这些专家的结果按 token 在本 rank 先合成一份，再发回 token 的源 rank 做最终求和。路由和收发位置由内核计算，接收方通过预先注册的通信缓冲区承接数据。当前这条 EP 路径要求整个 EP group 在同一 scale-up 域。 [Dispatch 路由](../deep_ep/include/deep_ep/impls/ep/dispatch.hpp#L164) · [Combine 入口检查](../csrc/buffers/ep.hpp#L595)

## 代码分工

一次 EP 通信自上而下经过下面几层，每层只做自己那部分工作：

| 层次 | 位置 | 工作内容 |
| --- | --- | --- |
| Python 接口 | `deep_ep/buffers/*.py` | 补默认值、做轻量断言、把结果打包成 `EPHandle`，把延迟的 epilogue 挂到 `EventOverlap` 上 |
| C++ 缓冲区 | `csrc/buffers/*.hpp` | 校验张量与缓冲区大小，决定输出尺寸，启动内核，在主机侧等待接收计数，处理销毁与重置 |
| 通信上下文 | `csrc/kernels/comm/{api,hcomm,symmetric}.hpp`、`csrc/comm/*` | 分配对称内存，发现拓扑，创建端点、通道和 Jetty，上传对端地址表，提供流与 barrier |
| 内核启动 | `csrc/kernels/{ep,bucket,pp,engram}/*.hpp`、`csrc/runtime/jit.hpp` | 把 rank 数、top-k、hidden 等填入模板特化并 JIT 编译，按向量核数 launch |
| 设备内核 | `deep_ep/include/deep_ep/impls/**` | Dispatch、Combine、copy / reduce epilogue 以及各集合通信的算法本体 |
| 设备公共库 | `deep_ep/include/deep_ep/{comm,layout,common}` | Jetty（SQ、CQ、doorbell）、barrier、对称寻址、缓冲区布局、归约状态字、超时与错误记录 |

下文的 AIV 指 AI Vector 核。一个 EP 内核按向量核数 launch，每个向量核是一个 block。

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

### 工作内容：初始化依次做了什么

初始化只在创建缓冲区时发生一次，之后的每次通信都直接复用这里建好的队列和地址表。

1. **分配对称内存。** `EPBuffer.__init__` 创建 C++ `EPBuffer`，由它构造 `comm::Context`。后者申请一块 2 MB 对齐并清零的设备内存，依次放置 workspace（`EPSignals`，存放 barrier 信号和各类计数）、通信缓冲区（Dispatch 与 Combine 共用，容量取两者的最大值）和尾部的 LB 存储。 [Context 构造](../csrc/kernels/comm/api.hpp#L43) · [清零分配](../csrc/kernels/comm/symmetric.hpp#L16) · [容量计算](../csrc/buffers/ep.hpp#L753)
2. **发现拓扑。** 每个 rank 读取本机拓扑报告，取出 scale-up 网络第一层的实例号、平面号和 EID，经 `ProcessGroup` 做 all-gather。各实例 rank 数的最大公约数就是 scale-up 域大小 `S`，同时检查连续 `S` 个 rank 属于同一实例和平面。 [读取本机拓扑](../csrc/comm/topology.cpp#L60) · [推断域大小](../csrc/comm/topology.cpp#L110)
3. **创建端点并注册内存。** 域内每个向量核建一个 `UBC_CTP` 端点承载 URMA 队列，另建一个 `UB_MEM` 端点承载映射访问；存在跨域对端时再按 `UB_RTP` 建端点。所有端点用同一个 `buffer_uid`（组名加组内序号）注册整块内存，对端之后凭这个标签找到同一块内存。 [scale-up 端点](../csrc/kernels/comm/hcomm.hpp#L250) · [scale-out 端点](../csrc/kernels/comm/hcomm.hpp#L234)
4. **建立通道。** 各 rank 交换端点描述和监听端口，然后建立三类通道：到域内每个对端一条 `UB_MEM` 通道；每个向量核一条 scale-up Jetty，通道表的前 `S-1` 项通向各个对端，其余项与编号异或 1 的邻居配对；跨域时每个向量核再有一条 scale-out Jetty。通道名由两端 rank 决定，小编号一方监听。 [建立通道](../csrc/kernels/comm/hcomm.hpp#L130) · [scale-up Jetty](../csrc/kernels/comm/hcomm.hpp#L435) · [scale-out Jetty](../csrc/kernels/comm/hcomm.hpp#L381)
5. **取回对端地址并上传到设备。** 主机通过 `UB_MEM` 通道按注册标签和大小查到对端同一块内存的基地址，填入 `scaleup_peer_ptrs`（跨域时还有 `scaleout_peer_ptrs`），再把 Jetty 表、对端基地址和错误状态槽地址一起拷贝进设备内存里的 `DeviceContext`。 [查找对端注册](../csrc/kernels/comm/hcomm.hpp#L324) · [上传设备上下文](../csrc/kernels/comm/hcomm.hpp#L145)
6. **对齐信号区，准备主机计数区。** `set_barrier_signals` 把 `BarrierSignals` 相对 workspace 的偏移加到每个对端基地址上，设备侧随后用「本地指针的偏移 + 对端基地址」寻址。`EPBuffer` 另外分配一块映射到设备地址空间的主机内存，内核可以把接收计数直接写回主机。 [对齐信号区](../csrc/kernels/comm/api.hpp#L108) · [主机计数区](../csrc/buffers/ep.hpp#L56)

```text
  rank r                                                   other ranks in the group
    |-- allocate [workspace | comm buffer | LB storage], zeroed
    |-- read local topology: scale-up instance, plane, EID
    |-- create endpoints (UBC_CTP per vec core, UB_MEM, UB_RTP), register memory by buffer_uid
    |-- allgather endpoint desc + listen port via ProcessGroup  <---------->  all ranks
    |-- create channels and wait until READY:
    |     UB_MEM  x (S - 1)         -> remote base pointer of the same allocation
    |     UBC_CTP x num_vec_cores   -> Jetty table [peer 0 .. peer S-2 | xor-1 pairs]
    |     UB_RTP   x num_vec_cores  -> scale-out Jetty table (multi-domain only)
    |-- upload DeviceContext {Jetty tables, peer pointers, error slot}
    `-- peer pointers += offset(BarrierSignals)
```

### 详细原理：对称内存与对称寻址

「对称」指每个 rank 持有一块布局完全相同的设备内存：只要知道一段数据相对 workspace 起点的偏移 `delta`，就能在任意对端的同一偏移找到对应位置。访问对端有两条路，计数和信号走映射，数据走 URMA。

```text
  one allocation per rank, same layout everywhere, 2 MB aligned

  base --> +----------------------------------------------------------------------+
           | workspace: EPSignals        | comm buffer                | LB storage |
           |   BarrierSignals            |  Dispatch: [src 0][src 1]  |            |
           |   expert / rank histograms  |             x M slots each |            |
           |   host_rank_expert_count    |  Combine:  min(K, P) groups |            |
           |   epilogue_expert_counter   |             x M slots       |            |
           +----------------------------------------------------------------------+
                ^                                     ^
                | UBMEM mapping: load / store / atomic | URMA WRITE
                | get_sym_ptr(p, d)                    | peer_base + buffer offset
                |   = peer_base[d] + (p - &signals)    |
```

映射路径把对端地址当成普通的 GM 指针直接读写，`get_sym_ptr` 用「对端基地址 + 本地偏移」算出它。`scaleup_peer_ptrs` 在初始化末尾已经加了 `BarrierSignals` 的偏移，所以公式里减去的是本地的 `&signals`。URMA 路径不解引用，而是把远端地址填进 SQE，`build_sqe` 用「对端注册基址 + (本地指针 − workspace 基址)」计算。 [get_sym_ptr](../deep_ep/include/deep_ep/layout/common/context.hpp#L29) · [build_sqe 的远端地址](../deep_ep/include/deep_ep/comm/handle.hpp#L275)

### 详细原理：Jetty、SQE 与 CQ

源码中的 `HcommJetty` 封装一条 SQ（发送队列）、一条 CQ（完成队列）和记录进度的软件游标。内核只把用到的字段压成 88 字节的 `HcommJettyInfo` 放进 UB，其中 `packed_head` 的低 32 位是 SQ 头（按 WQEBB 计），高 32 位是已提交请求应产生的 CQE 数。 [HcommJettyInfo](../deep_ep/include/deep_ep/comm/handle.hpp#L87) · [加载队列资源](../deep_ep/include/deep_ep/comm/handle.hpp#L214)

```text
  Jetty: one SQ + one CQ + a software cursor
    SQ: ring of 64-byte WQEBBs, depth 32768; the owner bit flips every lap around the ring
    CQ: one entry per SQE that asked for a completion

  one WRITE SQE = 48 B header + n x 16 B SGE        (n <= 12 fits in 4 WQEBBs)
    word 0     [15:0] wqebb idx | [18:16] ordering | [19] fence | [21] ask CQE
               [28] token_en | [30:29] remote jetty type | [31] owner | [47:40] opcode
               opcode 0x3 = WRITE, 0x11 = NOP
    words 1-5  peer id, EID, token, remote base address (an offset is added to word 5)
    then       SGE pairs: length + local address of each gathered segment

  post_write     reclaim CQ if nearly full -> build SQE in UB -> copy into SQ
                 -> advance packed_head -> ring_doorbell
  ring_doorbell  *(sq_head) = packed_head; barrier; *(doorbell) = head; barrier
  poll_cq(t)     wait for each CQE up to t (owner bit != tail phase), check status bits,
                 then cq_tail = completion_tail = CQ doorbell (low 24 bits) = t
```

三条规则决定了「什么时候能确认数据到了」：

- **CQE 按序产生**，所以只让一轮里最后一条 SQE 请求 CQE，它完成就覆盖了此前所有请求。Dispatch 在最后一个物理 SQE 上置 `odr=5 | fence | cqe`，Combine 在末尾追加一条请求 CQE 的 NOP。 [末尾标志](../deep_ep/include/deep_ep/comm/handle.hpp#L39) · [Combine 的收尾 NOP](../deep_ep/include/deep_ep/impls/ep/combine.hpp#L349)
- **顺序字段分两档**：`odr=5` 是宽松放置，之后的强请求不能越过它；`odr=6` 是强放置，要等此前所有宽松请求的应答。 [顺序说明](../deep_ep/include/deep_ep/comm/handle.hpp#L257)
- **队列在内核之间传递时保持 4 个 WQEBB 对齐**：`align_sq` 用 NOP 把头补齐，避免一条占 4 个 WQEBB 的 SQE 被队列的首尾拆开。在途 CQE 距离队列深度不到 10 项时，先回收最多 100 项。 [align_sq](../deep_ep/include/deep_ep/comm/handle.hpp#L564) · [CQ 回收](../deep_ep/include/deep_ep/comm/handle.hpp#L231)

### 详细原理：barrier 如何判定全体到达

barrier 要回答的是「所有 rank 是否都到了这里」。AICore 路径在 scale-up 域内用一个本地计数器选择相位，再通过 UBMEM 原子加给域内每个 rank（含自己）的信号槽加一或减一，然后自旋等待自己的信号槽达到目标值。

```text
  scale-up barrier on AICore: S ranks in the domain, two signal slots per rank

  local counter -> status = counter & 3 -> phase = status & 1, sign = status >> 1
    round 0   counter = 0   signal[0] += 1 on every rank   wait signal[0] == S
    round 1   counter = 1   signal[1] += 1 on every rank   wait signal[1] == S
    round 2   counter = 2   signal[0] -= 1 on every rank   wait signal[0] == 0
    round 3   counter = 3   signal[1] -= 1 on every rank   wait signal[1] == 0
    round 4   counter = 4   back to round 0

  barrier() on each AIV of a kernel:
    flush MTE3 stores -> SyncAll -> drain own Jetty CQs -> SyncAll
    -> AIV 0 runs one round as above -> SyncAll
```

这套做法不需要单独清零信号。两个槽轮换，快的 rank 进入下一轮写的是另一个槽；再下一轮回到同一个槽但方向相反，而一个 rank 能进入第 `k+2` 轮，说明所有 rank 都已通过第 `k+1` 轮，也就没有谁还在等第 `k` 轮的条件。 [相位与方向](../deep_ep/include/deep_ep/comm/barrier.hpp#L132) · [远端原子加](../deep_ep/include/deep_ep/comm/barrier.hpp#L60) · [外层包装](../deep_ep/include/deep_ep/comm/barrier.hpp#L224)

跨域 barrier 改用「轮次值 + 每对端一个槽」：轮次取自共享的 `scaleout_barrier_counter`，每个 AIV 分担一部分对端，用内联 URMA 写把 `epoch` 写进对端的 `scaleout_barrier_slots[phase][我的域号]`，再等待自己这边对应对端的槽等于 `epoch`。 [跨域 barrier](../deep_ep/include/deep_ep/comm/barrier.hpp#L165)

AICPU 版本的 barrier 复用同一份轮次计数和跨域槽，但域内部分通过 UBMEM 直接写 `scaleup_barrier_slots`，与 AICore 使用的原子加信号槽是不同的槽，两者互不干扰。 [AICPU 域内通知](../deep_ep/include/deep_ep/comm/barrier.hpp#L362) · [AICPU barrier](../deep_ep/include/deep_ep/comm/barrier.hpp#L403)

### 详细原理：用一个 32 位字同时计数和求值

跨核、跨 rank 的计数归约都落在同一个 32 位状态字上：高 8 位记录已到达的参与者数，低 24 位累加数值。一次原子加同时给两个域加一，等待方只检查高 8 位是否等于预期人数。

```text
   31       24 23                                  0
   +----------+--------------------------------------+
   | arrivals | value                                |
   +----------+--------------------------------------+
   make_reduction_status(n, v) = (n << 24) | v
   atomic_add(slot, (1 << 24) | v)     arrivals += 1 and value += v in one atomic op
   wait_ready(slot, n)                 spin until (slot >> 24) == n, result = slot & 0xFFFFFF
```

[状态字定义](../deep_ep/include/deep_ep/common/reduction.hpp#L17)

三种用法：

- **多方累加。** 每个向量核或每个 rank 向同一槽加 `(1 << 24) | 本地计数`，高 8 位到达预期人数时，低 24 位就是总和。expert 计数走这条路。
- **单方发布。** 发送方直接写入 `make_reduction_status(预期人数, 值)`，这个字一生成就处于「已到齐」状态，接收方读取时不必等待。rank 计数和主机计数走这条路。 [发布 rank 计数](../deep_ep/include/deep_ep/impls/ep/dispatch.hpp#L316)
- **分阶段就绪。** 跨核前缀和分两步改写同一个槽，先以到达数 1 发布本核计数，再以到达数 2 发布改写后的前缀，读者按需要的到达数等待。 [两步改写](../deep_ep/include/deep_ep/impls/ep/dispatch.hpp#L243)

8 位和 24 位的上限直接变成内核的静态断言：到达人数不超过 255，每个专家收到的 token 数不超过 `2^24 - 1`。 [上限断言](../deep_ep/include/deep_ep/impls/ep/dispatch.hpp#L591)

主机侧用同一编码轮询映射内存，并每隔约 1 ms 查询一次流状态，这样设备任务异常中止时主机能被唤醒，而不是死等计数。 [主机侧等待](../deep_ep/include/deep_ep/common/reduction.hpp#L81)

## 2. Dispatch 如何把 token 发给专家

### Token 进入 MoE 层时

进入 MoE 层的每个 token 已经表示为一行 hidden 向量。设本 rank 有 `T` 个 token，每行有 `H` 个元素，模型把它们组成形状为 `[T, H]` 的张量 `x`。模型里的路由器（router）为每行选出最多 `K` 个专家，生成形状为 `[T, K]` 的 `topk_idx` 和对应的路由权重 `topk_weights`。调用方把 `x`、专家编号和可选权重交给 `EPBuffer.dispatch()`。`x` 可以是 BF16 张量，也可以是调用方提供的 FP8 张量和配套缩放因子。 [Dispatch 参数](../deep_ep/buffers/ep.py#L379) · [调用示例](../README.md#L177)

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

接收 rank 根据专家编号挑出属于自己的路由，把同一个 token 的向量分别放入命中的本地专家输入段，权重也放在对应位置。模型随后按专家段计算。仓库的正向示例在专家计算阶段应用路由权重，再调用 Combine 把结果送回源 rank 的原 token 位置。 [接收端展开](../deep_ep/include/deep_ep/impls/ep/dispatch_copy_epilogue.hpp#L472) · [专家计算与 Combine](../README.md#L187)

### 设备侧怎样分配和搬运

令 `P` 为 EP rank 数，`E` 为专家总数，`M` 为每个 rank 的 token 容量。专家按编号连续均分，专家 `e` 的目标 rank 是 `e / (E / P)`（整数除法）。`topk_idx[t, j]` 给出 token `t` 在第 `j` 个路由槽选中的专家，`-1` 表示该槽被屏蔽。当前 API 要求 `do_expand=True`。 [参数与张量检查](../csrc/buffers/ep.hpp#L279) · [设备侧专家到 rank 映射](../deep_ep/include/deep_ep/impls/ep/dispatch.hpp#L182)

1. **计数并分配发送槽。** 内核同时统计两类量。按 expert 统计的是每一次有效路由，用于确定专家输出段的起点和有效长度。按目标 rank 统计的是去重 token 数，用于确定通信收包数。每个向量核对目标 rank 的计数做前缀分配，得到该 token 在目的地接收段里的唯一槽位。各 rank 通过 UBMEM 发布 rank 计数并聚合 expert 计数。 [计数与分槽](../deep_ep/include/deep_ep/impls/ep/dispatch.hpp#L164) · [目标槽计算](../deep_ep/include/deep_ep/impls/ep/dispatch.hpp#L225) · [计数交换](../deep_ep/include/deep_ep/impls/ep/dispatch.hpp#L316) · [expert 聚合](../deep_ep/include/deep_ep/impls/ep/dispatch.hpp#L452)
2. **写入目标 rank 的接收缓冲区。** 每个目标 rank 为每个源 rank 预留容量为 `M` 的一段。一个 token 发给某目的地的记录包含 hidden、FP8 时的 scale packs、权重槽，以及普通 Dispatch 时的 top-k 索引和源 token ID。这个 ID 等于 `source_rank * M + local_token_idx`。远端通过 URMA 写入，本 rank 命中则本地拷贝。 [记录与缓冲区布局](../deep_ep/include/deep_ep/layout/ep/token.hpp#L9) · [接收段寻址](../deep_ep/include/deep_ep/impls/ep/dispatch.hpp#L621) · [源 ID](../deep_ep/include/deep_ep/impls/ep/dispatch.hpp#L785) · [本地数据拷贝](../deep_ep/include/deep_ep/impls/ep/dispatch.hpp#L815)
3. **在接收端按专家展开。** Copy epilogue 按源 rank 遍历实际收到的记录，把同一份 hidden 和对应 scale 复制进每个命中的本地专家段，并把对应路由权重放进同一位置。假设专家 `j` 真实收到 `c[j]` 条路由，且对齐量为 `A`，其段起点为 `sum(align_up(c[i], A), i < j)`，有效范围到 `起点 + c[j]` 为止。`do_zero_padding=True` 可将专家段尾的对齐填充清零。 [收包遍历](../deep_ep/include/deep_ep/impls/ep/dispatch_copy_epilogue.hpp#L289) · [展开与回传元数据](../deep_ep/include/deep_ep/impls/ep/dispatch_copy_epilogue.hpp#L460) · [API 参数](../deep_ep/buffers/ep.py#L408)

Dispatch 产生两种顺序。通信记录按源 rank 分段，`psum_num_recv_tokens_per_rank` 是这些段的实际计数前缀和。专家计算输入 `recv_x` 按本地专家分段，`psum_num_recv_tokens_per_expert` 保存各专家段的有效右边界。同一个 token 的通信记录可以指向多个专家槽。`recv_src_metadata` 每行保存 `[K 个展开槽索引或 -1, 源 token ID, 最后一个本地 top-k 槽]`，把两种顺序连起来。`deterministic=True` 时，额外按源 token ID 排序每个专家段内的有效行，并重写对应的槽索引，通信记录仍按原顺序放置。 [EPHandle 字段](../deep_ep/buffers/ep.py#L20) · [确定性排序](../deep_ep/buffers/ep.py#L99)

`do_cpu_sync=True` 时，扩展会轮询映射到设备地址空间的主机计数区，按实际收包数量和对齐后的专家段大小分配输出。`False` 时按上界预分配，设备上的前缀和及各专家实际计数仍用于界定有效数据。复用 `EPHandle` 做 cached dispatch 时，直接复用原路由的计数、发送槽和展开槽，跳过布局重算和计数交换，新的 hidden、scale 和权重仍要传输。缓存依赖同一轮路由及其配置，`topk_idx` 在 handle 使用期间需保持内容稳定。 [主机计数区映射](../csrc/buffers/ep.hpp#L56) · [输出分配](../csrc/buffers/ep.hpp#L451) · [缓存参数](../deep_ep/buffers/ep.py#L441) · [缓存发送槽](../deep_ep/include/deep_ep/impls/ep/dispatch.hpp#L133) · [缓存接收记录](../deep_ep/include/deep_ep/impls/ep/dispatch_copy_epilogue.hpp#L476)

### 工作内容：主机侧的一次调用

Python 层补默认值，传入 `handle` 时从 handle 取回路由和配置，然后调用 C++ 的 `EPBuffer::dispatch`。C++ 侧校验后为本次调用分配 handle 张量（各源 rank 的前缀和、每个 token 的目标槽和 SGE 编号）以及 `metadata_send_buffer`，清零主机计数区，启动主内核并记录 event。epilogue 是一个闭包，负责确定接收数量、分配输出、启动 copy epilogue；`defer_epilogue=True` 时闭包挂到 `EventOverlap` 上等到 `.wait()` 再执行，否则立即执行。 [Python 侧 dispatch](../deep_ep/buffers/ep.py#L355) · [C++ 侧 dispatch](../csrc/buffers/ep.hpp#L253) · [epilogue 闭包](../csrc/buffers/ep.hpp#L453) · [延迟与立即分支](../csrc/buffers/ep.hpp#L564)

```text
  host thread                                                current NPU stream     URMA engine
    dispatch(x, topk_idx, topk_weights, ...)
      check tensors, top-k shapes and buffer size
      allocate handle tensors and metadata_send_buffer
      clear the host count area
      launch issue kernel --------------------------------| [issue kernel] --SQEs--> in flight
      record event E                                      |
      return EventOverlap(E, hook = epilogue)             |
    ... independent computation may run ----------------->| ...
    event.wait()
      current stream waits for E                          |
      run the hook on the host:                           |
        do_cpu_sync ? poll host counts : upper bound      |
        allocate recv_x / recv_sf / recv_topk_weights     |
        launch copy epilogue ---------------------------->| [drain -> barrier -> expand]
      build EPHandle (deterministic sort if enabled)      |
```

接收数量决定了输出形状，它有三种来源：

```text
  num_expanded_tokens (rows of recv_x)
    do_cpu_sync=True    host waits for the real counts:
                        sum over local experts of align(actual count, A)
    do_cpu_sync=False   no wait, take the upper bound:
                        align(P * M * min(K, E / P) + (A - 1) * (E / P), A)
    cached handle       reuse the values stored in the handle
```

[尺寸的三种来源](../csrc/buffers/ep.hpp#L455)

### 详细原理：接收缓冲区与 token 记录

Dispatch 把通信缓冲区看成 `P × M` 个槽：第 `s` 段专门接收来自源 rank `s` 的 token，槽内顺序就是它们在发送方的先后顺序。发送方计算远端地址时用的是「对端基地址 + 自己那一段在本机的偏移」。因为各 rank 布局一致，对端内存里留给自己的段恰好在同一偏移。 [接收段寻址](../deep_ep/include/deep_ep/impls/ep/dispatch.hpp#L621) · [远端地址写入 SQE](../deep_ep/include/deep_ep/impls/ep/dispatch.hpp#L403)

```text
  Dispatch comm buffer on every rank: P segments x M slots, token_bytes per slot

  +--------------------------+--------------------------+-----+
  | segment 0: from rank 0   | segment 1: from rank 1   | ... |     sender r writes into
  | slot 0 | 1 | ... | M-1   | slot 0 | 1 | ... | M-1   |     |     peer.segment[r].slot[i]
  +--------------------------+--------------------------+-----+

  one slot = one token record (TokenLayout, every field 32-byte aligned)
  +-----------+----------+---------------------+----------------+---------------------+
  | hidden    | SF packs | topk_idx  K x int64 | weights K x f32| src_token_global_idx|
  | H * esize | if FP8   |                     |                | int32               |
  +-----------+----------+---------------------+----------------+---------------------+
  cached dispatch sends only: hidden | SF packs | weights
```

[TokenLayout](../deep_ep/include/deep_ep/layout/ep/token.hpp#L9) · [BufferLayout](../deep_ep/include/deep_ep/layout/ep/token.hpp#L85)

hidden 直接取自输入 `x`。其余字段在内核里先拼成一条连续的元数据记录写进 `metadata_send_buffer`，并补上 `src_token_global_idx = rank_idx * M + token_idx`。SQE 用一对 SGE 分别指向这两处，一次 WRITE 就把「hidden + 元数据」连续写进对端的一个槽：本地是分散的两段，远端是一条连续记录。 [元数据预取与拼装](../deep_ep/include/deep_ep/impls/ep/dispatch.hpp#L694) · [补源 token ID](../deep_ep/include/deep_ep/impls/ep/dispatch.hpp#L785)

```text
  x[T, H]                 sf / topk_idx / topk_weights (three separate tensors)
     |                           |
     |                           +-> MTE2 gather into UB (up to 64 tokens per stage)
     |                               + src_token_global_idx  -> MTE3
     |                               -> metadata_send_buffer[T, meta_bytes]
     v                                                         |
  SGE 0: len = H * esize                       SGE 1: len = meta_bytes
        addr = x + t * H * esize                    addr = metadata_send_buffer + t * meta_bytes
     \______________________ one URMA WRITE to peer.segment[r].slot[i] ______________________/
```

### 详细原理：主内核内部的流水

主内核 `dispatch_impl` 以向量核为单位 launch，每个 AIV 是一个 block，负责一段连续的 token。同一个内核里每个 rank 既是发送方也是接收方：AIV 一边把自己的 token 发出去，一边等待并统计别的 rank 发来的计数。下表是一个 AIV 内的执行顺序，标量管线、SIMT 工作线程、MTE 搬运和向量管线彼此重叠。 [dispatch_impl](../deep_ep/include/deep_ep/impls/ep/dispatch.hpp#L562) · [SIMT 工作函数](../deep_ep/include/deep_ep/impls/ep/dispatch.hpp#L85)

```text
  step  executor        work
  ----  --------------  ---------------------------------------------------------------------
   1    all AIVs        entry barrier: SyncAll, AIV 0 runs the domain round, SyncAll
   2    scalar          start simt_persistent_worker with 512 threads
   3    SIMT            per token: expert histogram (atomic add), dedup destination ranks,
                          rank histogram -> ordinal of the token inside its destination
   4    SIMT            prefix over vector cores -> slot = prefix + ordinal
                          publish rank totals, store dst_buffer_slot_idx / dst_gsge_idx
   5    MTE2 / MTE3     build the metadata_send_buffer records (overlaps steps 3 - 4)
   6    SIMT            load Jetty and peer info, publish rank counts to peers (UBMEM),
                          write SQEs straight into SQ memory, no doorbell yet
   7    SIMT / scalar   copy the metadata of locally routed tokens into own segment
   8    MTE2 / MTE3     copy the hidden of locally routed tokens: GM -> UB -> GM
   9    SIMT            reduce expert counts across cores and ranks, wait for all ranks,
                          write both prefix sums and the host counts
  10    scalar          wait for the worker and metadata_ready, advance SQ head, ring doorbell
```

doorbell 放在最后，是因为 SQE 的第二个 SGE 指向 `metadata_send_buffer`，硬件只在 doorbell 之后才读取它，所以必须等第 5 步完成。本 rank 专家命中的 token 不发 URMA，直接在本机内存里搬运（第 7、8 步）。一条 SQE 最多带 6 个发往同一 rank 的 token，它们占据连续的槽，所以只需要一个远端地址。 [等待与 doorbell](../deep_ep/include/deep_ep/impls/ep/dispatch.hpp#L853) · [SQE 布局说明](../deep_ep/include/deep_ep/impls/ep/dispatch.hpp#L357)

去重在一个路由组内完成：`K` 个线程处理同一个 token 的 `K` 个槽，用 `ballot` 逐位比较目标 rank，每轮排除掉该位与自己不同的线程，若干轮后剩下的就是目标 rank 相同的线程，其中编号最小的一个胜出，只由它做 rank 直方图的原子加。

```text
  dedup inside one routing group: K = 4 lanes per token, experts -> ranks [2, 0, 2, -1]

  lane        0        1        2        3
  dst rank    2        0        2       -1         (2 = 10b, 0 = 00b)
  bit 0       ones = {3}                 lanes 0, 1, 2 have bit 0 = 0, they keep each other
  bit 1       ones = {0, 2, 3}           lanes 0 and 2 have bit 1 = 1, they keep each other
  peers       {0, 2}   {1}      {0, 2}   {3}        lanes whose rank equals mine
  survivor    yes      yes      no       ignored    the lowest lane of each equal group wins
```

`ones` 是该位为 1 的线程集合。胜出的线程各做一次 rank 直方图的原子加，因此同一个 token 发往同一 rank 的多个专家只占一个槽、计一次数。 [deduplicate](../deep_ep/include/deep_ep/common/simt.hpp#L25) · [路由组划分](../deep_ep/include/deep_ep/impls/ep/dispatch.hpp#L157)

### 详细原理：分槽与计数交换

rank 计数决定「token 落在接收段的哪个槽」，expert 计数决定「本地每个专家的分段有多大」。两者在同一个 SIMT 工作函数里完成，前者跨向量核求前缀，后者跨核再跨 rank 求和。

```text
  sender rank r, V vector cores                                receiver rank d

  each core v:  rank_hist[v][d] = tokens of core v going to d
       publish  local_rank_histogram[v][d] = (1 << 24) | rank_hist[v][d]
  one warp scans the cores for each d (two halves of 32 lanes cover up to 64 cores):
       slot(token in core v -> d) = sum_{u < v} rank_hist[u][d] + ordinal inside core v
       rank_psum[d] = sum_v rank_hist[v][d]
       rewrite   local_rank_histogram[v][d] = (2 << 24) | exclusive prefix of core v
  UBMEM store   peer_d.remote_rank_histogram[r] = (V << 24) | rank_psum[d]
  SQE           remote address = peer_base[d] + off(r) + slot * token_bytes
```

[直方图与去重](../deep_ep/include/deep_ep/impls/ep/dispatch.hpp#L164) · [跨核前缀和](../deep_ep/include/deep_ep/impls/ep/dispatch.hpp#L225) · [分槽](../deep_ep/include/deep_ep/impls/ep/dispatch.hpp#L257) · [发布 rank 计数](../deep_ep/include/deep_ep/impls/ep/dispatch.hpp#L316)

```text
  expert counts: one route per selected expert
  core v:   atomic_add(local_expert_histogram[e], (1 << 24) | expert_hist[v][e])
  AIV 0, one thread per expert e:
            wait for V arrivals, then
            atomic_add(peer[owner(e)].remote_expert_histogram[local(e)], (1 << 24) | count)
  AIV 0, one thread per local expert:
            wait for P arrivals -> count = low 24 bits
              num_unaligned_recv_tokens_per_expert[e] = count
              host count = align(count, A)                    (only if do_cpu_sync)
              cumulative_local_expert_recv_stats[e] += count  (only if the tensor is given)
```

[发布与聚合](../deep_ep/include/deep_ep/impls/ep/dispatch.hpp#L452) · [等待各 rank 到达](../deep_ep/include/deep_ep/impls/ep/dispatch.hpp#L471)

两种前缀和由此产生，一个是通信记录的顺序，一个是专家分段的边界：

```text
  psum_num_recv_tokens_per_rank[i] = n_0 + n_1 + ... + n_i        n_i = tokens from rank i
  psum_num_recv_tokens_per_expert[i] = sum_{j < i} align(c_j, A) + c_i
                                        \_____________________/   ^
                                             start of expert i     |  valid end of expert i
```

[expert 前缀和](../deep_ep/include/deep_ep/impls/ep/dispatch.hpp#L508) · [rank 前缀和](../deep_ep/include/deep_ep/impls/ep/dispatch.hpp#L529)

### 详细原理：copy epilogue 的展开

主内核退出时，各 rank 的接收段里已经有落地的 token 记录，但它们按「源 rank → 到达顺序」排列，专家计算需要的是「本地专家 → 展开」的排列。copy epilogue 完成这次重排，并在每条记录上记下它被复制到了哪些展开槽。 [dispatch_copy_epilogue_impl](../deep_ep/include/deep_ep/impls/ep/dispatch_copy_epilogue.hpp#L182)

```text
  received stream = segments concatenated in source-rank order
  [ from rank 0: n_0 records ][ from rank 1: n_1 records ] ... [ from rank P-1 ]

  AIV v handles a contiguous slice of the stream
    pass 1 (count)   SIMD histogram over the topk_idx of my slice -> my_count[e]
                     add my_count into row v of every later AIV (one atomic copy each)
                     read back row v = counts of all earlier AIVs
                     next_slot[e] = expert_start[e] + row_v[e]
    pass 2 (expand)  for each record, for each top-k slot j whose expert e is local:
                       recv_x[next_slot[e]] <- hidden     recv_weights[next_slot[e]] <- w[j]
                       next_slot[e] += 1
                     recv_src_metadata[stream position] = [slot_0 .. slot_{K-1} | src id | master]

  recv_x: expert-major, alignment padding at the end of each expert
  [ e0: valid rows | pad ][ e1: valid rows | pad ] ...
  recv_src_metadata: one row per received record, stream order
  [ slot per top-k (-1 if not local) | src_token_global_idx | master top-k slot ]
```

[直方图统计](../deep_ep/include/deep_ep/impls/ep/dispatch_copy_epilogue.hpp#L343) · [跨核前缀的原子广播](../deep_ep/include/deep_ep/impls/ep/dispatch_copy_epilogue.hpp#L399) · [清零填充](../deep_ep/include/deep_ep/impls/ep/dispatch_copy_epilogue.hpp#L548)

「原子广播」是指 AIV `v` 把自己的计数用一次带原子加的拷贝写到 AIV `v+1 .. V-1` 的所有行，每一行因此累加了前面所有 AIV 的计数，一次拷贝代替逐行累加。记录按流位置分块搬进 UB（每级约 64 KB），一边消费一边预取下一级。`master` 取最后一个命中本地专家的 top-k 槽，Combine 用它决定槽组。

### 推演：两组 token 的完整走法

设 `P=2, E=4, K=2, M=4, A=1`，rank 0 持有专家 `e0/e1`，rank 1 持有 `e2/e3`，两个 rank 各有 4 个 token。下面的槽位、计数和元数据都按上面的公式手算。

```text
  rank 0 routes              rank 1 routes
    t0 -> [e0, e2]             u0 -> [e2, e3]
    t1 -> [e3, e1]             u1 -> [e0, e3]
    t2 -> [e2, -1]             u2 -> [e1, -1]
    t3 -> [e1, e0]             u3 -> [e3, e2]

  tokens per destination, and the slot each token gets in that destination's segment
    rank 0 -> rank 0: 3    t0:0  t1:1  t3:2
    rank 0 -> rank 1: 3    t0:0  t1:1  t2:2
    rank 1 -> rank 0: 2    u1:0  u2:1
    rank 1 -> rank 1: 3    u0:0  u1:1  u3:2

  rank 0 after the exchange
    received stream     [from r0: t0 t1 t3][from r1: u1 u2]
    psum_num_recv_tokens_per_rank = [3, 5]
    expert counts       e0: t0, t3, u1 = 3     e1: t1, t3, u2 = 3
    psum_num_recv_tokens_per_expert = [3, 6]     num_expanded_tokens = 6
    recv_x              [e0: t0 t3 u1][e1: t1 t3 u2]
    recv_src_metadata   t0:[ 0 -1 | 0 | 0]   t1:[-1  3 | 1 | 1]   t3:[ 3  1 | 3 | 1]
       (slot per top-k | src id | master)
                        u1:[ 2 -1 | 5 | 0]   u2:[-1  5 | 6 | 1]

  rank 1 after the exchange
    received stream     [from r0: t0 t1 t2][from r1: u0 u1 u3]
    psum_num_recv_tokens_per_rank = [3, 6]
    expert counts       e2: t0, t2, u0, u3 = 4     e3: t1, u0, u1, u3 = 4
    psum_num_recv_tokens_per_expert = [4, 8]     num_expanded_tokens = 8
    recv_x              [e2: t0 t2 u0 u3][e3: t1 u0 u1 u3]
```

以 rank 0 的 `t3` 为例：它的两个 top-k 槽（槽 0 是 `e1`，槽 1 是 `e0`）都命中本地专家，在 rank 0 自己的接收段里占第 2 个槽，随后被展开两次。`e0` 的分段按到达顺序依次是 `t0`、`t3`、`u1`，所以 `t3` 在 `e0` 中的槽是 1、在 `e1` 中的槽是 4。通信槽按「发往哪个 rank」去重，展开槽按专家计：rank 1 自己的 `u0` 只占 1 个通信槽，却在 `e2` 和 `e3` 中各占 1 个展开槽。

## 3. Combine 如何把结果带回源 rank

1. **在专家所在 rank 局部求和。** Combine 根据 `EPHandle` 的 `recv_src_metadata` 找到本 rank 为同一个源 token 计算的所有专家输出，形成一个 BF16 部分和。多路 BF16 输出在加法时用 FP32 累加（2 路局部求和走直接 BF16 向量加法快路径），并在回传前写成 BF16。只有一路远端结果时，内核可以直接从该专家输出读取并发送。 [读专家槽和构造回传地址](../deep_ep/include/deep_ep/impls/ep/combine.hpp#L69) · [局部归约](../deep_ep/include/deep_ep/impls/ep/combine.hpp#L306) · [向量归约](../deep_ep/include/deep_ep/impls/ep/combine_utils.hpp#L17)
2. **回写源 rank 的归约缓冲区。** 每个产出 rank 为某个源 token 写一项部分和，本 rank 上的部分和直接写本地，其他项由 URMA 回写。不同产出 rank 使用不同槽，槽偏移为 `slot_group * M + local_token_idx`。当 `P < K` 时，`slot_group` 取产出 rank 编号，否则取该产出 rank 对应的最后一个 top-k 槽。 [回传槽计算](../deep_ep/include/deep_ep/impls/ep/combine.hpp#L127) · [本地归约缓冲区写入](../deep_ep/include/deep_ep/impls/ep/combine.hpp#L306)
3. **在源 rank 最终求和。** Reduce epilogue 根据原始 `topk_idx` 找出需要读取的各 rank 部分和，加上可选的 BF16 `bias`，为每个原始 token 写回一行。默认输出 BF16，也可以请求 FP32 最终输出。`combine(topk_weights=...)` 的权重参数用于把各专家槽的权重值按原始 top-k 位置带回，hidden 的求和独立进行。MoE 正向中的路由权重乘法由调用方配合专家计算完成。 [最终归约及权重恢复](../deep_ep/include/deep_ep/impls/ep/combine_reduce_epilogue.hpp#L95) · [正向使用示例](../README.md#dispatch-and-combine) · [测试对照](../tests/ep/test_ep.py#L303)

### 工作内容：主机侧的一次调用

Combine 只需要 `EPHandle` 保存的路由结果。Python 层从 handle 取出 `recv_src_metadata`、`topk_idx` 和 `psum_num_recv_tokens_per_rank`，并固定使用 handle 记录的 `num_sms`。C++ 侧校验后分配一块普通张量 `send_buffer`（每个接收记录一项，暂存回传的部分和与权重），启动 combine 内核；epilogue 再分配 `combined_x` 等输出并启动 reduce epilogue。 [Python 侧 combine](../deep_ep/buffers/ep.py#L562) · [C++ 侧 combine](../csrc/buffers/ep.hpp#L578) · [epilogue 闭包](../csrc/buffers/ep.hpp#L681)

```text
  combine(x, handle, topk_weights, bias)        current NPU stream
    launch combine_impl ------------------------| [local reduce, write partials]
    record event E                              |     URMA writes in flight
    return EventOverlap(E, hook = epilogue)     |
    event.wait()                                |
      allocate combined_x / combined_topk_weights
      launch combine_reduce_epilogue_impl ------| [drain -> barrier -> final sum]
```

### 详细原理：归约缓冲区与槽组

Combine 复用同一块对称缓冲区的开头，布局是 `min(K, P)` 个槽组 × `M` 个槽，每槽放一行 BF16 hidden 加 `K` 个 float 权重。一个源 token 的每个产出 rank 各占一个槽，槽号由槽组和源 token 共同决定：`slot = slot_group * M + src_token_idx`。 [combine 记录布局](../csrc/kernels/ep/combine.hpp#L14) · [缓冲区大小](../csrc/buffers/ep.hpp#L743)

```text
  Combine comm buffer: min(K, P) slot groups x M slots
  +-----------------+-----------------+-------------------+
  | group 0         | group 1         | ...               |  slot = group * M + src_token_idx
  | [0][1]...[M-1]  | [0][1]...[M-1]  |                   |  slot bytes = H * 2 + align(K * 4, 32)
  +-----------------+-----------------+-------------------+
    each slot holds the partial sum written by one producer rank for one source token

  slot_group = (P < K) ? producer rank : the producer's master top-k slot
```

槽组规则的由来：同一个 top-k 槽只对应一个目标 rank，所以 `P >= K` 时不同产出 rank 的 master 槽互不相同，可以直接当组号；`P < K` 时 master 槽号可能达到 `K-1`，超出缓冲区的组数，改用一定小于 `P` 的产出 rank 编号。 [combine 内核的槽组](../deep_ep/include/deep_ep/impls/ep/combine.hpp#L99) · [epilogue 的槽组](../deep_ep/include/deep_ep/impls/ep/combine_reduce_epilogue.hpp#L134)

沿用上一节的例子（`K = P = 2`，组号取 master 槽）：rank 0 的 `t1` 命中 rank 1 的 `e3`（槽 0）和本地的 `e1`（槽 1），两份部分和分别落在组 0 和组 1；`t3` 的两个专家都在本地，只在组 1 有一个槽；rank 1 的 `u1` 由 rank 0 写组 0、rank 1 自己写组 1。

### 详细原理：combine 内核的任务流水

combine 内核按接收记录工作，每条记录对应「我为某个源 token 算出的若干本地专家输出」。内核把记录按源 rank 分段，以 8 条记录为一个任务，用两级流水交替取元数据和做归约；任务在各源 rank 之间轮转，起点随 rank 和 AIV 错开，让各条 Jetty 的负载均衡。 [combine_impl](../deep_ep/include/deep_ep/impls/ep/combine.hpp#L166)

```text
  per source rank s: the received records form a segment of the stream
    AIV v takes the positions (v + s * ceil(V / P)) % V, + V, + 2V, ...      (swizzle)

  task = up to 8 records of one source rank; 2-stage pipeline; round robin over source ranks

  for a record at stream position p, whose source rank is s:
    slots    = the local expert slots (>= 0) listed in recv_src_metadata[p], -1 removed
    src_tok  = src_token_global_idx - s * M
    group    = (P < K) ? my rank : master slot          dst slot = group * M + src_tok
    K weights -> the weights area of my partial   (local: reduce buffer, remote: send_buffer[p])
    s == my rank   output = reduce buffer[dst slot]                   no URMA
    s != my rank   output = send_buffer[p], and write a 2-SGE SQE straight into the SQ
                    remote address = peer_base[s] + combine offset + dst slot * slot bytes
                    SGE 0 reads x[slot] directly when the token has exactly one local slot
    num_slots >= 2 reduce in UB (BF16 -> FP32 accumulate -> BF16), then store to output

  every 8 remote tasks: ring doorbell        at the end: one strong-order NOP asking for a CQE
```

[分段与错位](../deep_ep/include/deep_ep/impls/ep/combine.hpp#L228) · [任务生成](../deep_ep/include/deep_ep/impls/ep/combine.hpp#L246) · [元数据加载与 SQE 写入](../deep_ep/include/deep_ep/impls/ep/combine.hpp#L59) · [归约与输出](../deep_ep/include/deep_ep/impls/ep/combine.hpp#L306) · [doorbell 与收尾](../deep_ep/include/deep_ep/impls/ep/combine.hpp#L336)

要点有三条：

- **只有跨 rank 的回传走 URMA。** 回传时直接把 SQE 写进 SQ 内存，不经过 `post_write` 的 UB 暂存；每 8 个远端任务敲一次 doorbell，减少门铃次数。 [直接写 SQE](../deep_ep/include/deep_ep/impls/ep/combine.hpp#L112)
- **先在产出 rank 合成一份再回传。** 通信量只与「token 命中的 rank 数」有关，与专家数无关。
- **权重和 hidden 放在同一个槽。** 权重区里不属于本 rank 的槽位写 0，最终归约时按位或就能还原完整的 `K` 个权重。 [写入权重](../deep_ep/include/deep_ep/impls/ep/combine.hpp#L94)

### 详细原理：最终归约与权重恢复

reduce epilogue 回到原始 token 的视角：对每个本 rank 的 token，按原始 `topk_idx` 找出每个目标 rank 的 master 槽，再从对应槽组读出该 rank 写来的部分和。 [combine_reduce_epilogue_impl](../deep_ep/include/deep_ep/impls/ep/combine_reduce_epilogue.hpp#L51)

```text
  one token t on its home rank: P = 4, K = 3, its experts live on ranks [1, 3, 3]

  topk slot      0          1          2
  dst rank       1          3          3
  master slot    yes        no         yes         the last slot of each rank, P >= K

  rank 1: local slots {0}      -> partial sum in group 0, weights [w0, 0 , 0 ]
  rank 3: local slots {1, 2}   -> reduced on rank 3 first, partial sum in group 2,
                                  weights [0 , w1, w2], one remote write

  epilogue on the home rank:
    inputs = bias_0?, bias_1?, group 0[t], group 2[t]   -> FP32 sum -> out[t] (BF16 or FP32)
    combined_topk_weights[t] = [w0, 0, 0] | [0, w1, w2] = [w0, w1, w2]
```

[挑选 master 槽](../deep_ep/include/deep_ep/impls/ep/combine_reduce_epilogue.hpp#L104) · [加载与归约](../deep_ep/include/deep_ep/impls/ep/combine_reduce_epilogue.hpp#L118) · [恢复权重](../deep_ep/include/deep_ep/impls/ep/combine_reduce_epilogue.hpp#L21)

`combine_reduce_vf` 有四条路径：没有输入时写 0；只有一路且输出 BF16 时直接拷贝；两路且步长等于 hidden 时做一次 BF16 向量加；其余情况把 BF16 交织成 FP32 累加后再转回 BF16（请求 FP32 输出时直接存 FP32）。 [combine_reduce_vf](../deep_ep/include/deep_ep/impls/ep/combine_utils.hpp#L17)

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

### 工作内容：EventOverlap 推迟了什么

开启 `defer_epilogue=True` 后，`dispatch()` 在主内核入队后立即返回，此时主机只完成了「校验、分配 handle 张量、启动主内核、记录 event」。其余工作装进挂在 `EventOverlap` 上的钩子里，`.wait()`（或离开 `with` 作用域）时才执行：

1. 让当前 stream 等待 event。
2. 需要主机计数时（`do_cpu_sync=True`）在主机上轮询接收计数。
3. 分配输出张量。
4. 把 copy / reduce epilogue 内核入队到当前 stream。
5. Dispatch 还要组装 `EPHandle`，并按需做确定性排序。

钩子只执行一次。Combine 的钩子不含主机等待，只有分配输出和启动 reduce epilogue。 [EventOverlap](../deep_ep/utils/event.py#L36) · [Dispatch 的钩子](../deep_ep/buffers/ep.py#L493) · [Combine 的钩子](../deep_ep/buffers/ep.py#L629)

### 详细原理：已发出、已完成、可读是三个条件

```text
  issued                        completed                       readable
  SQEs are in the SQ and        the CQE of this rank's          every rank has completed its
  the doorbell has rung.        final SQE has arrived:          own sends: each rank drained
  The issue kernel may exit,    all of this rank's writes       its own queue, then the rank
  hardware keeps moving         have landed on their            barrier confirmed that the
  the data.                     destinations.                   others did too.
       |                              |                              |
       | issue kernel ends here       | epilogue: drain CQ           | epilogue: rank barrier,
       |                              |                              |
```

三个条件回答的问题不同，需要的证据也不同：

- **已发出**只需要 doorbell。主内核此后退出不影响传输，但 `x` 和 `metadata_send_buffer` 仍会被硬件读取，没有任何 stream 追踪这段读取，所以 epilogue 闭包捕获这些张量，让它们活到排空队列为止。 [保活说明](../csrc/buffers/ep.hpp#L451)
- **已完成**靠发送方自己的 CQ。`drain` 等到的是本方队列的完成，它只说明「我发的都到了」，不说明「别人发给我的都到了」。
- **可读**要靠 rank 间 barrier。每个 rank 先排空自己的队列再进入 barrier，barrier 通过就意味着所有 rank 都完成了各自的发送，接收段里的数据才完整。epilogue 里「drain → barrier → copy / reduce」的顺序由此而来。

### 详细原理：超时与错误状态

设备侧的等待都包在 `timeout_while` 里，超时后内核把错误码写进映射到主机的状态槽并 trap；主机侧的计数等待按自己的 deadline 判超时。两种超时的默认值分别是 100 秒和 300 秒。

```text
  where a kernel can hang                              bound                 error code
  barrier: rank signal or peer slots                   num_gpu_timeout_secs  kBarrierTimeout
  CQ poll during drain                                 num_gpu_timeout_secs  kCQEPollTimeout
  a CQE reports a nonzero status                       immediate             kCQEError
  invalid Jetty metadata, SQ overflow, SQ misaligned   checked, never waits  kInvalidCommMetadata
                                                                             kSQCapacityExceeded
                                                                             kSQAlignmentError
  host: poll the receive counts (do_cpu_sync)          num_cpu_timeout_secs  host exception

  the first three codes are recoverable, the next three are not
```

[超时包装](../deep_ep/include/deep_ep/comm/barrier.hpp#L102) · [记录错误并 trap](../deep_ep/include/deep_ep/common/error.hpp#L16) · [错误码定义](../deep_ep/include/deep_ep/layout/common/error.hpp#L14)

可恢复错误带最高位标记，目前包括 barrier 超时和 CQ 超时或出错。所有 rank 停下旧工作并恢复设备后，调用 `reset()` 可以清掉计数、保留链路重新开始。 [reset](../deep_ep/buffers/ep.py#L244)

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

### Bucket：按字节段组织的集合通信

Bucket 把每个张量当作通信缓冲区内的一段字节，用「缓冲区内偏移 + 字节数」描述，一次最多 64 段，下面统一叫 bucket。 [Bucket 描述](../deep_ep/include/deep_ep/comm/bucket.hpp#L18)

#### all-gather：推模式

每个 rank 主动把自己的 shard 写进所有对端的同一偏移处，对端不需要发起读。完成后每个 rank 都持有按 rank 顺序排列的全部 shard。

```text
  all-gather: N ranks, shard = B bytes, bucket at offset O

  pure domain: rank i pushes its own shard into the same offset of every peer
      rank i:   URMA WRITE   local[O + i*B, B)  ->  peer_j[O + i*B, B)     for every j != i
      result on every rank:  [shard 0 | shard 1 | ... | shard N-1]

  hybrid (D domains x S ranks): two hops per shard
      hop 1  scale-out: (d, s) -> (d', s) for every d' != d, in-domain index unchanged,
             shard index = full rank. Every 32 MB landed, a WRITE_WITH_NOTIFY publishes the
             progress into landed_bytes[d] on the receivers.
      hop 2  scale-up : (d, s) forwards [forwarded, ready) of shard (d'*S + s) to (d, s') for
             every s' != s, as soon as its own landed_bytes[d'] advances.
```

[all_gather_impl](../deep_ep/include/deep_ep/impls/bucket/all_gather/urma.hpp#L72) · [转发远域 shard](../deep_ep/include/deep_ep/impls/bucket/all_gather/urma.hpp#L120) · [进度粒度](../deep_ep/include/deep_ep/layout/bucket/all_gather.hpp#L20)

AIV 路径把排空队列和 barrier 留给 `.wait()`，AICPU 路径在 comm stream 上直接完成收尾。 [两种路径的收尾](../csrc/buffers/bucket.hpp#L419)

#### reduce-scatter 与 all-reduce：拉模式

reduce-scatter 中每个 rank 读取其他 rank 的对应 shard 并累加进本地 shard，rank `r` 的结果就是第 `r` 个 shard。所有 rank 按相同的循环顺序读各来源，FP32 加法序列一致，结果可以逐位复现。 [reduce_scatter](../deep_ep/include/deep_ep/impls/bucket/reduce_scatter/urma.hpp#L12)

```text
  reduce-scatter: N ranks, an FP32 bucket split into N shards of B bytes, in place

  rank r walks the sources in cyclic order: s = r+1, r+2, ... (mod N)
      URMA READ_REDUCE   local[O + r*B + chunk] += peer_s[O + r*B + chunk]
  2 AIV blocks split the chunks; the first and last SQE for a source use strong placement order
```

[顺序说明](../deep_ep/include/deep_ep/impls/bucket/reduce_scatter/urma.hpp#L55)

all-reduce 复用同样的读写原语，按 NHR（非均匀分层环）计划执行：每个 chunk 切成 `N` 片，先做 `ceil(log2 N)` 个 reduce-scatter 阶段，再做同样多的 all-gather 阶段。reduce-scatter 阶段用 `READ_REDUCE`，all-gather 阶段用普通 `READ`。切片归属经过比特翻转重排，使每个阶段要传的切片能合并成少数几段连续区间。 [NhrPlan](../deep_ep/include/deep_ep/common/utils.hpp#L153)

```text
  all-reduce = reduce-scatter (ceil(log2 N) phases) + all-gather (the same number of phases)
  plan of rank 0 for N = 8; d = distance; slice indices are taken after the bit reversal

    phase   d    read from   slices transferred       amount
    RS 0    1    r + 1       [0, 4)                   4
    RS 1    2    r + 2       [0, 1) [2, 3)           2
    RS 2    4    r + 4       [0, 1)                   1      own slice now holds the full sum
    AG 0    4    r + 4       [2, 3)                   1
    AG 1    2    r + 2       [1, 2) [3, 4)           2
    AG 2    1    r + 1       [4, 8)                   4      all 8 slices complete

  data per chunk: 7 slices in RS + 7 slices in AG = 2 * (N - 1) / N of the chunk
  sync: after finishing a phase on a chunk, a rank writes its finished-chunk count into the
        next phase's reader with an inline URMA write; the reader posts only when both its own
        output and that counter are available
```

[纯域 all-reduce](../deep_ep/include/deep_ep/impls/bucket/all_reduce/urma.hpp#L12) · [阶段间通知](../deep_ep/include/deep_ep/impls/bucket/all_reduce/urma.hpp#L124)

混合域把三段串起来：域内 reduce-scatter → 跨域的 reduce-scatter 加 all-gather（只处理域内 reduce-scatter 之后归本 rank 所有的切片）→ 域内 all-gather。每条逻辑流最多 8 个 chunk 在途，chunk 大小按跨域与域内流量比在 32 到 512 MiB 之间选取。 [混合域阶段](../deep_ep/include/deep_ep/impls/bucket/all_reduce/hybrid.hpp#L24) · [chunk 大小](../csrc/kernels/bucket/all_reduce.hpp#L26)

两种 all-reduce 都由 AICPU 提交请求，AIV epilogue 负责排空队列、barrier 和可选的乘法缩放。 [all-reduce epilogue](../deep_ep/include/deep_ep/impls/bucket/all_reduce/epilogue.hpp#L10)

#### send_recv 与 ring_send_recv

```text
  send_recv(send_ops): entries (src offset, dst offset, bytes, dst rank), at most 500
      sorted by the cyclic distance from self; AIV block i handles the entries i, i + V, ...
      to a peer:  URMA WRITE   buffer[src] -> peer buffer[dst], split at 256 MB
      to self:    aclrtMemcpyAsync on the comm stream
      entry barrier before (peers consumed the old data);  .wait(): drain + barrier after

  ring_send_recv(srcs, dsts, shift): AICPU, scale-up only, destination = rank + shift
      entry barrier -> up to 4 Jetties, each writes a quarter of every bucket
      src[b] -> peer dst[b] -> drain + exit barrier
```

[send_recv 内核](../deep_ep/include/deep_ep/impls/bucket/send_recv/urma.hpp#L12) · [自拷贝](../csrc/kernels/bucket/send_recv.hpp#L32) · [按循环距离排序](../csrc/buffers/bucket.hpp#L183) · [ring_send_recv](../deep_ep/include/deep_ep/impls/bucket/ring_send_recv/urma.hpp#L13)

### PP：带 credit 的环形槽

`PPBuffer` 只与流水线上的前后两个邻居通信。发送方先等 credit，确认接收方的槽空闲后，用一条 `WRITE_WITH_NOTIFY` 同时写数据和到达序号；接收方看到序号后把数据拷走，再把新的接收计数作为 credit 写回。 [pp_send_impl](../deep_ep/include/deep_ep/impls/pp/pp_send_recv.hpp#L25) · [pp_recv_impl](../deep_ep/include/deep_ep/impls/pp/pp_send_recv.hpp#L98)

```text
  W = num_max_inflight_tensors, slot = count % W, dir selects one of the two neighbours

  sender                                                   receiver
    wait for credit: release >= send_count - W + 1
    one WRITE_WITH_NOTIFY request:
        payload -> receiver landing[dir][slot]
        notify  -> receiver arrival[dir] = send_count + 1
                                                           wait arrival >= recv_count + 1
    drain (the notify has landed)
                                                           copy landing[dir][slot] -> user tensor
    send_count += 1
                                                           recv_count += 1
                                                           WRITE sender.release = recv_count
                                                           drain
```

到达序号和 credit 都是单调递增的绝对计数，在途张量数最多为 `W`。缓冲区按两个方向各留 `W` 个槽。 [信号布局](../deep_ep/include/deep_ep/layout/pp/workspace.hpp#L8) · [缓冲区容量](../csrc/buffers/pp.hpp#L34)

### Engram：按键查远端表

Engram 把若干层键值表分散在 scale-up 域的各个 rank 上，`fetch` 按全局条目 ID 直接到持有它的 rank 读取。

```text
  tables: L layers, every rank stores n_l entries of layer l (its own shard)

  global entry g of layer l  ->  rank g / n_l,  entry g % n_l      (rank index inside the domain)
  the shards of all layers are packed back to back in the storage region

  fetch(indices[L][T][n]), entries interleaved over the AIVs:
      MTE2   peer storage[layer, entry]  --UBMEM mapping-->  UB stage
      MTE3   UB stage  ->  fetched[layer][token]           (the receive region of the buffer)
      several MTE stages keep the remote reads and the local stores overlapping
  the host gets one hook per layer; calling the hook returns that layer's views
```

[表布局](../deep_ep/include/deep_ep/layout/engram/workspace.hpp#L12) · [远端查表](../deep_ep/include/deep_ep/impls/engram/engram_fetch.hpp#L61) · [写入本地表](../csrc/buffers/engram.hpp#L89)

### 专家负载均衡：统计、规划、搬运

`lb_get_redundancy_mapping` 分三步：所有 rank 统计每个专家的路由数并互相发布；AIV 0 规划哪些专家需要复制到哪个 rank 的冗余槽；所有 AIV 按新归属重写 `topk_idx`。

```text
  lb_get_redundancy_mapping: P ranks, Q redundant slots per rank, alignment A, single domain

  1 count   routes per (block, expert) and each route's ordinal inside its block;
            grid sync, publish the per-expert totals to every peer, rank barrier
  2 plan    AIV 0 only:
              load(e) = ceil(total_tokens(e) / A)     imbalance(r) = loads owned by r - fair share
              pair the most deficient receiver with a surplus donor (a donor stays while it can
              still give); the donor hands over whole experts, largest first, into the receiver's
              redundant slots:             redundancy_mapping[receiver][slot] = e
              compact each expert's destination segments and their cumulative token thresholds
  3 remap   every AIV: a route's ordinal in the expert's global token sequence selects its
            segment    ->    remapped_topk_idx = rank * (E / P + Q) + Q + slot
```

[计数与发布](../deep_ep/include/deep_ep/impls/ep/lb_get_redundancy_mapping.hpp#L39) · [规划](../deep_ep/include/deep_ep/impls/ep/lb_get_redundancy_mapping.hpp#L139) · [重映射](../deep_ep/include/deep_ep/impls/ep/lb_get_redundancy_mapping.hpp#L393)

映射确定后，权重和梯度沿着同一组「本地专家 → 对端冗余槽」的任务搬运：

```text
  lb_prefetch_weights                                     lb_reduce_grads
    every AIV builds the list of its weights that         AIV 0 only, to avoid concurrent READs
    peers requested, taken from redundancy_mapping        barrier, draining its queue first
    barrier, then chunks striped over the AIVs:           chunks striped, peers rotated per slot:
      destination is self    -> local copy                READ_REDUCE the peer's redundant slot
      destination is a peer  -> URMA WRITE the weight     into local expert gradients (FP32 add)
    align_sq to a 4-WQEBB boundary                        a local task -> atomic-add copy
    .wait(): drain + rank barrier                         .wait(): drain + rank barrier
```

[权重预取](../deep_ep/include/deep_ep/impls/ep/prefetch_weights.hpp#L20) · [梯度归约内核](../deep_ep/include/deep_ep/impls/ep/reduce_grads.hpp#L18) · [任务构造](../deep_ep/include/deep_ep/layout/ep/lb.hpp#L40) · [分块迭代](../deep_ep/include/deep_ep/layout/ep/lb.hpp#L132)
