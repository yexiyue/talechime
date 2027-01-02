# Design

## Context

本变更基于 [TaleChime a290acd](https://github.com/yexiyue/talechime/tree/a290acd305a8b8242755ad64f3561d15b4ab4ef0) 与其固定的 [Candle f507043e](https://github.com/yexiyue/candle/tree/f507043e3a644f7088f0e33061b4d678d81e0722)。现有后端已经共享部分融合算子，模型层还有直接调用 Vulkan 的优化。见[三模型既有验证记录](../../../docs/records/tts-core/portable-vulkan-macos-2027-01-01.md)。这些记录只能提供输入与回归方法，不能证明 Radeon 上的结果。

调研对象固定为 [Qntology 70bb874](https://github.com/Qntology/candle-rocm-vulkan/tree/70bb8747e3404e008b69a6dad8bfa931f2778d11)。其工作区基于 Candle 0.11.0，本 fork 为 0.11.1。以下为源码审阅和拟采用的设计，未做 Windows HIP 构建或 AMD 真机测量。

## Goals / Non-Goals

- 首个验收目标为 Windows 11 x64 上至少一张有明确型号、gfx、驱动和 SDK 记录的 Radeon 独显。每个模型分别取得可运行、质量通过和性能数据三类证据。
- 保留一套 Candle 张量语义，优先复用 AMD 库和现有算子。每个模型只维护推理策略、状态与参数。
- 本期排除训练、整仓替换、图捕获、全量自动调优、桌面默认启用、跨后端零拷贝、核显或所有 RDNA 型号支持承诺。Linux 和其他架构可另行验证。

## Decisions

### 1. 按职责移植上游模块

| 上游证据 | 可复用部分 | 需要调整的边界 |
| --- | --- | --- |
| [hip-sys 构建](https://github.com/Qntology/candle-rocm-vulkan/blob/70bb8747e3404e008b69a6dad8bfa931f2778d11/hip-sys/build.rs#L426-L432) 与 [hip-runtime](https://github.com/Qntology/candle-rocm-vulkan/tree/70bb8747e3404e008b69a6dad8bfa931f2778d11/hip-runtime/src) | HIP ABI、设备、内存、流、模块、BLAS 句柄的封装 | 仅引入需要的符号。隔离不安全调用，检查错误码和整数转换。保留现有 RNG 契约，不强制 hipRAND |
| [构建脚本](https://github.com/Qntology/candle-rocm-vulkan/blob/70bb8747e3404e008b69a6dad8bfa931f2778d11/candle-core/build.rs#L443) 与 [后端](https://github.com/Qntology/candle-rocm-vulkan/tree/70bb8747e3404e008b69a6dad8bfa931f2778d11/candle-core/src/rocm_backend) | HIP 内核编译、模块加载、按布局分派 | 单独的可选内核包承载构建逻辑。仅给本 fork 的设备、存储、量化、随机数与自定义算子入口增加必要分支 |
| [内核库探测](https://github.com/Qntology/candle-rocm-vulkan/blob/70bb8747e3404e008b69a6dad8bfa931f2778d11/hip-runtime/src/blas.rs#L408) 和 [GEMM 选择](https://github.com/Qntology/candle-rocm-vulkan/blob/70bb8747e3404e008b69a6dad8bfa931f2778d11/candle-core/src/rocm_backend/device.rs#L233) | 检查架构数据，保留 HIP 矩阵实现 | 上游明确缺失时避开 rocBLAS。未知状态也要隔离，文件存在无法证明实际问题可执行 |
| [存储算子](https://github.com/Qntology/candle-rocm-vulkan/blob/70bb8747e3404e008b69a6dad8bfa931f2778d11/candle-core/src/rocm_backend/storage.rs#L924) 和 [自定义算子](https://github.com/Qntology/candle-rocm-vulkan/blob/70bb8747e3404e008b69a6dad8bfa931f2778d11/candle-core/src/custom_op.rs#L41-L45) | 取卷积展开、转置卷积与批矩阵乘的设备实现 | 逐条审计 `to_cpu` 和 `cpu_fwd`。禁止把整块底层存储上传下载设成默认行为 |
| [量化实现](https://github.com/Qntology/candle-rocm-vulkan/blob/70bb8747e3404e008b69a6dad8bfa931f2778d11/candle-core/src/quantized/rocm.rs) 与 [注意力契约](https://github.com/Qntology/candle-rocm-vulkan/blob/70bb8747e3404e008b69a6dad8bfa931f2778d11/candle-nn/src/flash_attn.rs) | Q8_0 单行点积、多行和分块解量化方案，GQA 与因果注意力 | 只迁移已验证的块格式与精度。窗口和右下对齐因果掩码不能替代任意偏移的加性掩码 |

整仓合并会引入另一组 OpenCL、Vulkan、非语音算子与共享枚举变更。按模块移植可沿用本 fork 的张量、错误、训练开关和跨后端测试。逐文件建立来源清单，遵循 [Qntology NOTICE](https://github.com/Qntology/candle-rocm-vulkan/blob/70bb8747e3404e008b69a6dad8bfa931f2778d11/NOTICE)，保留 Qntology、Candle 和 Nu11ified/Manas 等适用声明、许可文本与修改标记。AMD 二进制单独核查分发条件。

### 2. 一条设备执行链

```mermaid
flowchart TD
    A[TaleChime 设备请求与模型策略] --> B[Candle 张量与通用融合接口]
    B --> C[ROCm 存储与算子分派]
    C --> D[已验证的 AMD 库]
    C --> E[原生 HIP 内核或设备组合]
    D --> F[同一设备与执行流]
    E --> F
    F --> G[必要的控制标量和最终 PCM]
```

- `hip-sys` 管 ABI，`hip-runtime` 管资源所有权、驱动能力和库句柄。`candle-core` 管布局、分派、量化与执行统计，`candle-nn` 管通用算子语义，TaleChime 管输入、采样状态、取消和模型装配。模型名、音色和 EOS 编号留在模型内。
- 首版每个逻辑设备使用同一有序流，库句柄绑定该流。提交前检查设备身份、字节跨度、offset、stride、别名和输出尺寸。同步点仅放在必要的主机读取、显式等待和释放边界。工作区按完成事件复用，失败后隔离未完成批次。
- 库不可用或不支持该形状时，在提交前改用原生 HIP 或设备上的等价组合。无法证明未提交的错误终止本次请求，禁止再次累加输出或重复消费 RNG。常规路径缺算子直接返回可定位错误。只有显式诊断允许受控 CPU 对照，按阶段记录传输及原因，排除出原生结果。
- 沿用通用算子入口。新增能力优先放在独立 ROCm 模块，模型专属分支只负责把参数交给接口。无需经 Vulkan 缓冲区中转，不依赖 Vulkan 的调优缓存或私有 shader 类型。

### 3. 构建和官方库策略

首版提供独立的 CPU + ROCm 构建，沿用动态 Windows CRT 和现有 ORT 锁定，使用明确版本的 Windows SDK。编译器、头文件、导入库、运行库和架构数据来自同一套受支持的安装。显式传入 gfx 目标列表，产物按目标、编译选项和源码指纹分开。禁止自动混用传统 HIP SDK 与 Core SDK。没有 AMD 卡的构建机也必须能够指定目标。

HIP 基础运行库采用专用产物直接链接。无 HIP 依赖的启动检查工具在子进程中启动探针，区分加载器失败、探针异常、超时与设备不合格。直接启动缺 DLL 的专用程序可能在进入 main 前失败。可选数学库延迟加载，探针按设备、SDK、驱动、库文件身份和目标精度验证最小计算与读回。探针失败仅禁用对应候选，基础 HIP 失败则禁用设备。无可靠探测结果时只用已验证的 HIP 路径。首版要求用户侧安装 SDK，不捆绑 DLL。

| 工作负载 | 首选 | 边界与备选 |
| --- | --- | --- |
| 预填充、FFN、批矩阵乘 | rocBLAS GEMM 和 strided batched GEMM，按布局验证转置与 leading dimension | 单行、小矩阵或无解时用 HIP。广播批次不满足固定步幅时分组或显式设备端整理 |
| 投影与后处理 | 使用 rocBLAS 默认分派 | [rocBLAS 已可按架构、类型和问题选择实现](https://rocm.docs.amd.com/projects/rocBLAS/en/latest/conceptual/rocblas-design-notes.html)。仅在融合后处理可保留舍入、满足工作区预算且实测获益时直接调用 hipBLASLt |
| 普通、逐通道、转置卷积 | 先有 HIP 直接核或展开加 GEMM 的正确路径，再测试 MIOpen | [传统 Windows HIP SDK 7.2](https://rocm.docs.amd.com/projects/install-on-windows/en/latest/conceptual/component-support.html) 与 [Core SDK 10.1](https://rocm.docs.amd.com/en/docs-10.1.0/about/release-notes.html) 组件范围不同。按安装和实际描述符试算，核对一维映射、分组、膨胀、输出补齐和工作区 |
| SDPA、Q8_0、采样和小型融合 | HIP 专用核或设备组合 | 优先保证精度和减少回读。Composable Kernel 等保留为后续候选，不增加首版依赖 |

基线按能力和形状确定性选择，记录候选拒绝原因。没有同卡数据前不照搬上游阈值，不引入第二套持久化自动调优系统。

### 4. 复用 CUDA 的范围

以 [CUDA 调用方](https://github.com/yexiyue/candle/blob/f507043e3a644f7088f0e33061b4d678d81e0722/candle-core/src/cuda_backend/fused.rs)、[设备代码](https://github.com/yexiyue/candle/blob/f507043e3a644f7088f0e33061b4d678d81e0722/candle-kernels/src/fused.cu) 和 [通用入口](https://github.com/yexiyue/candle/blob/f507043e3a644f7088f0e33061b4d678d81e0722/candle-nn/src/fused.rs) 为基准。

1. 共享张量形状、合法性检查、数值参考和测试向量。对 SwiGLU、Snake、分半旋转、逐通道卷积提取可复用的索引与逐元素数学函数。仅在确有双端复用时抽成公共头，保留薄的 CUDA 与 HIP 入口。
2. 对 SDPA 和归约可用 HIPIFY 生成审阅起点。重写 CUDA 半精度头、固定 32 车道和全掩码 shuffle，按设备 wave 宽度、部分活跃车道和尾块验证，保留通用归约。禁止用换宏的方式直接启用 CUDA 特有路径。
3. CUDA 驱动、cudarc、PTX、cuTile、MMA 和 Graph 留在原后端。ROCm 构建不要求安装 CUDA。复用改动必须单独通过原 CUDA 构建和数值回归。

### 5. 三模型算子缺口与验证顺序

下表是待验证的覆盖清单。每项需由模型调用轨迹补充真实形状、dtype、布局和调用次数，标注库、HIP、设备组合、必要主机操作或缺失。以实际命中为准。

| 范围与源码锚点 | 复用及待补项 | 关键对照 |
| --- | --- | --- |
| 共同主干 | 存储复制、切片与写入、广播、比较与选择、转换、嵌入、gather/scatter、归约、RMSNorm/LayerNorm、激活、RoPE、KV、GQA、softmax/log_softmax、SDPA、SwiGLU | 非连续与非零偏移，不同 Q/K 长度，掩码极值，F16/BF16 输入按参考累加，F32 基线 |
| [Qwen 采样](../../../crates/qwen3-tts/src/generation/sampling.rs) 和 [码本](../../../crates/qwen3-tts/src/models/code_predictor.rs) | BF16 主干，掩码符号缩放、屏蔽与 EOS、greedy 和固定种子 top-k=50/top-p，预处理嵌入与 16 路有序求和，F32 声码器、SnakeBeta、上采样 | 只回读控制 ID，拒绝快速路径还原 RNG。累加用 F32，输出只转换一次。验证 `256 + 1 - 256`、并列和跨帧状态 |
| [VoxCPM2 主干](../../../crates/voxcpm/src/transformer.rs) 和 [声学模型](../../../crates/voxcpm/src/acoustic.rs) | GGUF Q8_0 多行预填充与单行解码，分块反量化，F16 LocDiT 投影与 FFN，残差归一化、最近偶数舍入、逐通道和转置卷积 | KV 非末端写入、偏移掩码、保留残差中间舍入，限制反量化工作区，检查结束原因和尾音 |
| [OmniVoice 主干](../../../crates/omnivoice/src/stage0_qwen3.rs) 和 [位置更新](../../../crates/omnivoice/src/stage0_model.rs) | F16 注意力与批投影，掩码 token、置信度、贪心 top1 或非零温度 Gumbel、位置选择和写回，F32 音频解码 | 比较每轮声码和置信度。固定同一声码跨后端解码，分开排查生成偏差和声音发闷 |

### 6. TaleChime 的最小接线

- 从模型 crate 的 `rocm` 特性向上连接 `talechime-backends` 和 `talechime` 的三个按模型特性。仅把设备枚举、显式选择和错误映射暴露给协议层，在 v7 既有请求中使用 `rocm`，不增加命令或协商流程。专用构建配套使用同版本客户端，默认 CLI 和独立 CUDA 程序的发行边界不变。
- 注册表区分编译能力与可用能力。准备和已有资源加载共用一次目标解析，绑定物理设备身份与逻辑设备。持有模型的推理线程负责设备资源，Tokio LocalSet 负责会话与有界流，取消时停止新提交并等待已提交资源安全退出。
- 后端相关的缓存键包含模型和权重身份、Candle 修订、执行设备、精度及相关内核版本。探针结论另按驱动与 SDK 身份失效。一般测试只用合成数据，显式真机验收才读取本地权重与授权参考音频。

## Risks / Trade-offs

- SDK 列出组件但某个 gfx 无对应内核 → 先隔离探测，实测覆盖的组合逐项登记，未测设备不继承资格。
- 低精度舍入或随机序列差异随自回归放大 → 先测固定输入的中间结果，再对齐声码、同码解码和自然合成。禁止只按 WAV 哈希或频谱判定音质。
- 小批量 GEMM 或工作区分配拖慢短句 → 分离冷启动、热执行、内存峰值和读回等待，记录相同工作量与自然结束两组数据。
- Windows 并行修改共享入口 → 两仓库使用独立 worktree、构建目录和临时缓存。共享文件只做最小接线，冲突按接口逐处解决，禁止整文件覆盖或改写 Vulkan 分支。

## Migration Plan

1. 先在独立 Candle 分支完成运行时、通用算子与数值测试。共享修改限于 manifests、设备/存储/量化枚举、CustomOp、必要的 NN 入口与可移植函数。保持 Vulkan 源码、校准、基准和既有 OpenSpec 不变。
2. 核对 Windows 最新提交后合并到 ROCm 工作分支，回归旧后端。待 Candle 提交可由另一台机器拉取，再在独立 TaleChime 分支一次性更新根补丁中的 core、nn、transformers、metal-kernels 和锁文件，复核缓存身份与 NOTICE。禁止提交本机路径。
3. 按模型逐个开放显式设备。验证单模型和三模型组合、默认构建、失败恢复及旧客户端隔离。按[集成验收](specs/tts-rocm-integration/spec.md)记录真机结果，保留原始日志和试听件在仓库外。
4. 回滚先停用相应的 ROCm 特性及专用构建。如需回退依赖，恢复成组的修订与锁文件并重新验证 Vulkan 现行基线。仅作废 ROCm 派生产物，保留原权重与其他后端缓存。

## Open Questions

- 首张能取得的 Radeon 独显型号及其实际 SDK 组合待真机登记。哪些形状值得直接使用 Lt 或 MIOpen 由端到端数据决定，缺少证据时继续使用基线路径。

## 实施基线

2027-01-01 两仓库分别从上文固定的可移植基线建立独立的 `feat/rocm-tts` 工作树。开始时 Windows 的 `perf/rtx-vulkan` 分别为 Candle `89cc2e5d` 和 TaleChime `c01ae469`。共享接口见迁移计划，ROCm 构建设置工作树外的专用 `CARGO_TARGET_DIR` 和 `CANDLE_CACHE_DIR`，不向原工作树写入构建脚本、依赖覆盖或调优数据。

## 固定形状 HIP Graph

复用 CUDA 路径的图生命周期约束，HIP 通过独立的非阻塞录制流和绑定该流的 rocBLAS 句柄记录设备操作，回放与普通提交共用有序默认流。图内临时存储仅允许复用本次录制分配且已释放的计算缓冲。静态上传、外部权重、工作区和返回值分别持有。禁止在录制中读回或调用用户回调。仅录制失败可保留已完成的预热结果，提交失败必须终止请求。

通用回放接口保留在 Candle。Qwen 一次返回声学码和残差和，VoxCPM2 按步数、引导系数位模式和类型保存一个声学特化及其时间表。模块计时回到逐算子路径。两条路径均保留进程级关闭开关。
