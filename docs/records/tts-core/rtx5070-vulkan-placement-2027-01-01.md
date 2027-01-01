# Windows Vulkan 补测 · 显存、CPU 回退与同步

2027-01-01，针对 [TaleChime #8 补充对照](https://github.com/yexiyue/talechime/issues/8#issuecomment-8273813727)，沿用当前优化分支与已有 CUDA、AMD 样本。**部分通过，建议继续保留 issue。** 常驻长句只有 OmniVoice 明确提速并低于 0.45。Qwen 和 Vox 仍未达到 0.45，独立进程也未稳定进入 CUDA 的两倍以内。

## RTX 5070 同卡，常驻交替

A 为上轮代码加计数探针，B 为本轮候选。每个模型两进程各加载一次、各预热完整长句一次，再用标准输入交替放行 A/B 三轮，推理串行。三轮逐列取中位，显存取该进程采样最大值。提交和等待来自每次生成前后 Candle 计数差。首 PCM 从生成开始计，OmniVoice 整段返回。RTF 按各条生成秒数除以实际音频秒数计算。

|模型|版本|三轮 RTF|中位 RTF|生成 ms|音频 s|首 PCM ms|专用/共享 MiB|提交/主机等待|
|---|---|---|---:|---:|---:|---:|---:|---:|
|Qwen|A|0.5439 / 0.4926 / 0.4792|0.49256|5162|10.48|433|1668/3384|489/345|
|Qwen|B|0.4852 / 0.4861 / 0.4746|0.48521|5085|10.48|476|1677/3383|503/359|
|VoxCPM2|A|0.4559 / 0.4503 / 0.4939|0.45591|5398|11.84|351|3759/2721|906/740|
|VoxCPM2|B|0.4626 / 0.4554 / 0.4709|0.46258|5477|11.84|350|3760/2719|901/662|
|OmniVoice|A|0.3841 / 0.3852 / 0.3889|0.38525|3082|8.00|3082|1303/1701|454/33|
|OmniVoice|B|0.3246 / 0.3212 / 0.3250|0.32462|2597|8.00|2597|1305/1701|454/33|

候选相对基线的常驻 RTF 变化为 Qwen -1.5%、VoxCPM2 +1.5%、OmniVoice -15.7%。样本量小，Qwen 和 Vox 的差异落在轮间波动范围内。双进程中 B 总是第二个启动，预热生成耗时 Qwen 18707、Vox 11796、Omni 7741 ms，明显偏高。独立进程首轮为 5370、6413、4312 ms，未定位预热异常的具体原因。

## 每条重新启动 native_probe

|后端与模型|句长|加载 ms|生成 ms|音频 s|RTF|首 PCM ms|专用/共享 MiB|提交/主机等待|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|RTX Vulkan Qwen|短|4377|2046|3.04|0.67303|1029|1694/3359|270/228|
|RTX Vulkan Qwen|长|4515|5370|10.32|0.52035|1001|1668/3361|554/412|
|RTX CUDA Qwen|长|4093|2357|11.12|0.21196|759|4358/82|—|
|AMD Vulkan A Qwen|短|4736|29215|2.72|10.74081|6278|16/3348|200/135|
|AMD Vulkan B Qwen|短|4879|41424|2.72|15.22941|8320|16/3348|200/135|
|RTX Vulkan VoxCPM2|短|6929|2246|2.72|0.82574|491|3730/4506|216/150|
|RTX Vulkan VoxCPM2|长|8075|6480|11.36|0.57042|597|3751/4610|868/636|
|RTX CUDA VoxCPM2|长|6743|2528|10.72|0.23582|640|4168/82|—|
|RTX Vulkan OmniVoice|短|3627|2102|1.76|1.19432|2102|906/1573|131/34|
|RTX Vulkan OmniVoice|长|3716|4205|8.00|0.52563|4205|1122/1662|457/34|
|RTX CUDA OmniVoice|长|3433|2599|8.00|0.32488|2599|1536/82|—|
|AMD Vulkan A OmniVoice|短|3536|21714|1.75|12.40800|21714|12/2756|229/35|
|AMD Vulkan B OmniVoice|短|3515|21452|1.75|12.25829|21452|12/2756|229/35|
|RTX CUDA Qwen|短|4520|873|2.96|0.295|658|3590/82|—|
|RTX CUDA VoxCPM2|短|6524|973|3.04|0.320|453|4168/82|—|
|RTX CUDA OmniVoice|短|3587|1775|1.76|1.009|1775|1600/82|—|

RTX Vulkan 长句三轮 RTF 为 Qwen 0.5203 / 0.5202 / 0.5395、VoxCPM2 0.5645 / 0.5859 / 0.5704、OmniVoice 0.5390 / 0.5256 / 0.5244，表中列中位与采样峰值，短句各一次。CUDA 复用同卡第七轮三次独立进程长句中位，短句用之前缓存就绪后重新启动的数据。独立进程 Vulkan / CUDA 长句 RTF 比为 Qwen 2.45×、VoxCPM2 2.42×、OmniVoice 1.62×。长度不同已单列，冷启动有波动，不能判为稳定达标。AMD 表中为首次短句，按 B/A 顺序又复测 Qwen。第二组 B 为 27307 ms、RTF 10.039，A 为 28682 ms、RTF 10.545。四条 WAV 哈希一致，均为 200 次提交、135 次等待。波动明显，不能判断 AMD 性能回归是否消除。AMD 上次长句 Qwen 和 OmniVoice RTF 为 14.074 和 18.406。VoxCPM2 在 AMD 上曾遇到 queue_submit ERROR_DEVICE_LOST，伴随 WATCHDOG 和 LiveKernelEvent 141/19e，本次未重触发这条整机风险路径，仍未解决。

## 显存与四组开关

上一轮原始 release 的最慢长句 OmniVoice，逐个清掉两个变量后独立启动，音频均为 8 s。每组一次，部分有构建负载，只用于定位。该版把独显可映射 BAR 当作共享内存，导致 device 同时改变默认原生策略。

|MEMORY / NATIVE|首选 type / heap|通用原生|生成 ms|RTF|
|---|---|---|---:|---:|
|默认 / 默认|3 / 1|关|5007|0.62588|
|device / 默认|4 / 0|开|18805|2.35063|
|默认 / 1|3 / 1|开|4798|0.59975|
|device / 1|4 / 0|开|18278|2.28475|

- RTX 的 type 3 是 host cached + coherent 的系统堆，type 4 是可映射、非 CPU 缓存的本地堆，type 1 是设备本地内存。候选把 BAR 与统一内存分开，显式 device 也不再隐式开启通用算子。保留默认 type 3，按缓冲用途选择本地堆。Qwen 和 OmniVoice 默认通用关、融合开，Vox 量化权重就绪后两者开。
- 诊断从加载到两次长句，专用权重分配均落在 type 1，Qwen / Vox / Omni 累计请求 1428 / 3374 / 905 MB，含 Vox 的 197 个 Q8 分配共 1656 MB。Qwen KV 抽样 66 次均 type 4。Vox 的 16 次 128 KiB KV 从 type 3 转为 4，56 次 256 KiB 仍为 3。预热后内核输出含池复用的本地/系统逻辑 MB 分别约 6528/0.02、10677/14、13303/0。以上不等于峰值显存。
- 强制 device 的旧版诊断里 Omni 快照 343 MB 耗约 3998 ms，上传 2614 MB 耗 1251 ms。候选同开关为 66 MB / 861 ms、1367 MB / 263 ms。默认候选首轮快照同为 66 MB 但只花约 8 ms。另用 nvidia-smi dmon -s t 每秒采样，按结果写入时间和生成时长近似截取常驻区间，去掉边界。候选 Qwen / Vox / Omni 的整卡 PCIe RX、TX 采样中位分别为 15581/6830、2550/1846、6130/4934 MB/s（10、12、4 个样本）。这些瞬时读数波动很大，不能换算成进程传输总量或认定 PCIe 饱和。

## 回退和同步

独立插桩构建，关闭 LTO、16 codegen units。此组有并发编译和测试负载，耗时是定位线索。CPU 范围包含读回和等待，各计时相互嵌套，不能相加。正式成绩未开启等待跟踪。AMD 候选另开初始化时的设备信息输出。

- 加载阶段 Qwen 主机上传约 2683 MB，CPU copy2d 227 次约 503 ms。Vox 量化上传约 671 ms，另有 3 次 CPU 矩阵乘法约 379 ms。Omni 的主要权重分配延迟到首次生成。
- Qwen 常驻长句在批次中放行部分中型 F32 投影，CPU matmul 1134 → 1082 次，候选约 500 ms。205 次转 CPU 仅约 1.6 MB，却占约 2324 ms，主机等待 345 → 359。接下来优先合并跨帧读回和解码器小矩阵，减少批次切断。
- Vox 用单次 GPU 最近偶数舍入替代比较掩码。CPU 比较和条件选择各 148 → 0 次，等待 740 → 662 次。候选仍有 220 次 CPU matmul 约 1128 ms，148 次 copy2d 约 548 ms。
- Omni 非末轴半精度求和与行广播选择进入 GPU，CPU 求和 32 → 0 次，条件选择 161 → 129 次，快照 332 → 24 MB，等待仍为 33 次。剩余条件选择约 260 ms。
- 能力判断依据设备类型、可映射堆、计算子组宽度及 shuffle 支持、协作矩阵扩展和规格，保留兼容实现。AMD 上发现 packHalf2x16 累加与 CPU 有偏差，显式实现最近偶数舍入后，AMD 和 NVIDIA 的 FP16、BF16、广播掩码和舍入对照通过。Intel、Apple/MoltenVK 未实测，Metal 未改。

## 音质及复现

三个模型在 RTX 上均通过长短句、首 PCM 后放弃流并用同一实例重新生成，正常返回 stream_end，模型内部 EOS 不可见。三次独立进程长句在每个模型内 WAV 哈希一致。对第一组 47 份 WAV（含预热、开关对照及取消恢复）用 SenseVoice int8 离线转写，37 条长句完整，10 条短句的“织声”均识别为同音的“之声”。样本均有限，未检出满幅削波。

复听 RTX 长短句、常驻样本与 AMD 短句，Qwen 吐字清楚，Vox 音色和换气与基线相近，Omni 语速偏快、声音略朦胧。未听到明显重复、爆音或断尾。常驻 A/B 对比，Vox 三对 WAV 逐字节相同，Qwen 转为 24 kHz 单声道后的最大绝对差约 0.0000026。Omni 波形有明显差异，首轮 RMS 从 0.1245 到 0.1290，不能由转写一致断言音质无损。未做盲听或说话人相似度评测。

三模型 Vulkan 配置单测共 300 通过、26 忽略，CPU 配置 298 通过、20 忽略。Candle 库测试 31 通过、3 忽略，独立重放测试和 25 项显卡集成测试通过。相关 Clippy、rustdoc 和变更文件格式检查通过。

Windows 11 28000，Ryzen 7 9700X，系统可见 15.16 GiB，RTX 5070 12 GB 驱动 621.47，AMD Radeon(TM) Graphics 32.0.21042.62，CUDA Toolkit 13.0.88。按设备全名指定，分别核实 Vulkan 排序后 ordinal 0 名称和 Windows 进程 GPU LUID 尾号 15CB4 / 1E34C，phys_0。WMI 常驻约 150 ms、独立启动约 250 ms 采样，可能漏掉瞬时峰值。

沿用正文长短句、seed 42、默认流式参数。Qwen3-TTS 0.6B CustomVoice Vivian BF16，VoxCPM2 2B Q8_0 混合半精度，固定 9.52 s 合成参考及原转写（两个后端参考 WAV 的 SHA256 相同），OmniVoice 0.6B 普通话 narrator，F32 权重、FP16 主干激活。随机状态随常驻请求推进。

A 使用 TaleChime 499f4245363589e30c32a082345ff4f1dfd99e6f 加同版探针、Candle 299d80df605d24000246c2f241ddb1f94ff087eb。B 使用 TaleChime 2364ec4c51379068415603e220ce2590bcee7c1c、Candle 8c45131ca47321371f5eb325b5f88826ae883f37。两棵 perf/rtx-vulkan 工作树均为本地提交，未推送或改变默认依赖。B 探针 SHA256 为 6CCD816259CD05E98B5AB0C6CA5F424231FEC06C6284CA5F84BF53B99A959782。原 CUDA 与初次 AMD 验收使用 TaleChime 708888928712d6c8b6fcee8b04f43cd4db7fa9f1、Candle 9d8617ea724b4cb0d057433cdb1de20e757c53e6。

Rust 1.99.0 MSVC，隔离构建副本以本地 path patch 链接 Candle，用 cargo tree 和编译日志核实。TALECHIME_CANDLE_FRAME=1，正式构建使用

```powershell
cargo build --offline --locked --release -j 10 -p talechime -p talechime-backends --no-default-features --features talechime/cli,talechime/qwen-vulkan,talechime/voxcpm-vulkan,talechime/omnivoice-vulkan --bin talechime --example native_probe
```

常驻探针额外设置 TALECHIME_PROBE_REPEATS=3、TALECHIME_PROBE_GATE=1，普通独立进程均不设置。未上传权重、参考录音或原始日志。