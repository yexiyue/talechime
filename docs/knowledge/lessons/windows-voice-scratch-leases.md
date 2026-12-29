# Windows 音色临时文件与独立租约

日期：2026-11-07。状态：Windows 已验证；macOS/Linux 未在本轮运行。适用：当前 `talechime-core` 音色库 v2，无模型、协议或公开 API 变更。

CastGlean 的音色保存、重复保存和音色包检查测试在 Windows 报文件锁错误 33。原因是 [store.rs](../../../crates/talechime-core/src/voices/store.rs) 的 `temporary()` 对内容文件自身上锁，保存或 ZIP 读取随后从路径重开；Windows 的文件锁会阻止另一句柄读取，即使在同一进程。

临时内容改为使用已有 Scratch 目录，独立 `.lease` 保护目录，`Temporary` 同时拥有内容文件与目录所有者；保留旧的当前格式废弃临时文件回收，不迁移历史资产。引用持有期间可从路径或 `reopen()` 读取，释放后清理内容及目录。

Windows 还会拒绝重命名包含锁定文件的暂存目录。因此正式发布在持有库锁时释放暂存 lease 后重命名，暂存回收也持有同一库锁，避免释放到发布之间被回收。废弃 Scratch 目录已经通过独占 lease 确认没有活动所有者；删除前释放回收者自己的锁。唯一 Scratch 目录不会被新任务接管，并发回收者重复删除只会得到不存在，不会删除活动任务。

验证：`cargo test -p talechime-core --lib --offline` 70 项通过，含内容可重开、活动 lease 不清理、释放后回收、部分发布失败和幂等重导入；相关 Clippy 严格检查与 rustdoc 通过。相邻 CastGlean 的完整宿主回归也已通过，原三项文件锁失败转为通过。审查后将两个回收测试的 Windows 目录时间设置合并为测试专用 helper，并再次通过上述 70 项测试、Clippy 与 rustdoc。测试使用合成 WAV，不需要模型、私人录音或网络。未发布 SDK 或应用版本。

## 2026-11-12：macOS 回收测试夹具修正

合并独立租约修复后，`old_scratch_is_reclaimed_only_after_its_owner_releases_the_lease` 在 macOS 的最终目录回收断言失败。夹具先将目录时间设旧，再 `drop(NamedTempFile)`；后者删除内容文件并刷新父目录修改时间，正确触发生产回收器的五分钟保护。夹具改用 `keep()` 模拟进程崩溃后遗留文件，再关闭内容句柄及租约，不变更生产回收条件；仍验证活动租约保护内容、释放后删除整个废弃目录。此补充不改变上述 Windows 历史验证结论。

本轮 macOS 验证：指定回收测试通过；`cargo test --locked -p talechime-core --lib` 全部 70 项通过，局部 rustfmt 与 diff 空白检查通过。Windows/Linux 未在本轮重跑。

## 2026-12-29 共享事务锁与临时目录并发回收

适用于 talechime-core 0.8.0。Linux CI 的预缓冲失败恢复测试在同一提交两次返回 Failed。本地 macOS 单独运行 101 次通过，Linux 容器并发执行核心测试复现，事件显示检查点写入因锁忙失败。并行启动子进程时，复制的文件描述符可以延长同一把锁的寿命。用 try_clone 保留副本后结束事务，旧实现的下一次加锁稳定得到 WouldBlock。

[共享文件锁](../../../crates/talechime-core/src/storage.rs)在作用域退出时显式解锁，检查点、配置、音色库和音色暂存租约复用。竞争事务依然立即失败。并行回收测试曾在同一系统临时目录中扫描彼此的样本，现为每个用例分配独立根目录，保留生产目录、五分钟保护和活动租约检查。

验证覆盖 Unix 描述符副本、持锁互斥、进程中断、预缓冲恢复和音色库回收。macOS 原工作区 71 项核心测试通过。Linux 本地复现使用 ARM64 容器、Rust 1.95、锁定依赖与仅含 core 和 protocol 的隔离工作区，诊断副本只增加失败事件输出。修复后四线程连续运行 50 轮，每轮 71 项全部通过。跨平台构建结果以最终提交的 CI 为准。
