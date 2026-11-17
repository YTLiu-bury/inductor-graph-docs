# Helion 课程（一）：从 torch.compile 区分到第一个分块 kernel

> 更新时间：2026-11-17
> 本课定位：先认识 Helion 和 cuTile，再手算一个一维 tiled kernel。此处代码依据 Helion 官方示例整理；本文没有声称在 GPU 或 NPU 上实测。

## 先用一句话分清三样东西

- **`torch.compile`**：捕获并编译 PyTorch 函数/模型的入口。常见链路里 TorchDynamo 捕获图，TorchInductor 作为默认后端继续生成设备代码。
- **Helion**：写自定义 kernel 的 Python DSL。我们写接近 PyTorch 的分块算法，Helion 默认把 kernel 降到 Triton，并能自动搜索 tile 等配置。
- **cuTile**：NVIDIA CUDA Tile 的 Python 编程接口，目标是 NVIDIA GPU 的 CUDA Tile/Tile IR 生态。它不是一个可直接替换 `torch.compile` 的整模型捕获器。

可以想成：`torch.compile` 是“把整段菜谱拿来分析和安排”的入口；Helion 是“自己设计一道关键工序 kernel 的表达方式”；cuTile 则是 NVIDIA 的另一套 tile kernel 编程接口。

Helion 也有 **CuTe backend**。这里 CuTe 指 CUTLASS CuTe DSL，和 cuTile 是不同项目/接口。Helion 当前主线 README 将 CuTe backend 标为 beta，并要求 CUDA 13+；TileIR backend 面向特定 NVIDIA Blackwell GPU。选 Helion backend 时，目标硬件和后端支持范围很重要。

## 它能不能替代 `torch.compile`？

通常不能把它们当成同一层的替代品：

```text
普通 PyTorch 模型
      │
      ├── torch.compile：捕获可编译区域，交给 Inductor 等后端
      │
      └── 自定义热点 kernel：可以用 Triton 或 Helion 编写
                                  │
                                  └── 生成 Triton kernel（默认后端）
```

Helion 可以用于模型里的某个自定义热点，也可和 `torch.compile` 一起用。Helion 关注 kernel 内的计算、tile 和配置选择；`torch.compile` 关注 Python/PyTorch 程序的图捕获与图级编译优化。Helion 项目本身也有与 TorchInductor/`torch.compile` 融合的能力，但这不等于 Helion 接管了 Dynamo 的整模型捕获职责。

## 第一段代码：向量加法

```python
import torch
import helion
import helion.language as hl

@helion.kernel()
def vector_add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(a)
    for tile in hl.tile(a.size(0)):
        out[tile] = a[tile] + b[tile]
    return out
```

调用形式（Helion 官方示例采用 CUDA 张量；请在其兼容的 GPU 软件栈上运行）：

```python
a = torch.randn(10, device="cuda")
b = torch.randn(10, device="cuda")
y = vector_add(a, b)
torch.testing.assert_close(y, a + b)
```

把每一行翻译成人话：

1. `hl.tile(a.size(0))` 表示“把长度为 10 的一维工作范围分成若干块”。
2. `tile` 是一段索引范围，不是另一个 Tensor，也不是用户手动写死的某个数字。
3. `a[tile]` 和 `b[tile]` 代表当前这块元素；相加后写回 `out` 的同一块位置。
4. 外层 Python 函数定义了算法；Helion 编译器把 device loop 内的计算编成 kernel。实际 tile 大小和一些执行细节由配置/自动调优决定。

## 手算：N=10，假设 tile 大小 B=4

为了先理解分块，暂时假定某次配置选了 `B=4`。注意：这只是教学假设，不代表 Helion 每次都会选 4。

第 `p` 个 program 负责的全局索引为：

```text
i = p * B + r, 其中 r = 0, 1, ..., B-1
```

program 数量：

```text
P = ceil(N / B) = ceil(10 / 4) = 3
```

逐块展开：

| program p | 产生的索引 i | 有效索引 | 说明 |
|---:|---|---|---|
| 0 | 0, 1, 2, 3 | 0, 1, 2, 3 | 4 个有效元素 |
| 1 | 4, 5, 6, 7 | 4, 5, 6, 7 | 4 个有效元素 |
| 2 | 8, 9, 10, 11 | 8, 9 | 索引 10、11 超出长度，必须被 mask/边界处理挡住 |

尾块有效元素数：

```text
N - (P - 1) * B = 10 - 2 * 4 = 2
```

正确性条件是每个 `i < N` 的位置恰好写一次，`i >= N` 的位置不能越界读写。Helion 会把这种边界语义落实到生成 kernel 的索引和 mask；具体生成代码应通过 Helion 的输出代码功能查看，不能仅凭 Python 代码猜测最终指令。

## tile 为什么会影响速度？

对这个加法，每个有效元素读 `a[i]`、读 `b[i]`、写 `out[i]`。若 dtype 是 FP32，每个元素最少搬运：

```text
4 B + 4 B + 4 B = 12 bytes
```

`N=10` 的理论最小流量是 `10 * 12 = 120 bytes`（不含额外缓存/写分配等硬件细节）。不同 tile 大小不会改变数学结果和这 120 字节的逻辑读写量，但会改变 program 数、尾块浪费、并行度、每个 program 的工作量、寄存器压力以及启动开销。

因此，“tile 越大越快”或“tile 越少越好”都不成立。小例子可能主要受 kernel 启动开销影响；大例子可能受内存带宽、并行度或资源占用影响。自动调优是按候选配置实际编译/运行/计时来找较快配置，不是一个普遍正确的贪心公式；结果还依赖设备、shape、dtype、精度和测量噪声。

## 和我们已有的 Triton-Experimental 学习怎么接起来？

共同点是都要回答“迭代空间如何切块、每块的索引是什么、边界怎么保护、读写布局如何影响性能”。不同点是抽象和负责层次：

- Triton kernel 通常显式写 `tl.program_id`、`tl.arange`、mask 与 pointer arithmetic。
- Helion 用 `hl.tile` 等结构表达分块循环，尝试从较高层算法生成 Triton，再自动探索一组配置。
- 我们的 Triton-Experimental 是 NPU Inductor 后端链路中的实现，不因为 Helion 能输出 Triton 就自动获得 Helion 的 NPU 支持。它的 lowering、linearize、layout 和 NPU 运行时兼容性仍需逐段验证。

## Helion 现在能适配 Ascend NPU 吗？

截至本课日期，Helion 官方 README 列出的正式 backend 包含默认 Triton 路径、NVIDIA TileIR 和 beta CuTe；文档没有列出 Ascend/Triton-Ascend backend。因此严谨说法是：**官方没有声明 Ascend NPU 一等支持；可能性需要实验验证，不能称为已适配。**

理论上可以尝试让 Helion 默认生成 Triton，再交给 Triton-Ascend 编译，但至少要同时满足：

1. Helion 生成的 Triton 语法/API 在 Triton-Ascend 当前版本中可用；
2. Helion 所需的 Triton Python API 与 Triton-Ascend 分支兼容；
3. PyTorch device、allocator、stream、launch 及错误处理路径能正常工作；
4. NPU lowering 支持该 kernel 用到的运算、layout、mask、reduction 等特性；
5. 数值、越界、动态 shape 和性能都有实际验证。

我们此前记录的 A5 容器版本为 `triton_ascend 3.2.2`；Helion 当前主线安装说明要求 Triton 3.5 或更新版本。两者存在版本差距，且 Triton-Ascend 是独立适配分支，单纯比较版本号也不足以证明可用。正式尝试前应重新读取目标容器版本，在隔离环境先跑最小 kernel；不要在共享容器直接升级 Triton/PyTorch/CANN。

## 这门课的递进路线

1. **本课**：名字和边界；一维分块、program 数和尾块手算。
2. **tile / grid / mask**：把 Helion 源码和实际生成的 Triton 索引逐项对上。
3. **shape、stride 与非连续输入**：算出地址公式，检验 layout 是否保留或物化。
4. **reduction**：用求和/归约验证分块后数学等价及误差来源。
5. **融合 kernel**：组合 pointwise + reduction，与 PyTorch eager、Triton/Inductor 基线比较。
6. **Autotune**：记录候选配置、编译时间、运行时间和重复测量，避免把单次最快误认为稳定最优。
7. **NPU 兼容性实验**：在隔离环境验证 Helion → Triton → Triton-Ascend → NPU 的最小链路；每一步保留代码与日志证据。
8. **和 Triton-Experimental 对照**：到具体 codegen 阶段再比较 NPU 特化策略，避免把概念相似误当成后端可以互换。

## 本课结论卡

- Helion 是 kernel DSL，不是 `torch.compile` 的整模型替代物。
- `hl.tile` 表示分块迭代；tile 大小是一个待配置/调优的策略。
- `N=10, B=4` 时有 3 个 program，最后一块只有 2 个合法元素。
- cuTile 是 NVIDIA CUDA Tile Python API；Helion 的 CuTe backend 是另外一条 CUTLASS CuTe DSL 路径。
- Helion 当前官方文档没有列出 Ascend backend；Helion + Triton-Ascend 只能作为待验证实验方向。

## 参考资料

- [Helion 官方 README：矩阵乘法、tiling、autotune、backend 与安装要求](https://github.com/pytorch/helion/blob/main/README.md)
- [Helion Kernel API：vector add 示例](https://github.com/pytorch/helion/blob/main/docs/api/kernel.md)
- [PyTorch `torch.compile` 文档：Dynamo、Inductor 与 AOTAutograd](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler.html)
- [NVIDIA CUDA Tile 官方介绍](https://developer.nvidia.com/cuda/tile)
- [cuTile Python Quickstart：硬件与安装前提](https://docs.nvidia.com/cuda/cutile-python/quickstart.html)
