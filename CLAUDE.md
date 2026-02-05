# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 仓库概览

这是 Elixir-Nx 项目的 monorepo，包含三个主要子项目：

- **Nx**: 核心张量库，提供多维数组和数值计算定义（numerical definitions）
- **EXLA**: 基于 Google XLA 的编译器/后端，支持 CPU/GPU/TPU 的 JIT 编译
- **Torchx**: 基于 LibTorch 的后端，支持 CPU/GPU

每个子项目都有自己的 `mix.exs`、`lib/` 和 `test/` 目录。

## 常用命令

### 依赖管理和编译

从根目录统一执行（会自动在所有子项目中运行）：
```bash
mix setup          # 获取所有依赖
mix compile        # 编译所有项目
```

在特定子项目中执行：
```bash
cd nx && mix deps.get && mix compile
cd exla && mix deps.get && mix compile
cd torchx && mix deps.get && mix compile
```

### 测试

从根目录运行所有测试：
```bash
mix test
```

在特定子项目中运行测试：
```bash
cd nx && mix test
cd exla && mix test
cd torchx && mix test
```

运行单个测试文件：
```bash
cd nx && mix test test/nx/defn_test.exs
cd exla && mix test test/exla/defn/api_test.exs
```

运行特定测试行：
```bash
cd nx && mix test test/nx/defn_test.exs:123
```

### 代码检查

```bash
cd nx && mix format --check-formatted    # 检查代码格式
cd nx && mix compile --warnings-as-errors # 将警告视为错误
```

### EXLA 特定命令

EXLA 涉及 C++ 编译和 XLA 二进制文件：

```bash
cd exla && mix deps.get                   # 会自动下载 XLA 预编译二进制文件
cd exla && make clean                     # 清理编译缓存
cd exla && EXLA_FORCE_REBUILD=partial mix compile  # 部分重新编译（删除 libexla.so 缓存）
cd exla && EXLA_FORCE_REBUILD=true mix compile     # 完全重新编译（删除所有缓存和中间文件）
```

GPU 支持（CUDA）：
```bash
XLA_TARGET=cuda EXLA_TARGET=cuda mix test
```

GPU 支持（ROCm）：
```bash
XLA_TARGET=rocm EXLA_TARGET=rocm mix test
```

### 交互式开发

```bash
cd nx && iex -S mix      # 启动带有 Nx 的交互式 shell
cd exla && iex -S mix    # 启动带有 EXLA 的交互式 shell
```

运行示例：
```bash
cd exla && mix run examples/regression.exs
```

## 架构概览

### Nx 核心架构

- **`lib/nx.ex`**: 主要 API 入口，包含大部分张量操作函数（~15000 行）
- **`lib/nx/defn.ex`**: 数值定义（numerical definitions）的宏系统，支持多阶段编程和自动微分
- **`lib/nx/backend.ex`**: Backend 行为（behavior），定义了所有后端必须实现的接口
- **`lib/nx/binary_backend.ex`**: 纯 Elixir 的默认后端实现
- **`lib/nx/lin_alg/`**: 线性代数操作（QR、SVD、Cholesky、Eigh 等）
- **`lib/nx/serving.ex`**: 分布式服务系统，支持批处理、流式处理和分区

关键概念：
- **defn**: 类似 Elixir 的 `def`，但专门用于数值计算，可以被 JIT 编译到 GPU
- **Backend**: 可插拔的后端系统，允许相同的 Nx 代码在不同硬件上运行
- **Multi-stage programming**: defn 代码首先被转换为计算图，然后可以被编译器优化和转换

### EXLA 架构

EXLA 是 XLA（Accelerated Linear Algebra）的 Elixir 绑定：

- **`lib/exla.ex`**: 主入口
- **`lib/exla/backend.ex`**: 实现 `Nx.Backend` 行为
- **`lib/exla/defn.ex`**: defn 编译器实现，将 Nx 表达式转换为 XLA 计算
- **`lib/exla/client.ex`**: XLA 客户端接口（CPU/GPU/TPU）
- **`lib/exla/mlir/`**: MLIR（多级中间表示）相关模块
- **`c_src/exla/`**: C++ NIF 代码，与 XLA C++ API 交互
  - `exla.cc`: NIF 入口
  - `exla_client.cc`: XLA 客户端包装
  - `exla_mlir.cc`: MLIR 操作
  - `custom_calls/`: 自定义 XLA 操作（QR、Eigh、LU 分解等）

编译流程：
1. Elixir defn 代码 → Nx 表达式图
2. Nx 表达式图 → MLIR 表示
3. MLIR → XLA HLO（高级操作）
4. XLA 编译器 → 目标平台机器码（CPU/CUDA/ROCm/TPU）

### Torchx 架构

Torchx 提供 LibTorch（PyTorch C++ 前端）后端：

- **`lib/torchx.ex`**: 主入口
- **`lib/torchx/backend.ex`**: 实现 `Nx.Backend` 行为
- 自动下载预编译的 LibTorch 二进制文件
- 支持 CPU 和 CUDA

## 开发约定

### 代码风格

- 使用 `mix format` 格式化代码
- 为生成的代码中的注释使用中文（根据用户配置）

### 测试约定

- 每个模块都应该有对应的测试文件（`test/module_name_test.exs`）
- EXLA 测试需要设置 `XLA_FLAGS=--xla_force_host_platform_device_count=4` 来模拟多设备
- 某些测试需要 `epmd -daemon` 运行以支持分布式测试

### EXLA C++ 开发

如果修改 `c_src/exla/` 中的 C++ 代码：

1. C++ 代码必须是 C++17 标准
2. 需要链接 XLA extension library（`-lxla_extension`）
3. 编译后的 NIF 库位于 `cache/libexla.so`
4. 使用 `EXLA_FORCE_REBUILD=true mix compile` 进行完全重新编译
5. 查看 `Makefile` 了解编译标志和路径设置

### 环境变量

**EXLA 相关**：
- `XLA_TARGET`: XLA 编译目标（cpu, cuda, rocm）
- `EXLA_TARGET`: EXLA 运行目标（cuda, rocm）- 仅用于开发
- `EXLA_CPU_ONLY`: 禁用 CUDA 功能
- `EXLA_FORCE_REBUILD`: 强制重新编译（none/partial/true）
- `XLA_CACHE_DIR`: XLA 缓存目录
- `XLA_FLAGS`: XLA 运行时标志

**Torchx 相关**：
- `LIBTORCH_VERSION`: LibTorch 版本（2.4.0+）
- `LIBTORCH_TARGET`: CUDA 版本（cpu, cu118, cu126, cu128 等）
- `LIBTORCH_DIR`: 自定义 LibTorch 目录

## 性能考虑

- 纯 Elixir 的 `Nx.BinaryBackend` 性能较低，主要用于测试和开发
- EXLA 和 Torchx 后端提供 3-4 个数量级的性能提升
- defn 函数可以通过 `EXLA.jit/1` 或 `Torchx.jit/1` 进行 JIT 编译
- GPU 操作需要正确设置 client 和 device_id

## 常见问题

### EXLA 编译失败

1. 检查依赖版本是否匹配（参见 `mix.exs` 中的 `:xla` 版本）
2. 确保有正确的编译器（gcc/clang）和 `make`
3. 尝试 `EXLA_FORCE_REBUILD=true mix compile`
4. 检查 `protoc` 版本冲突（XLA 内置 protoc，外部 protoc 可能冲突）

### NIF 加载失败

查看启动时的 `Failed to load NIF library` 异常信息，通常是由于：
- 缺少依赖库（erlang-dev）
- CUDA 符号缺失（设置 `EXLA_CPU_ONLY=1`）
- 编译产物缓存损坏（使用 `EXLA_FORCE_REBUILD`）

### GPU 不可用

- 确保设置了 `XLA_TARGET` 和 `EXLA_TARGET`
- 检查 CUDA/ROCm 是否正确安装
- 在代码中指定后端：`Nx.default_backend({EXLA.Backend, client: :cuda})`
