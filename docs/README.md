# Nx 文档

这个目录包含了Nx项目的深入技术文档。

## 文档索引

### 架构与实现

- **[Nx → EXLA → XLA 完整调用链路分析](./nx-exla-xla-call-chain.md)**
  - 详细追踪一个简单的张量加法操作从Elixir代码到XLA机器码的完整流程
  - 包含所有关键文件的位置、行号和代码片段
  - 适合想要深入理解Nx/EXLA内部实现的开发者
  - 配套示例代码：[add_example.exs](./add_example.exs)

### 示例代码

- **[add_example.exs](./add_example.exs)**
  - 演示Nx.add操作在不同backend下的使用
  - 包含BinaryBackend、EXLA Backend和defn JIT编译的例子
  - 运行方式：`cd nx && iex -S mix`，然后执行 `c "docs/add_example.exs"`

## 贡献

欢迎贡献更多的技术文档！
