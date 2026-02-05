# Nx Add 操作示例
#
# 这个脚本演示了文档 nx-exla-xla-call-chain.md 中描述的调用链路
#
# 运行方式：
#   cd nx && iex -S mix
#   然后在iex中: c "docs/add_example.exs"

IO.puts("\n=== Nx Add 操作示例 ===\n")

# 1. 使用默认 BinaryBackend
IO.puts("1. 使用 Nx.BinaryBackend（纯Elixir实现）")
a = Nx.tensor([1, 2, 3], backend: Nx.BinaryBackend)
b = Nx.tensor([4, 5, 6], backend: Nx.BinaryBackend)
c = Nx.add(a, b)
IO.inspect(c, label: "结果")

# 2. 使用 EXLA Backend（需要EXLA可用）
if Code.ensure_loaded?(EXLA) do
  IO.puts("\n2. 使用 EXLA.Backend（JIT编译到CPU/GPU）")

  # 设置默认backend为EXLA
  Nx.default_backend(EXLA.Backend)

  a_exla = Nx.tensor([1, 2, 3])
  b_exla = Nx.tensor([4, 5, 6])
  c_exla = Nx.add(a_exla, b_exla)
  IO.inspect(c_exla, label: "EXLA结果")

  # 3. 使用 defn 进行JIT编译
  IO.puts("\n3. 使用 defn 进行JIT编译")

  defmodule AddExample do
    import Nx.Defn

    # 这个函数会被EXLA编译为XLA代码
    defn add_tensors(a, b) do
      Nx.add(a, b)
    end
  end

  # 第一次调用会触发编译
  IO.puts("第一次调用（会触发编译）...")
  result1 = AddExample.add_tensors(
    Nx.tensor([1.0, 2.0, 3.0]),
    Nx.tensor([4.0, 5.0, 6.0])
  )
  IO.inspect(result1, label: "defn结果")

  # 第二次调用会使用缓存的编译结果
  IO.puts("\n第二次调用（使用缓存）...")
  result2 = AddExample.add_tensors(
    Nx.tensor([10.0, 20.0, 30.0]),
    Nx.tensor([40.0, 50.0, 60.0])
  )
  IO.inspect(result2, label: "defn结果（缓存）")

  # 4. 查看编译后的MLIR（需要设置环境变量）
  IO.puts("\n4. 查看MLIR IR")
  IO.puts("提示：设置 ERL_COMPILER_OPTIONS='[debug_info]' 可以查看更多编译信息")
  IO.puts("提示：在defn中使用 EXLA.jit/2 的 debug: true 选项可以看到编译时间")

  # 使用debug选项
  defmodule DebugAdd do
    import Nx.Defn

    defn add_with_debug(a, b) do
      Nx.add(a, b)
    end
  end

  # 使用EXLA.jit显式编译并启用debug
  jit_fun = EXLA.jit(&DebugAdd.add_with_debug/2, debug: true)

  IO.puts("\n使用 debug: true 编译...")
  result_debug = jit_fun.(
    Nx.tensor([1.0, 2.0]),
    Nx.tensor([3.0, 4.0])
  )
  IO.inspect(result_debug, label: "Debug结果")

  # 5. 广播示例
  IO.puts("\n5. 广播（Broadcasting）示例")

  # 标量 + 向量
  scalar = Nx.tensor(10.0)
  vector = Nx.tensor([1.0, 2.0, 3.0])
  broadcast_result = Nx.add(scalar, vector)
  IO.inspect(broadcast_result, label: "标量+向量")

  # 不同形状的张量
  matrix = Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])  # shape: {2, 3}
  row = Nx.tensor([10.0, 20.0, 30.0])  # shape: {3}
  broadcast_result2 = Nx.add(matrix, row)
  IO.inspect(broadcast_result2, label: "矩阵+行向量")

  # 恢复默认backend
  Nx.default_backend(Nx.BinaryBackend)
else
  IO.puts("\n⚠️  EXLA不可用，跳过EXLA示例")
  IO.puts("运行 'cd exla && mix deps.get && mix compile' 来安装EXLA")
end

IO.puts("\n=== 示例完成 ===")
IO.puts("\n💡 要深入了解调用链路，请查看 docs/nx-exla-xla-call-chain.md")
