using RecursiveArrayTools, CUDA, Test, Zygote, Adapt, KernelAbstractions
CUDA.allowscalar(false)

# Test indexing with colon
x = zeros(5)
y = VectorOfArray([x, x, x])
y[:, :]

KernelAbstractions.get_backend(y) isa KernelAbstractions.CPU

x = CUDA.zeros(5)
y = VectorOfArray([x, x, x])
y[:, :]

KernelAbstractions.get_backend(y) isa CUDA.CUDABackend

# Test indexing with boolean masks and colon
nx, ny, nt = 3, 4, 5
x = CUDA.rand(nx, ny, nt)
m = CUDA.rand(nx, ny) .> 0.5
x[m, :]

va = VectorOfArray([slice for slice in eachslice(x, dims = 3)])
@test va[m, :] ≈ x[m, :]

xc = Array(x)
mc = Array(m)
@test xc[mc, :] ≈ Array(va[m, :])

# Check differentiation with GPUs

p = cu([1.0, 2.0])
function f(p)
    x = VectorOfArray([p, p])
    return sum(CuArray(x))
end
Zygote.gradient(f, p)

# Check conversion to dense GPU array
va_cu = stack(va.u)

@test va_cu isa CuArray
@test size(va_cu) == size(x)

a = VectorOfArray([ones(2) for i in 1:3])
_a = Adapt.adapt(CuArray, a)
@test _a isa VectorOfArray
@test _a.u isa Vector{<:CuArray}

b = DiffEqArray([ones(2) for i in 1:3], ones(2))
_b = Adapt.adapt(CuArray, b)
@test _b isa DiffEqArray
@test _b.u isa Vector{<:CuArray}
@test _b.t isa CuArray

# Conversion of partitioned solution states must stay on the GPU.
states = [
    ArrayPartition(CUDA.fill(1.0f0, 2), CUDA.fill(2.0f0, 3)),
    ArrayPartition(CUDA.fill(3.0f0, 2), CUDA.fill(4.0f0, 3)),
]
partitioned_sol = DiffEqArray(states, Float32[0, 1])
partitioned_cu = CuArray(partitioned_sol)
@test partitioned_cu isa CuArray
@test size(partitioned_cu) == (5, 2)
@test Array(partitioned_cu) == Float32[1 3; 1 3; 2 4; 2 4; 2 4]

matrix_states = [
    ArrayPartition(CUDA.fill(1.0f0, 2, 2), CUDA.fill(2.0f0, 1)),
    ArrayPartition(CUDA.fill(3.0f0, 2, 2), CUDA.fill(4.0f0, 1)),
]
@test Array(CuArray(VectorOfArray(matrix_states))) == Float32[1 3; 1 3; 1 3; 1 3; 2 4]

# Lazy Broadcasted mapreduce must stay on the GPU without scalar indexing
va1 = VectorOfArray([CuArray(Float32[1, 2]), CuArray(Float32[3, 4])])
va2 = VectorOfArray([CuArray(Float32[5, 6]), CuArray(Float32[7, 8])])
bc_va = Broadcast.instantiate(Broadcast.broadcasted(+, va1, va2))
@test maximum(bc_va; init = 0.0f0) == 12.0f0
@test sum(bc_va; init = 0.0f0) == 36.0f0


@testset "mixed-rank broadcasts use backend-native operands" begin
    high_cpu = cat(
        reshape(Float32[1, 2, 3, 4], 2, 2),
        reshape(Float32[5, 6, 7, 8], 2, 2),
        reshape(Float32[9, 10, 11, 12], 2, 2); dims = 3,
    )
    low_cpu = Float32[10 30; 20 40]
    expected = high_cpu .+ low_cpu
    vm = VectorOfArray([cu(high_cpu[:, :, i]) for i in axes(high_cpu, 3)])
    lower = VectorOfArray([cu(low_cpu[:, i]) for i in axes(low_cpu, 2)])
    bc = Broadcast.instantiate(Broadcast.broadcasted(+, vm, lower))

    @test sum(bc) == sum(expected)

    copied = copy(bc)
    @test copied isa VectorOfArray
    @test all(u -> u isa CuArray, copied.u)
    @test cat(Array.(copied.u)...; dims = 3) == expected

    dest = VectorOfArray([CUDA.zeros(Float32, 2, 2) for _ in 1:3])
    copyto!(dest, bc)
    @test cat(Array.(dest.u)...; dims = 3) == expected
end
