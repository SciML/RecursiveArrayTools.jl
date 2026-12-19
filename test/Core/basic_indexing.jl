using RecursiveArrayTools, Test
using RecursiveArrayToolsShorthandConstructors

# Counts calls to `size` on its wrapped vector, used to check that an inner
# array is not scanned once per column of an `AbstractVectorOfArray`.
const counter = Ref(0)
struct CountingVec{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(c::CountingVec) = (counter[] += 1; size(c.data))
Base.getindex(c::CountingVec, i::Int) = c.data[i]
Base.IndexStyle(::Type{<:CountingVec}) = IndexLinear()

struct CountingMatrix <: AbstractMatrix{Int}
    data::Matrix{Int}
end
Base.size(c::CountingMatrix) = (counter[] += 1; size(c.data))
Base.getindex(c::CountingMatrix, i::Int, j::Int) = c.data[i, j]

# A vector whose own indices do not start at 1, e.g. `OffsetVec(v, -1)` has
# axes `0:length(v)-1`, like `OffsetArrays.OffsetArray(v, 0:length(v)-1)`.
struct OffsetVec{T} <: AbstractVector{T}
    data::Vector{T}
    offset::Int
end
Base.axes(o::OffsetVec) = (o.offset .+ (1:length(o.data)),)
Base.size(o::OffsetVec) = size(o.data)
Base.getindex(o::OffsetVec, i::Int) = o.data[i - o.offset]
Base.IndexStyle(::Type{<:OffsetVec}) = IndexLinear()

struct Coefficients <: Number
    values::NTuple{2, Int}
end
Base.size(::Coefficients) = (2,)
Base.length(::Coefficients) = 2
Base.axes(::Coefficients) = (Base.OneTo(2),)
Base.IteratorSize(::Type{Coefficients}) = Base.IteratorSize(Vector{Int})
Base.eltype(::Type{Coefficients}) = Int
Base.iterate(x::Coefficients, state...) = iterate(x.values, state...)

struct Wrapped <: Number
    value::Int
end
Base.getindex(w::Wrapped) = Wrapped(abs(w.value))
Base.iterate(w::Wrapped) = (w[], nothing)
Base.iterate(::Wrapped, ::Nothing) = nothing

# Example Problem
recs = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
testa = cat(recs..., dims = 2)
testva = VectorOfArray(recs)
@test maximum(testva) == maximum(maximum.(recs))

testva = VA[[1, 2, 3], [4, 5, 6], [7, 8, 9]]
@test maximum(testva) == maximum(maximum.(recs))

# broadcast with array
X = rand(3, 3)
mulX = sqrt.(abs.(testva .* X))
ref = sqrt.(abs.(Array(testva) .* X))
@test mulX == ref
fill!(mulX, 0)
mulX .= sqrt.(abs.(testva .* X))
@test mulX == ref

@test Array(testva) == [
    1 4 7
    2 5 8
    3 6 9
]

@test testa[1:2, 1:2] == [1 4; 2 5]
@test testva[1:2, 1:2] == [1 4; 2 5]
@test testa[1:2, 1:2] == [1 4; 2 5]

t = [1, 2, 3]
diffeq = DiffEqArray(recs, t)
@test Array(diffeq) == [
    1 4 7
    2 5 8
    3 6 9
]
@test diffeq[1:2, 1:2] == [1 4; 2 5]

# # ndims == 2
t = 1:10
recs = [rand(8) for i in 1:10]
testa = cat(recs..., dims = 2)
testva = VectorOfArray(recs)

# Array functions
@test size(testva) == (8, 10)
@test axes(testva) == Base.OneTo.((8, 10))
@test ndims(testva) == 2
@test eltype(testva) == eltype(eltype(recs))
testvasim = similar(testva)
@test size(testvasim) == size(testva)
@test eltype(testvasim) == eltype(testva)
testvasim = similar(testva, Float32)
@test size(testvasim) == size(testva)
@test eltype(testvasim) == Float32
testvb = deepcopy(testva)
@test testva == testvb
@test testva.u == recs

# Math operations
@test Array(testva + testvb) == Array(testva) + Array(testvb)
@test Array(2testva) == 2 .* Array(testva)
@test Array(testva / 2) == Array(testva) ./ 2

# ## Linear indexing (now matches AbstractArray behavior)
@test testva[1] == testa[1]  # first element, column-major
@test testva[end] == testa[end]  # last element
@test testva[begin] == testa[begin]  # first element
@test testva[:, 1] == recs[1]
@test testva.u == recs
@test testva[:, 2:end] == VectorOfArray([recs[i] for i in 2:length(recs)])

diffeq = DiffEqArray(recs, t)
@test diffeq[1] == testa[1]  # linear indexing now matches AbstractArray
@test diffeq[:, 1] == testa[:, 1]
@test diffeq.u == recs
@test diffeq[:, end] == testa[:, end]
@test diffeq[:, 2:end] == DiffEqArray([recs[i] for i in 2:length(recs)], t[2:end])
@test diffeq[:, 2:end].t == t[2:end]
@test diffeq[:, (end - 1):end] == DiffEqArray([recs[i] for i in (length(recs) - 1):length(recs)], t[(length(t) - 1):length(t)])
@test diffeq[:, (end - 1):end].t == t[(length(t) - 1):length(t)]
@test diffeq[:, (end - 5):8] == DiffEqArray([recs[i] for i in (length(t) - 5):8], t[(length(t) - 5):8])
@test diffeq[:, (end - 5):8].t == t[(length(t) - 5):8]

# ## (Int, Int)
@test testa[5, 4] == testva[5, 4]
@test testa[5, 4] == diffeq[5, 4]

# ## (Int, Range) or (Range, Int)
@test testa[1, 2:3] == testva[1, 2:3]
@test testa[5:end, 1] == testva[5:end, 1]
@test testa[:, 1] == testva[:, 1]
@test testa[3, :] == testva[3, :]

@test testa[1, 2:3] == diffeq[1, 2:3]
@test testa[5:end, 1] == diffeq[5:end, 1]
@test testa[:, 1] == diffeq[:, 1]
@test testa[3, :] == diffeq[3, :]

# ## (Range, Range)
@test testa[5:end, 1:2] == testva[5:end, 1:2]
@test testa[5:end, 1:2] == diffeq[5:end, 1:2]

# # ndims == 3
t = 1:15
recs = recs = [rand(10, 8) for i in 1:15]
testa = cat(recs..., dims = 3)
testva = VectorOfArray(recs)
diffeq = DiffEqArray(recs, t)

# ## (Int, Int, Int)
@test testa[1, 7, 14] == testva[1, 7, 14]
@test testa[1, 7, 14] == diffeq[1, 7, 14]

# ## (Int, Int, Range)
@test testa[2, 3, 1:2] == testva[2, 3, 1:2]
@test testa[2, 3, 1:2] == diffeq[2, 3, 1:2]

# ## (Int, Range, Int)
@test testa[2, 3:4, 1] == testva[2, 3:4, 1]
@test testa[2, 3:4, 1] == diffeq[2, 3:4, 1]

# ## (Int, Range, Range)
@test testa[2, 3:4, 1:2] == testva[2, 3:4, 1:2]
@test testa[2, 3:4, 1:2] == diffeq[2, 3:4, 1:2]

# ## (Range, Int, Range)
@test testa[2:3, 1, 1:2] == testva[2:3, 1, 1:2]
@test testa[2:3, 1, 1:2] == diffeq[2:3, 1, 1:2]

# ## (Range, Range, Int)
@test testa[1:2, 2:3, 1] == testva[1:2, 2:3, 1]
@test testa[1:2, 2:3, 1] == diffeq[1:2, 2:3, 1]

# ## (Range, Range, Range)
@test testa[2:3, 2:3, 1:2] == testva[2:3, 2:3, 1:2]
@test testa[2:3, 2:3, 1:2] == diffeq[2:3, 2:3, 1:2]

# ## Make sure that 1:1 like ranges are not collapsed
@test testa[1:1, 2:3, 1:2] == testva[1:1, 2:3, 1:2]
@test testa[1:1, 2:3, 1:2] == diffeq[1:1, 2:3, 1:2]

# ## Test ragged arrays with zero-padded rectangular interpretation
t = 1:3
recs = [[1, 2, 3], [3, 5, 6, 7], [8, 9, 10, 11]]
testva = VectorOfArray(recs)
diffeq = DiffEqArray(recs, t)

# size uses maximum inner length
@test size(testva) == (4, 3)
# [:, 1] is zero-padded to length 4
@test testva[:, 1] == [1, 2, 3, 0]
@test testva[1:2, 1:2] == [1 3; 2 5]
@test diffeq[:, 1] == [1, 2, 3, 0]
@test diffeq[1:2, 1:2] == [1 3; 2 5]

# Test views of heterogeneous arrays - now use rectangular size with zero padding
f = VA[[1.0], [2.0, 3.0]]
# size(f) = (2, 2), view(:, 1) has length 2
@test size(f) == (2, 2)
@test f[:, 1] == [1.0, 0.0]  # zero-padded
@test f[:, 2] == [2.0, 3.0]

f2 = VA[[1.0, 2.0], [3.0]]
@test size(f2) == (2, 2)
@test f2[:, 1] == [1.0, 2.0]
@test f2[:, 2] == [3.0, 0.0]  # zero-padded

# Test `end` with ragged arrays - now `end` in dim 1 = max size across all inner arrays
ragged = VA[[1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0, 9.0]]
# size(ragged) = (4, 3) since max inner length is 4
@test size(ragged) == (4, 3)
# end in dim 1 = 4 (max size), so ragged[end, 1] = ragged[4, 1] = 0.0 (ragged zero)
@test ragged[end, 1] == 0.0
@test ragged[end, 2] == 0.0
@test ragged[end, 3] == 9.0
@test ragged[2, 1] == 2.0
@test ragged[3, 2] == 5.0
@test ragged[4, 3] == 9.0
# ragged[:, 1] now returns all 4 elements (with zero padding)
@test ragged[:, 1] == [1.0, 2.0, 0.0, 0.0]
@test ragged[:, 2] == [3.0, 4.0, 5.0, 0.0]
@test ragged[:, 3] == [6.0, 7.0, 8.0, 9.0]
@test ragged[:, end] == [6.0, 7.0, 8.0, 9.0]
# Array conversion with zero-padding
@test Array(ragged) == [1.0 3.0 6.0; 2.0 4.0 7.0; 0.0 5.0 8.0; 0.0 0.0 9.0]

ragged2 = VA[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0], [7.0, 8.0, 9.0]]
# size(ragged2) = (4, 3) since max inner length is 4
@test size(ragged2) == (4, 3)
@test ragged2[end, 1] == 4.0  # ragged2[4, 1] = 4.0
@test ragged2[end, 2] == 0.0  # ragged2[4, 2] = 0.0 (ragged zero)
@test ragged2[end, 3] == 0.0  # ragged2[4, 3] = 0.0 (ragged zero)
@test ragged2[:, 1] == [1.0, 2.0, 3.0, 4.0]
@test ragged2[:, 2] == [5.0, 6.0, 0.0, 0.0]
@test ragged2[:, 3] == [7.0, 8.0, 9.0, 0.0]
@test ragged2[:, end] == [7.0, 8.0, 9.0, 0.0]

# lastindex now returns plain integers since size uses max sizes
ragged_idx = lastindex(ragged, 1)
@test ragged_idx isa Int
@test ragged_idx == 4  # max inner array length

# Broadcasting of heterogeneous arrays (issue #454)
u = VA[[1.0], [2.0, 3.0]]
# Now size is (2, 2), views use rectangular size
# Assignment into actual storage
u.u[2] .= [10.0, 11.0]
@test u.u[2] == [10.0, 11.0]

# Test DiffEqArray with 2D inner arrays (matrices) - uniform sizes
t = 1:2
recs_2d = [rand(2, 3), rand(2, 3)]
diffeq_2d = DiffEqArray(recs_2d, t)
@test diffeq_2d[:, :, 1] == recs_2d[1]
@test diffeq_2d[:, :, 2] == recs_2d[2]

# Test DiffEqArray with 3D inner arrays (tensors) - uniform sizes
recs_3d = [rand(2, 3, 4), rand(2, 3, 4)]
diffeq_3d = DiffEqArray(recs_3d, t)
@test diffeq_3d[:, :, :, 1] == recs_3d[1]
@test diffeq_3d[:, :, :, 2] == recs_3d[2]

# 2D inner arrays (matrices) with ragged second dimension
u = VectorOfArray([zeros(1, n) for n in (2, 3)])
# size(u) = (1, 3, 2) since max columns = 3
@test size(u) == (1, 3, 2)
# Direct storage manipulation for ragged inner arrays
u.u[2] .= [1.0 2.0 3.0]
@test u.u[2] == [1.0 2.0 3.0]
u.u[2] .= [7.0 2.0 9.0]
@test u.u[2] == [7.0 2.0 9.0]
# test scalar indexing with end (end in dim 2 = 3, end in dim 3 = 2)
@test u[1, 1, end] == u.u[end][1, 1]

# 3D inner arrays (tensors) with ragged third dimension
u = VectorOfArray([zeros(2, 1, n) for n in (2, 3)])
# size(u) = (2, 1, 3, 2) since max in dim 3 = 3
@test size(u) == (2, 1, 3, 2)
# Direct manipulation of storage
u.u[2][2, 1, :] .= [7.0, 8.0, 9.0]
@test vec(u.u[2][2, 1, :]) == [7.0, 8.0, 9.0]
u.u[2][1, 1, 1] = 1.0
u.u[2][2, 1, 1] = 2.0
u.u[2][1, 1, 3] = 3.0
u.u[2][2, 1, 3] = 4.0
@test u.u[2][1, 1, 1] == 1.0
@test u.u[2][2, 1, 1] == 2.0
@test u.u[2][1, 1, 3] == 3.0
@test u.u[2][2, 1, 3] == 4.0

# Test that views can be modified (non-ragged)
f3 = VA[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
v = view(f3, :, 2)
@test length(v) == 3
v[1] = 10.0
@test f3[1, 2] == 10.0
@test f3.u[2][1] == 10.0

t = 1:5
recs = [rand(2, 2) for i in 1:5]
testva = VectorOfArray(recs)
diffeq = DiffEqArray(recs, t)

@test Array(testva) isa Array{Float64, 3}
@test Array(diffeq) isa Array{Float64, 3}

v = VectorOfArray([zeros(20), zeros(10, 10), zeros(3, 3, 3)])
v[CartesianIndex((2, 3, 2, 3))] = 1
@test v[CartesianIndex((2, 3, 2, 3))] == 1
@test v.u[3][2, 3, 2] == 1

v = DiffEqArray([zeros(20), zeros(10, 10), zeros(3, 3, 3)], 1:3)
v[CartesianIndex((2, 3, 2, 3))] = 1
@test v[CartesianIndex((2, 3, 2, 3))] == 1
@test v.u[3][2, 3, 2] == 1

v = VectorOfArray([rand(20), rand(10, 10), rand(3, 3, 3)])
w = v .* v
@test w isa VectorOfArray
@test w[:, 1] isa Vector
@test w[:, 1] == v[:, 1] .* v[:, 1]
@test w[:, 2] == v[:, 2] .* v[:, 2]
@test w[:, 3] == v[:, 3] .* v[:, 3]
x = copy(v)
x .= v .* v
@test x.u == w.u
w = v .+ 1
@test w isa VectorOfArray
@test w.u == map(x -> x .+ 1, v.u)

v = DiffEqArray([rand(20), rand(10, 10), rand(3, 3, 3)], 1:3)
w = v .* v
@test_broken w isa DiffEqArray # FIXME
@test w[:, 1] isa Vector
@test w[:, 1] == v[:, 1] .* v[:, 1]
@test w[:, 2] == v[:, 2] .* v[:, 2]
@test w[:, 3] == v[:, 3] .* v[:, 3]
x = copy(v)
x .= v .* v
@test x.u == w.u
w = v .+ 1
@test_broken w isa DiffEqArray # FIXME
@test w.u == map(x -> x .+ 1, v.u)

# setindex!
testva = VectorOfArray([i * ones(3, 3) for i in 1:5])
testva[:, 2] = 7ones(3, 3)
@test testva[:, 2] == 7ones(3, 3)
testva[:, :] = [2i * ones(3, 3) for i in 1:5]
for i in 1:5
    @test testva[:, i] == 2i * ones(3, 3)
end
testva[:, 1:2:5] = [5i * ones(3, 3) for i in 1:2:5]
for i in 1:2:5
    @test testva[:, i] == 5i * ones(3, 3)
end
testva[CartesianIndex(3, 3, 5)] = 64.0
@test testva[:, 5][3, 3] == 64.0
@test_throws ArgumentError testva[2, 1:2, :] = 108.0
testva[2, 1:2, :] .= 108.0
for i in 1:5
    @test all(testva[:, i][2, 1:2] .== 108.0)
end
testva[:, 3, :] = [3i / 7j for i in 1:3, j in 1:5]
for j in 1:5
    for i in 1:3
        @test testva[i, 3, j] == 3i / 7j
    end
end

# edges cases
x = [1, 2, 3, 4, 5, 6, 7, 8, 9]
testva = DiffEqArray(x, x)
testvb = DiffEqArray(x, x)
mulX = sqrt.(abs.(testva .* testvb))
ref = sqrt.(abs.(x .* x))
@test mulX == ref
fill!(mulX, 0)
mulX .= sqrt.(abs.(testva .* testvb))
@test mulX == ref

# https://github.com/SciML/RecursiveArrayTools.jl/issues/49
a = AP[1:5, 1:6]
a[1:8]
a[[1, 3, 8]]

####################################################################
# test when VectorOfArray is constructed from a linearly indexed
# multidimensional array of arrays
####################################################################

u_matrix = VectorOfArray([[1, 2] for i in 1:2, j in 1:3])
u_vector = VectorOfArray([[1, 2] for i in 1:6])

# test broadcasting
function foo!(u)
    @. u += 2 * u * abs(u)
    return u
end
foo!(u_matrix)
foo!(u_vector)
@test all(u_matrix .== [3, 10])
@test all(vec(u_matrix) .≈ vec(u_vector))

# test that, for VectorOfArray with multi-dimensional parent arrays,
# broadcast and `similar` preserve the structure of the parent array
@test typeof(parent(similar(u_matrix))) == typeof(parent(u_matrix))
@test typeof(parent((x -> x).(u_matrix))) == typeof(parent(u_matrix))

# test efficiency
num_allocs = @allocations foo!(u_matrix)
@test num_allocs == 0

# issue 354
@test VectorOfArray(ones(1))[:] == ones(1)

# check VectorOfArray indexing for a StructArray of mutable structs
using StructArrays
using StaticArrays: MVector, SVector
x = VectorOfArray(StructArray{MVector{1, Float64}}(ntuple(_ -> [1.0, 2.0], 1)))
y = 2 * x

# check mutable VectorOfArray assignment and broadcast
x[1, 1] = 10
@test x[1, 1] == 10
@. x = y
@test all(all.(y .== x))

# check immutable VectorOfArray broadcast
x = VectorOfArray(StructArray{SVector{1, Float64}}(ntuple(_ -> [1.0, 2.0], 1)))
y = 2 * x
@. x = y
@test all(all.(y .== x))

@testset "A[i, cols] with scalar prefix indices" begin
    same(x, y) = typeof(x) == typeof(y) && x == y

    n = 1000
    A = VectorOfArray([rand(5) for _ in 1:n])
    get_row(A, i) = A[i, :]
    get_row(A, 2) # compile before measuring
    @test (@allocated get_row(A, 2)) < 10_000 # n Float64s alone is 8000 bytes
    @test A[2, :] == [A.u[j][2] for j in 1:n]
    @test A[1, 1:10] == [A.u[j][1] for j in 1:10]

    t = collect(range(0, 1, length = n))
    D = DiffEqArray([rand(5) for _ in 1:n], t)
    get_row(D, 2)
    @test (@allocated get_row(D, 2)) < 10_000
    @test D[2, :] == [D.u[j][2] for j in 1:n]
    @test D[1, 1:10] == [D.u[j][1] for j in 1:10]

    get_short_row(A) = A[2, 1:10]
    for X in (A, D)
        get_short_row(X)
        @test (@allocated get_short_row(X)) < 200 # 10 Float64s and the array itself
    end

    for X in (A, D), cols in (1:0, Int[], falses(n))
        @test same(X[2, cols], Float64[])
        @test_throws BoundsError X[0, cols]
        @test_throws BoundsError X[6, cols]
    end
    @test same(A[Int[]], Float64[])

    R = VectorOfArray([[1.0, 2.0], [3.0], [4.0, 5.0, 6.0]])
    @test same(R[2, :], [2.0, 0.0, 5.0])
    @test_throws BoundsError R[4, :]
    @test R[1, 1:3] == [1.0, 3.0, 4.0]
    @test R[1, 1] == 1.0
    @test R[3, 2] == 0.0
    @test same(R[3, 1:0], Float64[])
    @test_throws BoundsError R[4, 1:0]

    B = VectorOfArray([rand(3, 4) for _ in 1:5])
    @test same(B[1, 2, 1:0], Float64[])
    @test same(B[12, 1:0], Float64[]) # linear index into the 3×4 inner arrays
    @test_throws BoundsError B[13, 1:0]
    @test_throws BoundsError B[4, 1, 1:0]
    @test_throws BoundsError B[1, 5, 1:0]
    @test B[1, :, 2:3] == stack([B.u[c][1, :] for c in 2:3])
    @test B[:, 2, 2:3] == stack([B.u[c][:, 2] for c in 2:3])

    M = VectorOfArray(reshape([[1.0, 2.0] .+ 10j for j in 1:4], 2, 2))
    @test same(M[2, :], [12.0, 22.0, 32.0, 42.0])
    @test same(M[2, 2:3], [22.0, 32.0])
    M3 = VectorOfArray(reshape([[1.0 2.0; 3.0 4.0] .+ 10j for j in 1:8], 2, 2, 2))
    @test same(M3[1, 2, :], [10j + 2.0 for j in 1:8])

    # Array-valued and abstract element types are still stacked and promoted.
    S = [[SVector(1.0, 2, 3) .+ j, SVector(4.0, 5, 6) .+ j] for j in 1:3]
    for X in (
            VectorOfArray(S), DiffEqArray(S, [0.0, 1, 2]),
            VectorOfArray([[[1.0, 2], [3.0, 4]] for _ in 1:3]),
            VectorOfArray([Real[1, 2.0], Real[3.0, 4]]),
        )
        @test same(X[2, :], stack(getindex.(X.u, 2)))
        @test same(X[2, 1:2], stack(getindex.(X.u[1:2], 2)))
    end
end

@testset "Scalar-row indexing preserves selector and storage result types" begin
    states = [[11, 12], [21, 22], [31, 32], [41, 42]]
    times = 1:4
    for X in (VectorOfArray(states), DiffEqArray(states, times))
        row = X[2, fill(2)]
        @test row isa Vector{Int}
        @test row == [22]

        row = X[2, SVector(4, 1, 4)]
        @test row isa MVector{3, Int}
        @test row == [42, 12, 42]
    end

    static_states = SVector{4}(states)
    for X in (VectorOfArray(static_states), DiffEqArray(static_states, times))
        row = X[2, :]
        @test row isa MVector{4, Int}
        @test row == [12, 22, 32, 42]
    end
end

@testset "Scalar-row indexing with integer-valued ranges" begin
    states = [[11, 12], [21, 22], [31, 32], [41, 42]]
    for X in (VectorOfArray(states), DiffEqArray(states, 1:4))
        for cols in (LinRange{Int}(1, 4, 4), Base.StepRangeLen{Int}(1.0, 1.0, 4), Base.StepRangeLen(1, 1, 4))
            @test X[2, cols]::Vector{Int} == [12, 22, 32, 42]
        end
        for cols in (
                Base.StepRangeLen{Int}(1, UInt(2), 2),
                StepRange{Int, UInt}(1, UInt(2), 3),
                StepRange{Int, Rational{Int}}(1, 2 // 1, 3),
            )
            @test X[2, cols]::Vector{Int} == [12, 32]
        end
    end
end

@testset "Preserve evaluated column indices" begin
    states = [[j, -j] for j in 1:2100]
    cols = Base.StepRangeLen{Int}(Float16(2048), 1, 5)
    expected = [2048, 2048, 2050, 2052, 2052]
    for A in (VectorOfArray(states), DiffEqArray(states, 1:2100))
        @test A[1, cols] == expected
        @test A[1, collect(cols)] == expected
    end
end

@testset "Scalar-row indexing stacks shaped numeric elements" begin
    states = [[Coefficients((1, 2))], [Coefficients((3, 4))]]
    for X in (VectorOfArray(states), DiffEqArray(states, 1:2))
        row = X[1, :]
        @test row isa Matrix{Int}
        @test row == [1 3; 2 4]
    end
end

@testset "Scalar-row indexing preserves custom numeric iteration" begin
    states = [[Wrapped(-6)], [Wrapped(3)]]
    for a in (VectorOfArray(states), DiffEqArray(states, 1:2))
        @test map(w -> w.value, a[1, :]) == [6, 3]
    end
end

@testset "Scalar-row indexing stacks nested time slices" begin
    series(v) = DiffEqArray([[[v, v + 1]], [[v + 2, v + 3]]], 1:2)
    states = [series(1)[:, 1:2], series(5)[:, 1:2]]
    for a in (VectorOfArray(states), DiffEqArray(states, 1:2)), cols in (:, 1:2)
        row = a[1, 1, cols]
        @test row isa Matrix{Int} && row == [1 5; 2 6]
    end
end

@testset "getindex O(1) fast path keeps BoundsError/ragged semantics" begin
    # count `size` calls on the inner arrays to check the fast path is O(1)
    # without relying on timing
    counter[] = 0
    n = 1000
    A = VectorOfArray([CountingVec(rand(2)) for _ in 1:n])
    @test A[2, 7] == A.u[7][2]
    @test counter[] == 1 # exactly the selected column's own size, not one per inner array

    # ragged: zero-padding inside the max size is unchanged
    R = VA[[1.0, 2.0], [3.0], [4.0, 5.0, 6.0]]
    @test R[1, 1] == 1.0
    @test R[2, 1] == 2.0
    @test R[3, 2] == 0.0 # inner array 2 (length 1) padded with zero at row 3
    @test R[1, 3] == 4.0

    # truly out-of-range indices still throw, on both dimensions
    @test_throws BoundsError R[4, 1] # row 4 exceeds the global max size (3)
    @test_throws BoundsError R[1, 4] # column 4 exceeds the number of inner arrays
    @test_throws BoundsError R[0, 1]
    @test_throws BoundsError R[1, 0]
end

@testset "getindex fast path rejects a non-1-based inner axis (OffsetArray)" begin
    # minimal non-1-based AbstractVector, avoiding an OffsetArrays dependency
    O0 = VA[OffsetVec([1.0, 2.0, 3.0], -1), OffsetVec([4.0, 5.0, 6.0], -1)] # axes 0:2
    O2 = VA[OffsetVec([1.0, 2.0, 3.0], 1), OffsetVec([4.0, 5.0, 6.0], 1)] # axes 2:4
    @test_throws BoundsError O0[0, 1]
    @test_throws BoundsError O2[4, 1]
end

@testset "getindex fast path rejects a non-1-based VA.u container" begin
    # VectorOfArray(::AbstractVector{VT}) stores a non-1-based container (like
    # OffsetVec) as-is; this is the same column-index mistake as the inner-axis
    # case above, one level up.
    cols = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]
    C0 = VectorOfArray(OffsetVec(cols, -1)) # axes 0:3
    C2 = VectorOfArray(OffsetVec(cols, 1)) # axes 2:5

    @test_throws BoundsError C0[1, 0]
    @test_throws BoundsError C0[2, 0]
    @test_throws BoundsError C0[CartesianIndex(1, 0)]
    @test_throws BoundsError C2[1, 5]
    @test_throws BoundsError C2[2, 5]

    # a column inside both `1:length(u)` and `u`'s own axes still returns the
    # stored value
    @test C0[1, 1] == 3.0
    @test C0[1, 3] == 7.0
    @test C2[1, 2] == 1.0
    @test C2[1, 4] == 5.0

    # a column inside `1:length(u)` but outside `u`'s own axes still throws,
    # matching master (indexing `u` itself fails natively there)
    @test_throws BoundsError C0[1, 4]
    @test_throws BoundsError C2[1, 1]
    @test_throws BoundsError C2[1, 6]
end

@testset "Ragged row, range, and stack padding" begin
    u = [[11, 12], [21], [31, 32, 33]]
    dense = [11 21 31; 12 0 32; 0 0 33]
    for A in (VectorOfArray(u), DiffEqArray(u, 1:3))
        @test A[2, 2] == 0
        @test A[2, :] == [12, 0, 32]
        @test A[2, 1:3] == [12, 0, 32]
        @test A[1:3, 2] == [21, 0, 0]
        @test A[3:-1:1, 2:-1:1] == [0 0; 0 12; 21 11]
        @test stack(A) == dense
        @test stack(A; dims = 1) == permutedims(dense)
        @test stack(A; dims = 2) == dense
        @test_throws BoundsError A[4, :]
        @test_throws BoundsError A[2, 1:4]
        @test_throws BoundsError A[1:4, 2]
    end

    A = VectorOfArray([[11, 12], Int[], [31]])
    @test A[2, :] == [12, 0, 0]
    @test A[1:2, 2] == [0, 0]
    @test A[:, :] == [11 0 31; 12 0 0]

    states = [[11 13; 12 14], reshape([21, 22, 23], 3, 1)]
    for A in (VectorOfArray(states), DiffEqArray(states, 1:2))
        @test A[2, 2, :] == [14, 0]
        @test A[1:2, 1:2, 2] == [21 0; 22 0]
    end
    A = VectorOfArray(states)
    padded = cat([11 13; 12 14; 0 0], [21 0; 22 0; 23 0]; dims = 3)
    @test A[:, :, 1:2] == padded
    @test stack(A) == padded

    A = VectorOfArray(reshape([[11, 12], [21], [31, 32, 33], [41]], 2, 2))
    padded = stack(reshape([[11, 12, 0], [21, 0, 0], [31, 32, 33], [41, 0, 0]], 2, 2))
    @test size(padded) == (3, 2, 2)
    @test stack(A) == padded
    @test stack(A; dims = 1) == [11 12 0; 21 0 0; 31 32 33; 41 0 0]
    @test stack(A; dims = 2) == [11 21 31 41; 12 0 32 0; 0 0 33 0]
end

@testset "Padded rows preserve scalar elements" begin
    u = [[SVector(11, 12), SVector(13, 14)], [SVector(21, 22)], [SVector(31, 32), SVector(33, 34)]]
    expected = [SVector(13, 14), SVector(0, 0), SVector(33, 34)]
    for A in (VectorOfArray(u), DiffEqArray(u, 1:3)), cols in (:, 1:3)
        row = A[2, cols]
        @test row == expected
        @test ndims(row) == 1
        @test eltype(row) === SVector{2, Int}
    end

    T = Union{Missing, Float64}
    v = [T[1.0, missing], T[3.0], T[4.0, 5.0]]
    for A in (VectorOfArray(v), DiffEqArray(v, 1:3)), cols in (:, 1:3)
        @test isequal(A[2, cols], T[missing, 0.0, 5.0])
    end
end

@testset "Empty state ranges preserve typed slice dimensions and bounds" begin
    u = [[11, 12], [21], [31, 32, 33]]
    for A in (VectorOfArray(u), DiffEqArray(u, 1:3))
        @test A[2, 1:0] isa Vector{Int}
        @test isempty(A[2, 1:0])
        @test A[1:3, 1:0] isa Matrix{Int}
        @test size(A[1:3, 1:0]) == (3, 0)
        @test_throws BoundsError A[4, 1:0]
    end

    states = [[11 13; 12 14], reshape([21, 22, 23], 3, 1)]
    for A in (VectorOfArray(states), DiffEqArray(states, 1:2))
        @test size(A[2, 1:2, 1:0]) == (2, 0)
        @test size(A[1:3, 1, 1:0]) == (3, 0)
        @test size(A[1:3, 1:2, 1:0]) == (3, 2, 0)
    end
end

@testset "Stored slices use the selected states" begin
    for n in (100, 100_000)
        u = fill(CountingMatrix([4 6; 5 7]), n)
        V = VectorOfArray(u)
        D = DiffEqArray(u, 1:n)
        counter[] = 0
        @test V[:, :, 50:59] == repeat([4 6; 5 7]; outer = (1, 1, 10))
        @test counter[] <= 100
        counter[] = 0
        @test D[:, 1, 50:59] == repeat([4, 5], 1, 10)
        @test counter[] <= 100
    end

    strings = [reshape(["a", "b"], 2, 1), reshape(["c", "d", "e"], 3, 1)]
    @test VectorOfArray(strings)[:, :, 1:1] == reshape(["a", "b"], 2, 1, 1)
    @test VectorOfArray(strings)[:, :, 1] == reshape(["a", "b"], 2, 1)
    for A in (VectorOfArray(strings), DiffEqArray(strings, 1:2))
        @test A[:, 1, 1:1] == reshape(["a", "b"], 2, 1)
    end
    u = [[11, 12], [21, 22, 23]]
    for A in (VectorOfArray(u), DiffEqArray(u, 1:2))
        @test A[[true, false], 1:1] == reshape([11], 1, 1)
    end
    A = VectorOfArray(reshape([[i, i + 10] for i in 1:6], 2, 3))
    @test A[2, Bool[true false true; false true false]] == [11, 14, 15]
end

@testset "Stored slices of nested trajectories do not scan saved history" begin
    for n in (100, 100_000)
        u = [VectorOfArray([CountingVec([10k + i, 10k + i + 1]) for i in 1:n]) for k in 1:2]
        for A in (VectorOfArray(u), DiffEqArray(u, 1:2))
            @test A[2, 3, 1:2] == [14, 24]
            @test A[1:2, 3, 1] == [13, 14]
            counter[] = 0
            A[2, 3, 1:2]
            @test counter[] <= 4
            counter[] = 0
            A[1:2, 3, 1]
            @test counter[] <= 4
            for (I, expected) in (
                    ((2, 3:4, 1), [14, 15]),
                    ((2, 4:-1:3, 1), [15, 14]),
                    ((2, 3:4, 1:2), [14 24; 15 25]),
                )
                counter[] = 0
                @test A[I...] == expected
                @test counter[] <= 8
            end
        end
        for A in (VectorOfArray([VectorOfArray(u)]), DiffEqArray([DiffEqArray(u, 1:2)], 1:1))
            counter[] = 0
            @test A[1:2, 3, 1, 1] == [13, 14]
            @test counter[] <= 8
            counter[] = 0
            @test A[2, 3:4, 2, 1] == [24, 25]
            @test counter[] <= 8
        end
    end
    u = [VectorOfArray([[1, 2], [3]]), VectorOfArray([[4, 5, 6]])]
    for A in (VectorOfArray(u), DiffEqArray(u, 1:2))
        @test A[2, 1:2, 1] == [2, 0]
        @test A[3, 1:2, 1] == [0, 0]
        @test A[1:3, 1, 2] == [4, 5, 6]
        @test_throws BoundsError A[4, 1:2, 1]
        @test_throws BoundsError A[1, 2:3, 1]
    end
end

@testset "Tuple-backed states keep their indexing fallback" begin
    B = VectorOfArray([(11, 12), (21, 22)], (2, 2))
    @test B[2, :] == [12, 22]
    @test B[2, 1:2] == [12, 22]
    @test B[1:2, 1] == (11, 12)
    @test B[1:2, 1:2] == [11 21; 12 22]
end
