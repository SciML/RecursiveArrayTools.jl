using RecursiveArrayTools, ArrayInterface, Test

@testset "NamedArrayPartition tests" begin
    x = NamedArrayPartition(a = ones(10), b = rand(20))
    @test typeof(@. sin(x * x^2 / x - 1)) <: NamedArrayPartition
    @test typeof(x .^ 2) <: NamedArrayPartition
    @test typeof(similar(x)) <: NamedArrayPartition
    @test typeof(similar(x, Int)) <: NamedArrayPartition
    @test x.a ≈ ones(10)
    @test typeof(x .+ x[1:end]) <: Vector # x[1:end] is a plain Vector (type-stable slicing)
    @test all(x .== x[1:end])
    @test ArrayInterface.zeromatrix(x) isa Matrix
    @test size(ArrayInterface.zeromatrix(x)) == (30, 30)
    y = copy(x)
    @test zero(x, (10, 20)) == zero(x) # test that ignoring dims works
    @test typeof(zero(x)) <: NamedArrayPartition
    @test (y .*= 2).a[1] ≈ 2 # test in-place bcast

    @test length(Array(x)) == 30
    @test typeof(Array(x)) <: Array
    @test propertynames(x) == (:a, :b)

    x = NamedArrayPartition(a = ones(1), b = 2 * ones(1))
    @test Base.summary(x) == string(typeof(x), " with arrays:")
    io = IOBuffer()
    Base.show(io, MIME"text/plain"(), x)
    @test String(take!(io)) == "(a = [1.0], b = [2.0])"

    using StructArrays
    using StaticArrays: SVector
    x = NamedArrayPartition(
        a = StructArray{SVector{2, Float64}}((ones(5), 2 * ones(5))),
        b = StructArray{SVector{2, Float64}}((3 * ones(2, 2), 4 * ones(2, 2)))
    )
    @test typeof(x.a) <: StructVector{<:SVector{2}}
    @test typeof(x.b) <: StructArray{<:SVector{2}, 2}
    @test typeof((x -> x[1]).(x)) <: NamedArrayPartition
    @test typeof(map(x -> x[1], x)) <: NamedArrayPartition
end

# Regression test for https://github.com/SciML/RecursiveArrayTools.jl/issues/583:
# indexing a NamedArrayPartition with a UnitRange / Vector{Int} smaller than the
# whole array used to throw a MethodError because the AbstractArray indexing
# path called `similar(::NAP, T, dims)`, which tried to wrap a plain Vector
# (returned by `similar(::ArrayPartition, T, dims)` for `dims != size(A)`) in
# NamedArrayPartition's inner constructor, which requires an ArrayPartition.
#
# The `_unsafe_getindex(::IndexStyle, ::NAP, I...)` shortcut bypasses `similar`
# entirely, allocating a plain Vector destination directly. Slicing therefore
# always returns a Vector and is type-stable.
@testset "NamedArrayPartition issue #583 indexing" begin
    x = NamedArrayPartition(a = ones(2), b = 2 * ones(3))

    # UnitRange / Vector{Int} indexing all return Vector and are type-stable
    @test x[1:2] == [1.0, 1.0]
    @test x[2:4] == [1.0, 2.0, 2.0]
    @test x[1:end] == [1.0, 1.0, 2.0, 2.0, 2.0]
    @test x[[1, 2]] == [1.0, 1.0]
    @test x[[1, 4]] == [1.0, 2.0]

    @test x[1:2] isa Vector{Float64}
    @test x[1:end] isa Vector{Float64}
    @test x[[1, 4]] isa Vector{Float64}

    # Inferred return types: Vector, not Union
    @test (@inferred x[1:2]) isa Vector{Float64}
    @test (@inferred x[1:length(x)]) isa Vector{Float64}
    @test (@inferred x[[1, 4]]) isa Vector{Float64}

    # `similar` with a non-matching dims falls back to the backing array;
    # with matching dims keeps the NamedArrayPartition wrapper.
    @test similar(x, Float64, (2,)) isa Vector{Float64}
    @test similar(x, (2,)) isa Vector{Float64}
    @test similar(x, Float64, size(x)) isa NamedArrayPartition
    @test similar(x, size(x)) isa NamedArrayPartition

    # Scalar indexing untouched and type-stable
    @test x[1] == 1.0
    @test x[3] == 2.0
    @test (@inferred x[1]) === 1.0
    x[1] = 99.0
    @test x[1] == 99.0
end

@testset "NamedArrayPartition similar with flat partitions" begin
    mutable struct SizeCountingVector <: AbstractVector{Float64}
        data::Vector{Float64}
        size_queries::Int
    end
    function Base.size(v::SizeCountingVector)
        v.size_queries += 1
        return size(v.data)
    end

    second = SizeCountingVector(zeros(3), 0)
    x = NamedArrayPartition(a = zeros(2), b = second)
    for dims in ((2,), (2, 3))
        second.size_queries = 0
        @test size(similar(x, dims)) == dims
        @test second.size_queries <= 1

        second.size_queries = 0
        @test size(similar(x, Int, dims)) == dims
        @test second.size_queries <= 1
    end

    x = NamedArrayPartition(a = zeros(2), b = zeros(3))
    @test (@inferred typeof(similar(x)) similar(x, (2,))) isa Vector{Float64}
    @test (@inferred typeof(similar(x, Int)) similar(x, Int, (2,))) isa Vector{Int}
end

@testset "NamedArrayPartition similar with nested partitions" begin
    x = NamedArrayPartition(a = ArrayPartition(zeros(2)), b = zeros(3))

    for (result, T) in (
            (similar(x, (2,)), Float64),
            (similar(x, 2), Float64),
            (similar(x, Int, (2,)), Int),
            (similar(x, Int, 2), Int),
        )
        @test result isa ArrayPartition{T}
        @test axes(result) == (Base.OneTo(2),)
        @test !hasproperty(result, :b)
    end

    for (result, T) in (
            (similar(x, (5,)), Float64),
            (similar(x, 5), Float64),
            (similar(x, Int, (5,)), Int),
            (similar(x, Int, 5), Int),
        )
        @test result isa NamedArrayPartition{T}
        @test axes(result) == (Base.OneTo(5),)
        @test propertynames(result) == (:a, :b)
        @test result.a isa ArrayPartition{T}
        @test axes(result.a) == axes(x.a)
        @test eltype(result.b) == T
        @test axes(result.b) == axes(x.b)
    end

    @test similar(x, (2, 3)) isa Matrix{Float64}
    @test axes(similar(x, Int, 2, 3)) == (Base.OneTo(2), Base.OneTo(3))
    @test similar(x, Int, 2, 3) isa Matrix{Int}
end

@testset "NamedArrayPartition broadcast instantiates partition Broadcasted" begin
    # Mirrors the same fix in ArrayPartition broadcast: copyto! unpacks each partition's
    # slice of the Broadcasted tree without recomputing its axes (unpack drops them), so
    # the partition's own copyto! must get an instantiated Broadcasted (axes !== nothing).
    mutable struct RATRecordingArray2{T} <: AbstractVector{T}
        data::Vector{T}
        instantiated::Bool
    end
    RATRecordingArray2(v::Vector) = RATRecordingArray2(v, false)
    Base.size(a::RATRecordingArray2) = size(a.data)
    Base.getindex(a::RATRecordingArray2, i::Int) = a.data[i]
    Base.setindex!(a::RATRecordingArray2, v, i::Int) = (a.data[i] = v)
    function Base.similar(a::RATRecordingArray2, ::Type{T}, dims::Dims) where {T}
        return RATRecordingArray2(similar(a.data, T, dims), false)
    end
    Base.BroadcastStyle(::Type{<:RATRecordingArray2}) = Broadcast.ArrayStyle{RATRecordingArray2}()
    function Base.copyto!(dest::RATRecordingArray2, bc::Broadcast.Broadcasted{<:Broadcast.ArrayStyle{RATRecordingArray2}})
        dest.instantiated = bc.axes !== nothing
        copyto!(dest.data, Broadcast.instantiate(bc))
        return dest
    end

    nap = NamedArrayPartition(a = RATRecordingArray2([1.0, 2.0]), b = RATRecordingArray2([1.0, 2.0, 3.0]))
    nap2 = NamedArrayPartition(a = RATRecordingArray2([1.0, 1.0]), b = RATRecordingArray2([1.0, 1.0, 1.0]))
    nap .= nap .+ nap2
    @test all(x -> x.instantiated, ArrayPartition(nap).x)
end

@testset "NamedArrayPartition Broadcasted mapreduce" begin
    nap1 = NamedArrayPartition(a = [1.0, 2.0], b = [3.0, 4.0])
    nap2 = NamedArrayPartition(a = [5.0, 6.0], b = [7.0, 8.0])
    bc = Broadcast.instantiate(Broadcast.broadcasted(+, nap1, nap2))
    @test (@inferred maximum(bc; init = 0.0)) === 12.0
    @test (@inferred maximum(bc)) === 12.0
    @test (@inferred sum(bc; init = 10.0)) === 46.0
    @test (@inferred sum(bc)) === 36.0
    # Pre-existing ArrayPartition `mapreduce` ignores `dims`; verify fallback matches `copy(bc)`.
    @test mapreduce(identity, +, bc; dims = 1) == mapreduce(identity, +, copy(bc); dims = 1)

    nap_empty = NamedArrayPartition(a = Float64[], b = [3.0, 4.0])
    bc_empty = Broadcast.instantiate(Broadcast.broadcasted(+, nap_empty, nap_empty))
    @test (@inferred maximum(bc_empty; init = 0.0)) === 8.0
    @test (@inferred maximum(bc_empty)) === 8.0

    nap_single = NamedArrayPartition(a = [1.0, 2.0])
    bc_single = Broadcast.instantiate(Broadcast.broadcasted(identity, nap_single))
    @test (@inferred sum(bc_single; init = 10.0)) === 13.0
end
