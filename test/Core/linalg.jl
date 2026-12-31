using RecursiveArrayTools, Test, Random
using RecursiveArrayToolsShorthandConstructors
using LinearAlgebra, ArrayInterface
using ForwardDiff

n, m = 5, 6
bb = rand(n), rand(m)
b = ArrayPartition(bb)
@test Array(b) isa Array
@test Array(b) == collect(b) == vcat(bb...)
A = randn(MersenneTwister(123), n + m, n + m)

for T in (UpperTriangular, UnitUpperTriangular, LowerTriangular, UnitLowerTriangular)
    local B = T(A)
    @test B * Array(B \ b) ≈ b
    bbb = copy(b)
    @test ldiv!(bbb, B, b) === bbb
    copyto!(bbb, b)
    @test ldiv!(B, bbb) === bbb
    @test B * Array(bbb) ≈ b
end

for ff in (lu, svd, qr, Base.Fix2(qr, ColumnNorm()))
    FF = ff(A)
    @test A * (FF \ b) ≈ b
    bbb = copy(b)
    @test ldiv!(bbb, FF, b) === bbb
    copyto!(bbb, b)
    @test ldiv!(FF, bbb) === bbb
    @test A * bbb ≈ b
end

@testset "VectorOfArray copy intersections" begin
    destination = VectorOfArray([0.0, 0.0])
    source = ArrayPartition(1.0, 2.0)
    @test copyto!(destination, source) == source
    @test destination.u == [1.0, 2.0]

    source_vector_of_array = VectorOfArray([3.0, 4.0])
    @test copyto!(destination, source_vector_of_array) == source_vector_of_array
    @test destination.u == [3.0, 4.0]
end

# linalg mul! overloads
n, m, l = 5, 6, 7
bb = rand(n, n), rand(m, n), rand(l, n)
cc = rand(n), rand(n), rand(n)
dd = rand(n), rand(m), rand(l)
b = ArrayPartition(bb)
c = ArrayPartition(cc)
d = ArrayPartition(dd)
A = rand(n)
for T in (Array{Float64}, Array{ComplexF64})
    local B = T(A)
    mul!(d, b, A)
    for i in 1:length(c.x)
        @test d.x[i] == b.x[i] * A
    end
    mul!(d, b, c)
    for i in 1:length(d.x)
        @test d.x[i] == b.x[i] * c.x[i]
    end
end

va = VectorOfArray([i * ones(3) for i in 1:4])
mat = Array(va)

@test size(va') == (size(va', 1), size(va', 2)) == (size(va, 2), size(va, 1))
@test all(va'[i] == mat'[i] for i in eachindex(mat'))
@test Array(va') == mat'

@test !ArrayInterface.issingular(VA[rand(2), rand(2)])

# Logs the value of every number that is scaled, to observe the element order.
struct LoggedNumber <: Number
    value::Float64
end
const SCALED = Float64[]
Base.:*(a::LoggedNumber, b::Float64) = (push!(SCALED, a.value); LoggedNumber(a.value * b))
Base.:+(a::LoggedNumber, b::LoggedNumber) = LoggedNumber(a.value + b.value)

# A coefficient that reads the destination.
struct ScalarRef <: Number
    v::Vector{Float64}
end
Base.iszero(s::ScalarRef) = iszero(s.v[1])
Base.:*(x::Float64, s::ScalarRef) = x * s.v[1]

# The same through a pointer, so the type is `isbits`.
struct ScalarPtr <: Number
    p::Ptr{Float64}
end
Base.iszero(s::ScalarPtr) = iszero(unsafe_load(s.p))
Base.:*(x::Float64, s::ScalarPtr) = x * unsafe_load(s.p)

# `eachindex` runs against the linear indices.
struct ReversedIndices{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(v::ReversedIndices) = size(v.data)
Base.IndexStyle(::Type{<:ReversedIndices}) = IndexLinear()
Base.getindex(v::ReversedIndices, i::Int) = v.data[i]
Base.setindex!(v::ReversedIndices, x, i::Int) = (v.data[i] = x)
Base.eachindex(v::ReversedIndices) = length(v.data):-1:1

@testset "ArrayPartition axpy!, axpby!, rmul!, lmul!" begin
    # The definition of each operation, one element at a time and in order.
    function elementwise!(f, y, x = y)
        for i in 1:length(y)
            y[i] = f(x[i], y[i])
        end
        return y
    end
    function test_matches_elementwise(make, α = 0.7, β = 0.3)
        for (op!, f) in (
                ((x, y) -> axpy!(α, x, y), (xi, yi) -> iszero(α) ? yi : yi + xi * α),
                ((x, y) -> axpby!(α, x, β, y), (xi, yi) -> xi * α + yi * β),
                ((x, y) -> rmul!(y, α), (xi, yi) -> yi * α),
                ((x, y) -> lmul!(α, y), (xi, yi) -> α * yi),
            )
            x, y = make()
            xref, yref = make()
            @test op!(x, y) === y
            elementwise!(f, yref, xref)
            @test isequal(collect(y), collect(yref))
            @test isequal(collect(x), collect(xref))
            @test map(typeof, y.x) == map(typeof, yref.x)
        end
        return
    end
    v(n, start = 1) = [sin(i) for i in start:(start + n - 1)]

    @testset "$name" for (name, make) in (
            "one partition" => () -> (ArrayPartition(v(5)), ArrayPartition(v(5, 9))),
            "same partition types" =>
                () -> (ArrayPartition(v(4), v(3)), ArrayPartition(v(4, 9), v(3, 5))),
            "mixed shapes and element types" => () -> (
                ArrayPartition(v(4), reshape(v(6), 2, 3), Float32.(v(3))),
                ArrayPartition(Float32.(v(4, 9)), reshape(v(6, 2), 3, 2), big.(v(3, 7))),
            ),
            "empty partitions" => () -> (
                ArrayPartition(Float64[], v(3), zeros(0, 2)),
                ArrayPartition(Float64[], v(3, 5), zeros(0, 2)),
            ),
            "all empty" => () -> (ArrayPartition(Float64[], zeros(0, 2)), ArrayPartition(Float64[], zeros(0, 2))),
            "different partition lengths" =>
                () -> (ArrayPartition(v(3), v(5)), ArrayPartition(v(6, 9), v(2, 5))),
            "different partition counts" =>
                () -> (ArrayPartition(v(6)), ArrayPartition(v(2, 9), v(4, 5))),
            "nested" => () -> (
                ArrayPartition(ArrayPartition(v(2), v(3)), v(2)),
                ArrayPartition(ArrayPartition(v(2, 9), v(3, 9)), v(2, 5)),
            ),
            "nonfinite" => () -> (ArrayPartition([NaN, 1.0], [Inf]), ArrayPartition([1.0, -Inf], [-0.0])),
        )
        test_matches_elementwise(make)
        test_matches_elementwise(make, 0.0, 0.0)
        test_matches_elementwise(make, NaN, 1.0)
    end

    @testset "shared memory, whole arrays: $name" for (name, make) in (
            "x is y" => () -> (a = ArrayPartition(v(40), v(6)); (a, a)),
            "swapped partitions" =>
                () -> (a = v(5); b = v(5, 9); (ArrayPartition(a, b), ArrayPartition(b, a))),
            "reshaped" => () ->
            (a = v(6); (ArrayPartition(a, v(3)), ArrayPartition(reshape(a, 2, 3), v(3, 5)))),
        )
        test_matches_elementwise(make)
    end

    buffers = Vector{Float64}[] # `unsafe_wrap` does not keep the memory alive
    function wrap(w, r)
        push!(buffers, w)
        return unsafe_wrap(Array, pointer(w, first(r)), length(r))
    end
    @testset "shared memory, $kind: $name" for (kind, part) in ("Array" => wrap, "view" => view),
            (name, make) in (
                "y one element ahead" => () -> begin
                    w = v(40)
                    (ArrayPartition(part(w, 1:37), v(3)), ArrayPartition(part(w, 2:38), v(3)))
                end,
                "y one element behind" => () -> begin
                    w = v(40)
                    (ArrayPartition(part(w, 2:38), v(3)), ArrayPartition(part(w, 1:37), v(3)))
                end,
                "x part 2 written through y part 1" => () -> begin
                    w = v(40)
                    (ArrayPartition(v(30, 7), part(w, 1:30)), ArrayPartition(part(w, 3:32), v(30, 5)))
                end,
                "partitions of y overlap" => () -> begin
                    w = v(40)
                    (ArrayPartition(v(20, 3), v(20, 5)), ArrayPartition(part(w, 1:20), part(w, 11:30)))
                end,
            )
        test_matches_elementwise(make)
    end

    @testset "element order" begin
        logged(values...) = ArrayPartition(map(x -> LoggedNumber.(x), values))
        x, y = logged([1.0, 2.0], [3.0 4.0]), logged([5.0, 6.0], [7.0 8.0])
        for (op!, order) in (
                (() -> axpy!(0.5, x, y), [1.0, 2.0, 3.0, 4.0]),
                (() -> rmul!(x, 0.5), [1.0, 2.0, 3.0, 4.0]),
            )
            empty!(SCALED)
            op!()
            @test SCALED == order
        end
    end

    @testset "eachindex against the linear order" begin
        make() = (
            ArrayPartition(ReversedIndices(v(3)), v(2)), ArrayPartition(v(3, 9), v(2, 5)),
        )
        test_matches_elementwise(make)
        test_matches_elementwise(() -> reverse(make()))
        # Scaling stops at the same element.
        for scale! in (y -> rmul!(y, 0.5), y -> lmul!(0.5, y))
            y = ArrayPartition(ReversedIndices([2, 1, 2]), [2])
            @test_throws InexactError scale!(y)
            @test y.x[1].data == [1, 1, 2]
        end
    end

    @testset "coefficient shares memory with the destination" begin
        for op! in ((α, x, y) -> axpy!(α, x, y), (α, x, y) -> axpby!(α, x, 1, y))
            x = ArrayPartition([transpose([-1.0])], [transpose([Inf])])
            y = ArrayPartition([1.0], [2.0])
            # The first update sets the coefficient to zero, and `Inf * 0` is `NaN`.
            op!(view(y.x[1], :), x, y)
            @test isequal(collect(y), [0.0, NaN])
        end
    end

    @testset "coefficient reads the destination" begin
        for op! in ((α, x, y) -> axpy!(α, x, y), (α, x, y) -> axpby!(α, x, 1.0, y))
            x = ArrayPartition([-1.0], [Inf])
            y = ArrayPartition([1.0], [2.0])
            # Zero is checked once, before any update, so `Inf * 0` is still added.
            op!(ScalarRef(y.x[1]), x, y)
            @test isequal(collect(y), [0.0, NaN])

            y = ArrayPartition([1.0], [2.0])
            a = y.x[1]
            GC.@preserve a op!(ScalarPtr(pointer(a)), x, y)
            @test isequal(collect(y), [0.0, NaN])
        end
    end

    @testset "coefficient type $(typeof(α))" for (α, β) in (
            (0.7, 0.3), (0.7f0, 0.3f0), (Float16(0.5), Float16(2)), (2, 3), (true, false),
            (UInt8(2), Int128(3)), (big"0.7", big"0.3"), (big"0.0", big"0.0"), (big(2), big(3)),
            (ForwardDiff.Dual(0.7, 1.0), ForwardDiff.Dual(0.3, 2.0)),
        )
        # The destination element type has to hold the coefficient.
        T = promote_type(Float64, typeof(α))
        make() = (
            ArrayPartition(v(3), reshape(v(4), 2, 2)),
            ArrayPartition(T.(v(3, 9)), reshape(T.(v(4, 2)), 2, 2)),
        )
        test_matches_elementwise(make, α, β)
    end

    @testset "coefficient type $(typeof(α))" for (α, β) in (
            (0.7 + 0.2im, 0.3 - 0.1im), (0.7f0 + 0.2f0im, 0.3f0 + 0.0f0im),
        )
        make() = (
            ArrayPartition(complex.(v(3), v(3, 4)), complex.(v(2))),
            ArrayPartition(complex.(v(3, 9)), complex.(v(2, 5), v(2))),
        )
        test_matches_elementwise(make, α, β)
    end

    @testset "errors" begin
        x, y = ArrayPartition(v(3), v(3)), ArrayPartition(v(3), v(4))
        before = collect(y)
        @test_throws DimensionMismatch axpy!(1.0, x, y)
        @test_throws DimensionMismatch axpby!(1.0, x, 2.0, y)
        @test collect(y) == before

        # Everything before the element that cannot be stored has been updated.
        y = ArrayPartition([1, 2], [3, 4, 5])
        @test_throws InexactError axpy!(1, ArrayPartition([1.0, 1.0], [1.0, 0.5, 1.0]), y)
        @test y.x == ([2, 3], [4, 4, 5])
    end

    @testset "number partitions" begin
        # A stored number cannot be overwritten, but the no-op coefficients never write.
        x, y = ArrayPartition(1.5, v(2)), ArrayPartition(2.5, v(2))
        @test axpy!(0.0, x, y) === y
        @test axpby!(0.0, x, 1.0, y) === y
        @test_throws MethodError axpy!(1.0, x, y)
        @test_throws MethodError rmul!(y, 2.0)
    end

    @testset "allocations: $name" for (name, x) in (
            "same partition types" => ArrayPartition(v(10), v(10)),
            "mixed partition types" =>
                ArrayPartition(v(10), reshape(v(4), 2, 2), Float32.(v(3)), reshape(v(2), 1, 2, 1)),
        )
        function level1!(x, y)
            axpy!(0.5, x, y)
            axpby!(0.5, x, 0.5, y)
            rmul!(y, 0.5)
            lmul!(0.5, y)
            return nothing
        end
        allocations(x, y) = @allocated level1!(x, y)
        y = copy(x)
        allocations(x, y)
        @test allocations(x, y) == 0
    end

    # Indexing mixed partitions allocates in the generic methods, so this tells the paths apart.
    @testset "value coefficients run per partition: $(typeof(α))" for α in (
            0.5, 0.5f0, Float16(0.5), 1, true, UInt8(1), 1.0 + 0.0im, 1.0f0 + 0.0f0im,
        )
        x = ArrayPartition(
            complex.(v(10)), complex.(reshape(v(4), 2, 2)), ComplexF32.(v(3)),
            complex.(reshape(v(2), 1, 2, 1)),
        )
        function level1!(α, x, y)
            axpy!(α, x, y)
            axpby!(α, x, α, y)
            rmul!(y, α)
            lmul!(α, y)
            return nothing
        end
        allocations(α, x, y) = @allocated level1!(α, x, y)
        y = copy(x)
        allocations(α, x, y)
        @test allocations(α, x, y) == 0
    end
end
