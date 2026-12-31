using RecursiveArrayTools, StaticArrays, Test
using RecursiveArrayToolsShorthandConstructors
using FastBroadcast
using OhMyThreads
using Polyester
using SymbolicIndexingInterface: SymbolCache

struct GenericVectorOfArray{T, N, A} <: AbstractVectorOfArray{T, N, A}
    u::A
end

GenericVectorOfArray(u::A) where {A <: AbstractVector} =
    GenericVectorOfArray{eltype(eltype(u)), 2, A}(u)

Base.size(A::GenericVectorOfArray) = (length(A.u[1]), length(A.u))
Base.getindex(A::GenericVectorOfArray, i::Int, j::Int) = A.u[j][i]
Base.getindex(A::GenericVectorOfArray, ::Colon, j::Int) = A.u[j]
Base.getindex(A::GenericVectorOfArray, i::Int, ::Colon) = [u[i] for u in A.u]

struct GenericDiffEqArray{T, A} <: AbstractDiffEqArray{T, 2, A}
    u::A
    t::Vector{Float64}
    p
    sys
    discretes
    interp
    dense::Bool
end

Base.size(A::GenericDiffEqArray) = (length(A.u[1]), length(A.u))
Base.getindex(A::GenericDiffEqArray, i::Int, j::Int) = A.u[j][i]
Base.getindex(A::GenericDiffEqArray, ::Colon, j::Int) = A.u[j]
Base.getindex(A::GenericDiffEqArray, i::Int, ::Colon) = [u[i] for u in A.u]

@testset "Generic AbstractVectorOfArray interface" begin
    source = GenericVectorOfArray([[1, 2], [3, 4]])
    destination = GenericVectorOfArray([[0, 0], [0, 0]])

    @test Array(source) == [1 3; 2 4]
    @test vecarr_to_vectors(source) == [[1, 3], [2, 4]]
    @test sum(source) == 10

    recursivecopy!(destination, source)
    @test destination.u == source.u
    recursivefill!(destination, 0)
    @test destination.u == [[0, 0], [0, 0]]
    recursivecopyto!(destination, source)
    @test destination.u == source.u
end

@testset "Generic AbstractDiffEqArray interface" begin
    interp = (t, idxs, deriv, p, continuity) -> t
    solution = GenericDiffEqArray{Float64, Vector{Vector{Float64}}}(
        [[1.0, 2.0], [3.0, 4.0]], [0.0, 1.0], nothing, nothing, nothing, interp, true
    )

    @test solution(0.5) == 0.5
    @test solution(0.5; continuity = :right) == 0.5
    @test solution[:, 1] == [1.0, 2.0]
    @test solution[1, :] == [1.0, 3.0]
end

if isdefined(Base, :ispublic)
    @testset "Ragged developer API declarations" begin
        for name in (:AbstractRaggedVectorOfArray, :AbstractRaggedDiffEqArray)
            @test Base.ispublic(RecursiveArrayTools, name)
            @test Base.Docs.hasdoc(RecursiveArrayTools, name)
        end
    end
end

t = 1:3
testva = VA[[1, 2, 3], [4, 5, 6], [7, 8, 9]]
testda = DiffEqArray([[1, 2, 3], [4, 5, 6], [7, 8, 9]], t)

# Iteration now goes over elements (AbstractArray behavior)
# To iterate over columns, use .u
for (i, elem) in enumerate(testva.u)
    @test elem == testva[:, i]
end

for (i, elem) in enumerate(testda.u)
    @test elem == testda[:, i]
end

push!(testva, [10, 11, 12])
@test testva[:, end] == [10, 11, 12]
push!(testda, [10, 11, 12])
@test testda[:, end] == [10, 11, 12]

testva2 = copy(testva)
push!(testva2, [13, 14, 15])
testda2 = copy(testva)
push!(testda2, [13, 14, 15])

# make sure we copy when we pass containers
@test size(testva) == (3, 4)
@test testva2[:, end] == [13, 14, 15]
@test size(testda) == (3, 4)
@test testda2[:, end] == [13, 14, 15]

append!(testva, testva)
@test testva[1:2, 5:6] == [1 4; 2 5]
append!(testda, testda)
@test testda[1:2, 5:6] == [1 4; 2 5]

# Test that adding a array of different dimension makes the array ragged
push!(testva, [-1, -2, -3, -4])
push!(testda, [-1, -2, -3, -4])
#testva #TODO: this screws up printing, try to make a fallback
@test testva[1:2, 5:6] == [1 4; 2 5] # we just let the indexing happen if it works
@test testda[1:2, 5:6] == [1 4; 2 5]

@test_throws BoundsError testva[4:5, 5:6]
@test_throws BoundsError testda[4:5, 5:6]

@test testva[:, 9] == [-1, -2, -3, -4]
@test testva[:, end] == [-1, -2, -3, -4]
@test testda[:, 9] == [-1, -2, -3, -4]
@test testda[:, end] == [-1, -2, -3, -4]

# ndims
@test ndims(testva) == 2
@test ndims(typeof(testva)) == 2

# Currently we enforce the general shape, they can just be different lengths, ie we
# can't do
# Decide if this is desired, or remove this restriction
@test_throws MethodError push!(testva, [-1 -2 -3 -4])
@test_throws MethodError push!(testva, [-1 -2; -3 -4])
@test_throws MethodError push!(testda, [-1 -2 -3 -4])
@test_throws MethodError push!(testda, [-1 -2; -3 -4])

# Type inference
@inferred sum(testva)
@inferred sum(VA[VA[zeros(4, 4)]])
@inferred mapreduce(string, *, testva)

# sum must follow Base's promotion, not the element type (issue #595):
# `Int8` elements sum to native `Int` (Int64 on 64-bit, Int32 on 32-bit),
# so asserting the result is `::Int8` is wrong.
@test sum(VA[Int8[1, 2, 3]]) === Int(6)
@test sum(VA[Int8[1, 2], Int8[3, 4]]) === Int(10)
@test sum(VA[Float32[1, 2, 3]]) === 6.0f0
@inferred sum(VA[Int8[1, 2, 3]])
# Type stability for `end` indexing (issue #525)
testva_end = VectorOfArray(fill(fill(2.0, 2), 10))
# Use lastindex directly since `end` doesn't work in SafeTestsets
last_col = lastindex(testva_end, 2)
@inferred testva_end[1, last_col]
@inferred testva_end[1, 1:last_col]
@test testva_end[1, last_col] == 2.0
last_row = lastindex(testva_end, 1)
@inferred testva_end[last_row, 1]
@inferred testva_end[1:last_row, 1]
@test testva_end[last_row, 1] == 2.0

# mapreduce
testva = VA[[1, 2, 3], [4, 5, 6], [7, 8, 9]]
@test mapreduce(x -> string(x) * "q", *, testva) == "1q2q3q4q5q6q7q8q9q"

testvb = VectorOfArray([rand(1:10, 3, 3, 3) for _ in 1:4])
arrvb = Array(testvb)
for i in 1:ndims(arrvb)
    @test sum(arrvb; dims = i) == sum(testvb; dims = i)
    @test prod(arrvb; dims = i) == prod(testvb; dims = i)
    @test mapreduce(string, *, arrvb; dims = i) == mapreduce(string, *, testvb; dims = i)
end

# Test when ndims == 1
testvb = VectorOfArray(collect(1.0:0.1:2.0))
arrvb = Array(testvb)
@test sum(arrvb) == sum(testvb)
@test prod(arrvb) == prod(testvb)
@test mapreduce(string, *, arrvb) == mapreduce(string, *, testvb)

# view
testvc = VectorOfArray([rand(1:10, 3, 3) for _ in 1:3])
arrvc = Array(testvc)
for idxs in [
        (2, 2, :), (2, :, 2), (:, 2, 2), (:, :, 2), (:, 2, :), (2, :, :), (:, :, :),
        (1:2, 1:2, Bool[1, 0, 1]), (1:2, Bool[1, 0, 1], 1:2), (Bool[1, 0, 1], 1:2, 1:2),
    ]
    arr_view = view(arrvc, idxs...)
    voa_view = view(testvc, idxs...)
    @test size(arr_view) == size(voa_view)
    @test all(arr_view .== voa_view)
end

testvc = VectorOfArray(collect(1:10))
arrvc = Array(testvc)
bool_idx = rand(Bool, 10)
for (voaidx, arridx) in [
        ((:,), (:,)),
        ((3:5,), (3:5,)),
        ((bool_idx,), (bool_idx,)),
    ]
    arr_view = view(arrvc, arridx...)
    voa_view = view(testvc.u, voaidx...)
    @test size(arr_view) == size(voa_view)
    @test all(arr_view .== voa_view)
end

# test stack
@test stack(testva) == [1 4 7; 2 5 8; 3 6 9]
@test stack(testva; dims = 1) == [1 2 3; 4 5 6; 7 8 9]

testva = VA[VA[ones(2, 2), 2ones(2, 2)], 3ones(2, 2, 2)]
@test stack(testva) ==
    [1.0 1.0; 1.0 1.0;;; 2.0 2.0; 2.0 2.0;;;; 3.0 3.0; 3.0 3.0;;; 3.0 3.0; 3.0 3.0]

numeric_stack = VectorOfArray([rand(2) for _ in 1:1000])
stack(numeric_stack) # compile away type instability before measuring
@test (@allocated stack(numeric_stack)) < 20_000 # final 2x1000 Float64 array alone is 16000 bytes
@test stack(numeric_stack) == reduce(hcat, numeric_stack.u)

stack_inputs = (
    [rand(3) for _ in 1:2], [rand(2, 2) for _ in 1:3], [[1, 2], [3, 4]],
    Vector{Real}[[1, 2.0], [3, 4.0]], [trues(3), falses(3)], [trues(2, 2), falses(2, 2)],
)
for u in stack_inputs, dims in (:, 1, 2)
    @test typeof(stack(VectorOfArray(u); dims)) == typeof(stack(stack.(u); dims))
    @test stack(VectorOfArray(u); dims) == stack(stack.(u); dims)
end
@test_throws BoundsError stack(VectorOfArray([fill(1.0), fill(2.0)]))
@test_throws ArgumentError stack(VectorOfArray([Float64[], Float64[]]))

# convert array from VectorOfArray/DiffEqArray
t = 1:8
recs = [rand(10, 7) for i in 1:8]
testva = VectorOfArray(recs)
testda = DiffEqArray(recs, t)
testa = cat(recs..., dims = 3)

@test convert(Array, testva) == testa
@test convert(Array, testda) == testa

t = 1:3
recs = [[1 2; 3 4], [3 5; 6 7], [8 9; 10 11]]
testva = VectorOfArray(recs)
testda = DiffEqArray(recs, t)

@test size(convert(Array, testva)) == (2, 2, 3)
@test size(convert(Array, testda)) == (2, 2, 3)

# create similar VectorOfArray
recs = [rand(6) for i in 1:4]
testva = VectorOfArray(recs)

testva2 = similar(testva)
@test typeof(testva2) == typeof(testva)
@test size(testva2) == size(testva)

# similar(VA, dims) returns a regular Array (AbstractArray behavior)
testva3 = similar(testva, 10)
@test testva3 isa Vector{Float64}
@test length(testva3) == 10

# Fill AbstractVectorOfArray and check all
testval = 3.0
fill!(testva2, testval)
@test all(x -> (x == testval), testva2)
testts = rand(Float64, size(testva.u))
testda = DiffEqArray(recursivecopy(testva.u), testts)
fill!(testda, testval)
@test all(x -> (x == testval), testda)

# fill! on a ragged VectorOfArray must fill every inner array, not just the
# longest one. `VA[:, i]` zero-pads a shorter inner array into a throwaway
# copy, so filling through it (instead of through `VA.u[i]` directly) would
# silently drop the write for every inner array shorter than the max.
ragged_fill = VectorOfArray([[1.0, 2.0], [3.0], [4.0, 5.0, 6.0]])
fill!(ragged_fill, 9.0)
@test ragged_fill.u == [[9.0, 9.0], [9.0], [9.0, 9.0, 9.0]]

# copyto!
testva = VectorOfArray(collect(0.1:0.1:1.0))
arr = 0.2:0.2:2.0
copyto!(testva, arr)
@test Array(testva) == arr
testva = VectorOfArray([i * ones(3, 2) for i in 1:4])
arr = rand(3, 2, 4)
copyto!(testva, arr)
@test Array(testva) == arr
testva = VA[
    ones(3, 2, 2),
    VA[
        2ones(3, 2),
        VA[3ones(3), 4ones(3)],
    ],
    DiffEqArray(
        [
            5ones(3, 2),
            VA[6ones(3), 7ones(3)],
        ],
        [0.1, 0.2],
        [100.0, 200.0],
        SymbolCache([:x, :y], [:a, :b], :t)
    ),
]
arr = rand(3, 2, 2, 3)
copyto!(testva, arr)
@test Array(testva) == arr
# ensure structure and fields are maintained
@test testva.u[1] isa Array
@test testva.u[2] isa VectorOfArray
@test testva.u[2].u[2] isa VectorOfArray
@test testva.u[3] isa DiffEqArray
@test testva.u[3].u[2] isa VectorOfArray
@test testva.u[3].t == [0.1, 0.2]
@test testva.u[3].p == [100.0, 200.0]
@test testva.u[3].sys isa SymbolCache

# check any
recs = [collect(1:5), collect(6:10), collect(11:15)]
testts = rand(5)
testva = VectorOfArray(recs)
testda = DiffEqArray(recs, testts)
testval1 = 4
testval2 = 17
@test any(x -> (x == testval1), testva)
@test !any(x -> (x == testval2), testda)

# check creation from empty arrays
emptyva = VectorOfArray(Array{Vector{Float64}}([]))
@test isempty(emptyva)
emptyda = DiffEqArray(Array{Vector{Float64}}([]), Vector{Float64}())
@test isempty(emptyda)

@testset "Array conversion of multidimensional states" begin
    for dims in ((2, 3), (2, 3, 4), (0, 3))
        a = reshape(Float32.(1:prod(dims)), dims)
        b = a .+ 10.0f0
        expected = cat(a, b; dims = length(dims) + 1)
        for va in (VectorOfArray([a, b]), DiffEqArray([a, b], [0.0, 1.0]))
            actual = @inferred Array(va)
            @test actual isa typeof(expected)
            @test actual == expected
            @test convert(Array, va) == expected
            if !isempty(a)
                actual[1] = -1.0f0
                @test a[1] == 1.0f0
            end
        end
    end

    ragged = [Int16[1 2; 3 4], reshape(Int16[5, 6], 1, 2)]
    padded = cat(ragged[1], Int16[5 6; 0 0]; dims = 3)
    empty_states = Matrix{Float32}[]
    mixed = AbstractMatrix[reshape(Int16[1, 2], 1, 2), Float32[3 4]]
    promoted = cat(Float32[1 2], Float32[3 4]; dims = 3)
    abstract_eltype = [Real[1 2], Real[3.0 4.0]]
    for wrap in (VectorOfArray, u -> DiffEqArray(u, collect(eachindex(u))))
        @test Array(wrap(ragged)) == padded
        @test_throws ArgumentError Array(wrap(empty_states))
        mixed_result = Array(wrap(mixed))
        @test mixed_result == promoted
        @test eltype(mixed_result) === Float32
        @test eltype(Array(wrap(abstract_eltype))) === Real
        @test Array(wrap(abstract_eltype)) == promoted

        for u in ([view(ragged[1], :, :)], [SMatrix{2, 2}(ragged[1])])
            @test Array(wrap(u)) == reshape(ragged[1], 2, 2, 1)
        end
    end
end

# map now works element-wise (AbstractArray behavior)
# To map over inner arrays, use .u
A = VectorOfArray(map(i -> rand(2, 4), 1:7))
@test map(x -> maximum(x), A.u) isa Vector

DA = DiffEqArray(map(i -> rand(2, 4), 1:7), 1:7)
@test map(x -> maximum(x), DA.u) isa Vector

u = VectorOfArray([fill(2, SVector{2, Float64}), ones(SVector{2, Float64})])
@test typeof(zero(u)) <: typeof(u)
resize!(u, 3)
@test pointer(u) === pointer(u.u)

# Ensure broadcast (including assignment) works with StaticArrays
x = VA[fill(2, SVector{2, Float64}), ones(SVector{2, Float64})]
y = VA[fill(2, SVector{2, Float64}), ones(SVector{2, Float64})]
z = VA[zeros(SVector{2, Float64}), zeros(SVector{2, Float64})]
z .= x .+ y

@test z == VA[fill(4, SVector{2, Float64}), fill(2, SVector{2, Float64})]

u1 = VA[fill(2, SVector{2, Float64}), ones(SVector{2, Float64})]
u2 = VA[fill(4, SVector{2, Float64}), 2 .* ones(SVector{2, Float64})]
u3 = VA[fill(4, SVector{2, Float64}), 2 .* ones(SVector{2, Float64})]

function f(u1, u2, u3)
    return u3 .= u1 .+ u2
end
f(u1, u2, u3)
@test (@allocated f(u1, u2, u3)) == 0

yy = [2.0 1.0; 2.0 1.0]
zz = x .+ yy
@test zz == [4.0 2.0; 4.0 2.0]

z = VA[zeros(SVector{2, Float64}), zeros(SVector{2, Float64})]
z .= zz
@test z == VA[fill(4, SVector{2, Float64}), fill(2, SVector{2, Float64})]

function f!(z, zz)
    return z .= zz
end
f!(z, zz)
@test (@allocated f!(z, zz)) == 0

z .= 0.1
@test z == VA[fill(0.1, SVector{2, Float64}), fill(0.1, SVector{2, Float64})]

function f2!(z)
    return z .= 0.1
end
f2!(z)
@test (@allocated f2!(z)) == 0

function f3!(z, zz)
    return @.. broadcast = false z = zz
end
f3!(z, zz)
@test z == VA[fill(4, SVector{2, Float64}), fill(2, SVector{2, Float64})]
@test (@allocated f3!(z, zz)) == 0

# Test threaded FastBroadcast with VectorOfArray of StaticArrays (issue #564)
@testset "Threaded @.. with VectorOfArray{SArray}" begin
    u_t = VectorOfArray(fill(SVector(1.0, 1.0), 2, 2))
    v_t = copy(u_t)
    @.. thread = true v_t = v_t + u_t
    @test all(x -> x == SVector(2.0, 2.0), v_t.u)

    # Test that repeated threaded application accumulates correctly
    @.. thread = true v_t = v_t + u_t
    @test all(x -> x == SVector(3.0, 3.0), v_t.u)
end

# Test the threaded FastBroadcast extensions (issue #564)
@testset "Extension-threaded @.. with VectorOfArray{SArray}" begin
    # FastBroadcast 1 threads with Polyester, FastBroadcast 2 with OhMyThreads
    threads_ext = pkgversion(FastBroadcast) < v"2" ?
        :RecursiveArrayToolsFastBroadcastPolyesterExt :
        :RecursiveArrayToolsFastBroadcastOhMyThreadsExt

    # Test basic threaded broadcast (Vector-of-SVector storage)
    u_p = VectorOfArray([SVector(2.0, 3.0) for _ in 1:9])
    v_p = copy(u_p)
    @test which(
        FastBroadcast.fast_materialize!,
        Tuple{Threaded, typeof(v_p), Broadcast.Broadcasted}
    ).module === Base.get_extension(RecursiveArrayTools, threads_ext)
    @.. thread = true v_p = v_p + u_p
    @test all(x -> x == SVector(4.0, 6.0), v_p.u)

    # Test with larger array to exercise batching
    u_large = VectorOfArray([SVector(1.0, 1.0, 1.0) for _ in 1:100])
    v_large = VectorOfArray([SVector(0.0, 0.0, 0.0) for _ in 1:100])
    @.. thread = true v_large = u_large * 2.0
    @test all(x -> x == SVector(2.0, 2.0, 2.0), v_large.u)
end

struct ImmutableVectorOfArray{T, N, A} <: AbstractVectorOfArray{T, N, A}
    u::A # A <: AbstractArray{<: AbstractArray{T, N - 1}}
end

@testset "Base.zero does not assume mutable struct" begin
    voa = ImmutableVectorOfArray{Float64, 2, Vector{Vector{Float64}}}([ones(3), 2ones(3)])
    zvoa = zero(voa)
    @test zvoa.u[1] == zvoa.u[2] == zeros(3)
end

@testset "Issue SciMLBase#889: `DiffEqArray` constructor ambiguity" begin
    darr = DiffEqArray([[1.0, 1.0]], [1.0], ())
    @test darr.p == ()
    @test darr.sys === nothing
    @test ndims(darr) == 2
    darr = DiffEqArray([[1.0, 1.0]], [1.0], (), "A")
    @test darr.p == ()
    @test darr.sys == "A"
    @test ndims(darr) == 2
    darr = DiffEqArray([ones(2, 2)], [1.0], (1, 1, 1))
    @test darr.p == (1, 1, 1)
    @test darr.sys === nothing
    @test ndims(darr) == 3
    darr = DiffEqArray([ones(2, 2)], [1.0], (1, 1, 1), "A")
    @test darr.p == (1, 1, 1)
    @test darr.sys == "A"
    @test ndims(darr) == 3
end

@testset "System retained in 4-argument constructor" begin
    darr = DiffEqArray([ones(2)], [1.0], :params, :sys)
    @test darr.sys == :sys
end

@testset "issparse for AbstractVectorOfArray (issue #486)" begin
    using SparseArrays

    # Test that issparse returns false for VectorOfArray
    testva = VA[[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    @test issparse(testva) == false

    # Test that issparse returns false for DiffEqArray
    testda = DiffEqArray([[1, 2, 3], [4, 5, 6], [7, 8, 9]], 1:3)
    @test issparse(testda) == false

    # Test the original issue: issparse should work with SubArray views
    # This was failing before because issparse(::SubArray) calls issparse on the parent
    testview = view(testva, :, :)
    @test issparse(testview) == false

    # Test with nested VectorOfArray
    nested_voa = VA[testva, testva]
    @test issparse(nested_voa) == false
end

@testset "_parentsmatch for AbstractVectorOfArray" begin
    # A VectorOfArray's parent is its container of inner arrays, not a flat
    # element array, so it must never report a matching parent with any other
    # array. Otherwise Base parent-based fast paths would treat the container
    # as flat storage. The VoA--VoA call must also be unambiguous.
    testva = VA[[1, 2], [3, 4]]
    testda = DiffEqArray([[1, 2], [3, 4]], [0.0, 1.0])
    plain = [1 3; 2 4]
    @test !Base._parentsmatch(testva, plain)
    @test !Base._parentsmatch(plain, testva)
    @test !Base._parentsmatch(testva, testva)
    @test !Base._parentsmatch(testva, copy(testva))
    @test !Base._parentsmatch(testda, plain)
    @test !Base._parentsmatch(plain, testda)
    @test !Base._parentsmatch(testda, testva)
    @test !Base._parentsmatch(testva, testva.u)
    @test !Base._parentsmatch(testva.u, testva)
end
