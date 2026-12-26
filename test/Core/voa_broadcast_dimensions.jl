using Test, RecursiveArrayTools, StaticArrays, FastBroadcast, Polyester, OhMyThreads, StructArrays

struct SizeCountedVectorOfArray <: AbstractVectorOfArray{Float64, 2, Vector{Vector{Float64}}}
    u::Vector{Vector{Float64}}
    size_calls::Base.RefValue{Int}
end

Base.parent(A::SizeCountedVectorOfArray) = A.u
function Base.size(A::SizeCountedVectorOfArray)
    A.size_calls[] += 1
    return (length(first(A.u)), length(A.u))
end

@testset "VectorOfArray broadcast dimensions" begin
    @testset "Out-of-place broadcast uses instantiated axes" begin
        size_calls = Ref(0)
        v = SizeCountedVectorOfArray([[1.0, 2.0], [3.0, 4.0]], size_calls)
        bc = Base.Broadcast.broadcasted(-, 1.0, v)
        instantiated = Base.Broadcast.instantiate(bc)
        size_calls[] = 0
        @test Array(copy(instantiated)) == [0.0 -2.0; -1.0 -3.0]
        @test size_calls[] == 0
        @test Array(copy(bc)) == [0.0 -2.0; -1.0 -3.0]
    end

    for (wrap, storage) in (
            (identity, identity), (SVector{3}, identity), (MVector{3}, identity),
            (SizedVector{3}, StructArray), (SVector{3}, StructArray), (MVector{3}, StructArray),
        )
        original = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        make() = VectorOfArray(storage(wrap.(deepcopy(original))))
        dense = Array(make())
        for x in (
                [10.0, 20.0, 30.0], [10.0 20.0], fill(2.0), 2.0, fill(2.0, 1, 1),
                reshape(1.0:6.0, 3, 2), reshape([10.0, 20.0, 30.0], 3, 1),
            )
            for add_destination in (true, false)
                v = make()
                expected = add_destination ? dense .+ x : x .+ 1
                expected = broadcast(+, zeros(size(dense)), expected)
                if add_destination
                    v .= v .+ x
                else
                    v .= x .+ 1
                end
                @test Array(v) == expected
                if wrap === SVector{3} && storage === identity
                    for threaded in (false, true)
                        v = make()
                        if add_destination
                            @.. thread = threaded v = v + x
                        else
                            @.. thread = threaded v = x + 1
                        end
                        @test Array(v) == expected
                    end
                end
            end
        end
        v = make()
        @test Array(v .+ fill(2.0)) == dense .+ 2
    end
    for wrap in (identity, SMatrix{2, 3})
        make() = VectorOfArray(
            [
                wrap(reshape(collect(1.0:6.0), 2, 3)),
                wrap(reshape(collect(7.0:12.0), 2, 3)),
            ]
        )
        for x in (
                [10.0, 20.0], 10.0:10.0:20.0, reshape(1.0:6.0, 2, 3),
                reshape(1.0:6.0, 2, 3, 1), reshape([10.0, 20.0], 1, 1, 2), fill(2.0),
            )
            v = make()
            expected = Array(v) .+ x
            v .= v .+ x
            @test Array(v) == expected
        end
    end

    v = VectorOfArray([[1, 2], [3, 4], [5, 6]])
    singleton = VectorOfArray([[10, 20]])
    expected_singleton = [10 10 10; 20 20 20]
    @test Array(v .+ singleton) == [11 13 15; 22 24 26]
    @test Array(singleton .+ v) == [11 13 15; 22 24 26]
    v .= singleton
    @test Array(v) == expected_singleton

    v = VectorOfArray([[1, 2], [3, 4], [5, 6]])
    v .= v .+ singleton
    @test Array(v) == [11 13 15; 22 24 26]
    v = VectorOfArray([[1, 2], [3, 4], [5, 6]])
    v .= singleton .+ v
    @test Array(v) == [11 13 15; 22 24 26]

    matrices = [reshape(collect(1:4) .+ 4(i - 1), 2, 2) for i in 1:3]
    v = VectorOfArray(matrices)
    lower_rank = VectorOfArray([[10, 20], [30, 40]])
    expected_mixed = cat(
        [11 33; 22 44], [15 37; 26 48], [19 41; 30 52]; dims = 3
    )
    @test Array(v .+ lower_rank) == expected_mixed
    @test Array(lower_rank .+ v) == expected_mixed
    v .= lower_rank
    @test Array(v) == repeat(reshape([10, 20, 30, 40], 2, 2, 1), 1, 1, 3)

    v = VectorOfArray([reshape(collect(1:4) .+ 4(i - 1), 2, 2) for i in 1:3])
    v .= v .+ lower_rank
    @test Array(v) == expected_mixed
    v = VectorOfArray([reshape(collect(1:4) .+ 4(i - 1), 2, 2) for i in 1:3])
    v .= lower_rank .+ v
    @test Array(v) == expected_mixed

    v = VectorOfArray([SVector(1, 2), SVector(3, 4), SVector(5, 6)])
    x = reshape([10, 50, 20, 60, 30, 70], 2, 3, 1)
    expected_trailing_singleton = [11 23 35; 52 64 76]
    v .= v .+ x
    @test Array(v) == expected_trailing_singleton
    for threaded in (false, true)
        v = VectorOfArray([SVector(1, 2), SVector(3, 4), SVector(5, 6)])
        @.. thread = threaded v = v + x
        @test Array(v) == expected_trailing_singleton
    end

    @testset "wrapped source with trailing singleton axes, $wrap slices in $storage" for (
            wrap, storage,
        ) in ((identity, identity), (SVector{2}, identity), (SVector{2}, StructArray))

        for src in (
                VectorOfArray([reshape([10, 40], 2, 1)]),
                VectorOfArray([reshape(collect(1:6), 2, 3)]),
            )
            n = size(src, 2)
            make() = VectorOfArray(storage([wrap([0, 0]) for _ in 1:n]))
            expected = zeros(Int, 2, n)
            expected .= Array(src)
            v = make()
            v .= src
            @test Array(v) == expected
            for threaded in (false, true)
                v = make()
                @.. thread = threaded v = src + 0
                @test Array(v) == expected
            end
        end
    end

    @testset "direct copyto! checks broadcast axes, $wrap slices in $storage" for (
            wrap, storage,
        ) in ((identity, identity), (SVector{2}, identity), (SVector{2}, StructArray))

        make() = VectorOfArray(storage([wrap([1, 2]), wrap([3, 4])]))
        for src in (
                VectorOfArray([[10, 20], [30, 40], [50, 60]]), [10 30 50; 20 40 60],
            )
            v = make()
            @test_throws DimensionMismatch copyto!(v, Broadcast.broadcasted(identity, src))
            @test Array(v) == [1 3; 2 4]
        end
        for src in (VectorOfArray([[10, 20]]), [10; 20;;])
            v = make()
            copyto!(v, Broadcast.broadcasted(identity, src))
            @test Array(v) == [10 10; 20 20]
        end
    end

    @testset "mixed-rank out-of-place broadcast with static slices" begin
        m = VectorOfArray([@SMatrix [1 3; 2 4]])
        singleton = VectorOfArray([SVector(10, 20)])
        for result in (m .+ singleton, singleton .+ m)
            @test result.u[1] isa SMatrix{2, 2}
            @test Array(result) == reshape([11, 22, 13, 24], 2, 2, 1)
        end
        pair = VectorOfArray([SVector(10, 20), SVector(30, 40)])
        for result in (m .+ pair, pair .+ m)
            @test Array(result) == reshape([11, 22, 33, 44], 2, 2, 1)
        end
    end

    @testset "reused source stored in the destination, $wrap slices in $storage" for (
            wrap, storage,
        ) in (
            (identity, identity), (MVector{2}, identity), (SizedVector{2}, identity),
            (SizedVector{2}, StructArray),
        )

        make() = VectorOfArray(storage([wrap([1, 2]), wrap([3, 4]), wrap([5, 6])]))
        for source in (
                v -> v.u[1], v -> reshape(v.u[1], 2, 1), v -> VectorOfArray([v.u[1]]),
                v -> view(v, :, 1),
            )
            v = make()
            x = source(v)
            v .= 10 .* x
            @test Array(v) == [10 10 10; 20 20 20]
        end
    end

    @testset "reused source stored in the last destination slice" begin
        v = VectorOfArray([[1, 2], [3, 4], [5, 6]])
        x = v.u[end]
        v .= 10 .* x
        @test Array(v) == [50 50 50; 60 60 60]
    end

    @testset "reused view of a destination slice" begin
        for (source, expected) in (
                (v -> view(v.u[1], :), [10 10 10; 20 20 20]),
                (v -> view(v.u[1], 2), fill(20, 2, 3)),
            )
            v = VectorOfArray([[1, 2], [3, 4], [5, 6]])
            x = source(v)
            v .= 10 .* x
            @test Array(v) == expected
        end
    end

    @testset "wrapped view of a destination slice" for wrap in (identity, SVector{2})
        make() = VectorOfArray([wrap([1, 2]), wrap([3, 4]), wrap([5, 6])])
        for source in (
                v -> view(v, :, 1), v -> reshape(view(v, :, 1), 2, 1),
                v -> transpose(reshape(view(v, :, 1), 1, 2)),
                v -> view(PermutedDimsArray(reshape(view(v, :, 1), 1, 2), (2, 1)), :, :),
            )
            v = make()
            x = source(v)
            v .= 10 .* x
            @test Array(v) == [10 10 10; 20 20 20]
            if wrap !== identity
                for threaded in (false, true)
                    v = make()
                    x = source(v)
                    @.. thread = threaded v = 10 * x
                    @test Array(v) == [10 10 10; 20 20 20]
                end
            end
        end
    end

    @testset "lower-rank wrapped source stored in the destination" begin
        v = VectorOfArray([[1 3; 2 4], [5 7; 6 8], [9 11; 10 12]])
        columns = VectorOfArray([view(v.u[1], :, 1), view(v.u[1], :, 2)])
        v .= 10 .* columns
        @test Array(v) == repeat([10 30; 20 40], 1, 1, 3)

        v = VectorOfArray([VectorOfArray([VectorOfArray([[i, i + 1]])]) for i in 1:2:5])
        x = v.u[1]
        v .= 10 .* x
        @test [slice.u[1].u[1] for slice in v.u] == fill([10, 20], 3)
    end

    @testset "reused source stored in immutable slots" begin
        make() = VectorOfArray([SVector(1, 2), SVector(3, 4), SVector(5, 6)])
        first_slot(v) = view(reinterpret(Int, v.u), 1:2)
        expected = [10 10 10; 20 20 20]
        v = make()
        x = first_slot(v)
        v .= 10 .* x
        @test Array(v) == expected
        for threaded in (false, true)
            v = make()
            x = first_slot(v)
            @.. thread = threaded v = 10 * x
            @test Array(v) == expected
        end
        v = VectorOfArray(StructArray([SVector(1, 2), SVector(3, 4)]))
        x = StructArrays.component(v.u, 1)
        v .= 10 .* x
        @test Array(v) == [10 10; 30 30]
    end

    static_voa() = VectorOfArray([SVector(1, 2), SVector(3, 4), SVector(5, 6)])
    disjoint_assign!(dest, src) = (dest .= src; nothing)
    @testset "disjoint assignment does not stage the source, $name" for (name, make) in (
            ("StructArray of SVector", n -> StructArray([SVector(i, 2i, 3i) for i in 1.0:n])),
            ("Vector of Vector", n -> [[i, 2i, 3i] for i in 1.0:n]),
        )
        n = 1000
        dest, src = VectorOfArray(make(n)), VectorOfArray(10 .* make(n))
        disjoint_assign!(dest, src)
        @test Array(dest) == 10 .* Array(VectorOfArray(make(n)))
        dest = VectorOfArray(make(n))
        disjoint_assign!(dest, src)
        @test @allocated(disjoint_assign!(dest, src)) < 8n
    end

    @testset "disjoint column view from a large VectorOfArray" begin
        add_column!(dest, column) = (dest .= dest .+ column; nothing)
        for n in (1_000, 10_000)
            src = VectorOfArray([[Float64(i), 2.0i] for i in 1:n])
            dest = VectorOfArray([zeros(2) for _ in 1:n])
            column = view(src, :, 2)
            add_column!(dest, column)
            @test all(==([2.0, 4.0]), dest.u)
            @test @allocated(add_column!(dest, column)) < 1024
            @test all(==([4.0, 8.0]), dest.u)
        end
    end

    mixed_rank_update!(d, s, x) = (d .= d .+ (s .+ x); nothing)
    @testset "preallocated mixed-rank assignment does not stage independent operands" begin
        n = 1000
        s = VectorOfArray([[1.0, 2.0] for _ in 1:n])
        d = VectorOfArray([zeros(2, n), zeros(2, n)])
        x = d.u[2]
        expected = Array(d) .+ (Array(s) .+ copy(x))
        mixed_rank_update!(d, s, x)
        @test Array(d) == expected
        @test @allocated(mixed_rank_update!(d, s, x)) < 2n * sizeof(Float64)
    end

    @testset "FastBroadcast rejects mismatched trailing axes, thread=$threaded" for threaded in
        (false, true)

        for x in (reshape(collect(1:24), 2, 3, 4), reshape(collect(1:8), 2, 4))
            v = static_voa()
            @test_throws DimensionMismatch @.. thread = threaded v = 10 * x
            @test Array(v) == [1 3 5; 2 4 6]
        end
    end

    @testset "Broadcasted mapreduce respects broadcast dimensions" begin
        v = VectorOfArray([[1, 2], [3, 4], [5, 6]])
        singleton = VectorOfArray([[10, 20]])
        expected = v .+ singleton
        for (a, b) in ((v, singleton), (singleton, v))
            bc = Broadcast.instantiate(Broadcast.broadcasted(+, a, b))
            @test (@inferred sum(bc)) == sum(expected)
            @test (@inferred maximum(bc)) == maximum(expected)
        end

        matrices = [reshape(collect(1:4) .+ 4(i - 1), 2, 2) for i in 1:3]
        vm = VectorOfArray(matrices)
        lower_rank = VectorOfArray([[10, 20], [30, 40]])
        expected_mixed = vm .+ lower_rank
        for (a, b) in ((vm, lower_rank), (lower_rank, vm))
            bc = Broadcast.instantiate(Broadcast.broadcasted(+, a, b))
            @test (@inferred sum(bc)) == sum(expected_mixed)
            @test (@inferred maximum(bc)) == maximum(expected_mixed)
        end
    end
end
