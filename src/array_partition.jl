"""
    ArrayPartition(parts...)

Wrap arrays with potentially different types as one linear `AbstractVector`. Indexing
traverses the partitions in order, while broadcasting operates partition-by-partition
without losing the individual array types.

With KernelAbstractions loaded, `get_backend(A)` returns the common backend of
the array leaves, including leaves in nested partitions. Scalar leaves are ignored.
A partition with incompatible backends or no array leaves throws an `ArgumentError`.

# Arguments

- `parts...`: arrays or scalar values to store as the partitions.
- `copy_x`: when constructing from a tuple with `Val{true}`, copy each partition;
  the default `Val{false}` preserves the supplied partition objects.

# Returns

An `ArrayPartition` whose element type is the promoted bottom element type of
the partitions.

# Errors

`ArrayPartition{T, S}(undef, n)` throws an `ArgumentError` unless `S` describes
exactly one partition.

# Fields

- `x`: the tuple of stored arrays.

# Examples

```julia
A = ArrayPartition([1, 2], [3.0, 4.0])
A[3] == 3.0
A.x[1] == [1, 2]
collect(A) == [1.0, 2.0, 3.0, 4.0]
```
"""
struct ArrayPartition{T, S <: Tuple} <: AbstractVector{T}
    x::S
end

## constructors
@inline ArrayPartition(f::F, N) where {F <: Function} = ArrayPartition(ntuple(f, Val(N)))
ArrayPartition(x...) = ArrayPartition((x...,))

function (::Type{ArrayPartition{T, S}})(::UndefInitializer, n::Integer) where {T, S <: Tuple}
    if length(S.parameters) != 1
        throw(ArgumentError("ArrayPartition{T,S}(undef, n) is only supported for a single partition"))
    end
    part_type = S.parameters[1]
    part = part_type(undef, n)
    return ArrayPartition{T, S}((part,))
end

function ArrayPartition(x::S, ::Type{Val{copy_x}} = Val{false}) where {S <: Tuple, copy_x}
    T = promote_type(map(recursive_bottom_eltype, x)...)
    if copy_x
        return ArrayPartition{T, S}(map(copy, x))
    else
        return ArrayPartition{T, S}(x)
    end
end

## similar array partitions

Base.similar(A::ArrayPartition{T, S}) where {T, S} = ArrayPartition{T, S}(similar.(A.x))

# return ArrayPartition when possible, otherwise next best thing of the correct size
function Base.similar(A::ArrayPartition, dims::NTuple{N, Int}) where {N}
    if dims == size(A)
        return similar(A)
    else
        return similar(A.x[1], eltype(A), dims)
    end
end

# similar array partition of common type
@inline function Base.similar(A::ArrayPartition, ::Type{T}) where {T}
    N = npartitions(A)
    return ArrayPartition(i -> similar(A.x[i], T), N)
end

# return ArrayPartition when possible, otherwise next best thing of the correct size
function Base.similar(A::ArrayPartition, ::Type{T}, dims::NTuple{N, Int}) where {T, N}
    if dims == size(A)
        return similar(A, T)
    else
        return similar(A.x[1], T, dims)
    end
end

# similar array partition with different types
function Base.similar(A::ArrayPartition, ::Type{T}, ::Type{S}, R::DataType...) where {T, S}
    N = npartitions(A)
    N != length(R) + 2 &&
        throw(DimensionMismatch("number of types must be equal to number of partitions"))

    types = (T, S, R...) # new types
    @inline function f(i)
        return similar(A.x[i], types[i])
    end
    return ArrayPartition(f, N)
end

Base.copy(A::ArrayPartition) = ArrayPartition(map(copy, A.x))

## zeros
Base.zero(A::ArrayPartition) = ArrayPartition(map(zero, A.x))
# ignore dims since array partitions are vectors
Base.zero(A::ArrayPartition, dims::NTuple{N, Int}) where {N} = zero(A)

## Array

Base.Array(A::ArrayPartition) = reduce(vcat, Array.(A.x))
function Base.Array(
        VA::AbstractVectorOfArray{
            T,
            N,
            A,
        }
    ) where {
        T, N,
        A <: AbstractVector{
            <:ArrayPartition,
        },
    }
    return reduce(hcat, Array.(VA.u))
end

## ones

# special to work with units
function Base.ones(A::ArrayPartition)
    N = npartitions(A)
    out = similar(A)
    for i in 1:N
        fill!(out.x[i], oneunit(eltype(out.x[i])))
    end
    return out
end

# ignore dims since array partitions are vectors
Base.ones(A::ArrayPartition, dims::NTuple{N, Int}) where {N} = ones(A)

# mutable iff all components of ArrayPartition are mutable
@generated function ArrayInterface.ismutable(::Type{<:ArrayPartition{T, S}}) where {
        T, S,
    }
    res = all(ArrayInterface.ismutable, S.parameters)
    return :($res)
end

## resize!
function Base.resize!(A::ArrayPartition, sizes::Tuple)
    resize!.(A.x, sizes)
    return A
end

## vector space operations

for op in (:+, :-)
    @eval begin
        function Base.$op(A::ArrayPartition, B::ArrayPartition)
            return ArrayPartition(map((x, y) -> Base.broadcast($op, x, y), A.x, B.x))
        end

        function Base.$op(A::ArrayPartition, B::Number)
            return ArrayPartition(map(y -> Base.broadcast($op, y, B), A.x))
        end

        function Base.$op(A::Number, B::ArrayPartition)
            return ArrayPartition(map(y -> Base.broadcast($op, A, y), B.x))
        end
    end
end

function Base.:-(A::ArrayPartition)
    return ArrayPartition(map(-, A.x))
end

for op in (:*, :/)
    @eval function Base.$op(A::ArrayPartition, B::Number)
        return ArrayPartition(map(y -> Base.broadcast($op, y, B), A.x))
    end
end

function Base.:*(A::Number, B::ArrayPartition)
    return ArrayPartition(map(y -> A .* y, B.x))
end

function Base.:\(A::Number, B::ArrayPartition)
    return B / A
end

Base.:(==)(A::ArrayPartition, B::ArrayPartition) = A.x == B.x

## Iterable Collection Constructs

Base.map(f, A::ArrayPartition) = ArrayPartition(map(x -> map(f, x), A.x))
# Use @generated function for type stability on Julia 1.10
# The generated approach avoids type inference issues with kwargs in older Julia versions
@generated function _mapreduce_impl(f, op, A::ArrayPartition{T, S}) where {T, S}
    N = length(S.parameters)
    if N == 1
        return :(mapreduce(f, op, A.x[1]))
    else
        expr = :(mapreduce(f, op, A.x[$N]))
        for i in (N - 1):-1:1
            expr = :(op(mapreduce(f, op, A.x[$i]), $expr))
        end
        return expr
    end
end
@generated function _mapreduce_impl_init(f, op, A::ArrayPartition{T, S}, init) where {T, S}
    N = length(S.parameters)
    if N == 1
        return :(mapreduce(f, op, A.x[1]))
    else
        expr = :(mapreduce(f, op, A.x[$N]))
        for i in (N - 1):-1:1
            expr = :(op(mapreduce(f, op, A.x[$i]), $expr))
        end
        # Apply init only at the outermost reduction
        return :(op(init, $expr))
    end
end
@inline function Base.mapreduce(
        f, op, A::ArrayPartition;
        init = Base._InitialValue(), kwargs...
    )
    return if init isa Base._InitialValue
        _mapreduce_impl(f, op, A)
    else
        _mapreduce_impl_init(f, op, A, init)
    end
end
Base.filter(f, A::ArrayPartition) = ArrayPartition(map(x -> filter(f, x), A.x))

for type in [AbstractArray, PermutedDimsArray]
    @eval function Base.copyto!(dest::$(type), A::ArrayPartition)
        @assert length(dest) == length(A)
        cur = firstindex(dest)
        @inbounds for i in 1:length(A.x)
            if A.x[i] isa Number
                dest[cur:(cur + length(A.x[i]) - 1)] .= A.x[i]
            else
                # copyto!(dest, doffs, src) copies src by linear index regardless of
                # src's own indexing, so a non-1-based partition (e.g. OffsetArray)
                # still lands at the right destination offset.
                copyto!(dest, cur, A.x[i])
            end
            cur += length(A.x[i])
        end
        return dest
    end
end

function Base.copyto!(A::ArrayPartition, src::ArrayPartition)
    @assert length(src) == length(A)
    if size.(A.x) == size.(src.x)
        map(copyto!, A.x, src.x)
    else
        cnt = 0
        for i in eachindex(A.x)
            x = A.x[i]
            for k in eachindex(x)
                cnt += 1
                x[k] = src[cnt]
            end
        end
    end
    return A
end

function Base.copyto!(
        dest::AbstractVectorOfArray{T, 1}, src::ArrayPartition{T2}
    ) where {T, T2}
    return copyto!(dest.u, src)
end

function Base.copyto!(
        dest::AbstractVectorOfArray{T, 1, <:AbstractVector{T}},
        src::AbstractVectorOfArray{T2, 1}
    ) where {T, T2}
    return copyto!(dest.u, src)
end

function Base.copyto!(
        dest::AbstractVectorOfArray{T, N, <:AbstractVector{T}}, src::ArrayPartition
    ) where {T, N}
    return copyto!(dest.u, src)
end

function Base.fill!(A::ArrayPartition, x)
    unrolled_foreach!(A.x) do x_
        fill!(x_, x)
    end
    return A
end

function recursivefill!(b::ArrayPartition, a::T2) where {T2 <: Union{Number, Bool}}
    return unrolled_foreach!(b.x) do x
        fill!(x, a)
    end
end

## indexing

# Interface for the linear indexing. This is just a view of the underlying nested structure
@inline Base.firstindex(A::ArrayPartition) = 1

Base.@propagate_inbounds function Base.getindex(A::ArrayPartition, i::Int)
    @boundscheck checkbounds(A, i)
    @inbounds for j in 1:length(A.x)
        x = A.x[j]
        i -= length(x)
        if i <= 0
            return x[firstindex(x) + length(x) + i - 1]
        end
    end
    throw(BoundsError(A, i))
end

"""
    getindex(A::ArrayPartition, i::Colon, j, js...)

Returns the entry at index `j, js...` of every partition of `A`.
Requires at least one index after the colon so that `A[:]` keeps the
flattening `getindex(::ArrayPartition, ::Colon)` method.
"""
Base.@propagate_inbounds function Base.getindex(A::ArrayPartition, i::Colon, j, js...)
    return getindex.(A.x, (j, js...))
end

"""
    getindex(A::ArrayPartition, ::Colon)

Returns a vector with all elements of array partition `A`.
"""
Base.getindex(A::ArrayPartition{T, S}, ::Colon) where {T, S} = T[a for a in Chain(A.x)]

Base.@propagate_inbounds function Base.setindex!(A::ArrayPartition, v, i::Int)
    @boundscheck checkbounds(A, i)
    return @inbounds for j in 1:length(A.x)
        x = A.x[j]
        i -= length(x)
        if i <= 0
            x[firstindex(x) + length(x) + i - 1] = v
            break
        end
    end
end

# workaround for https://github.com/SciML/RecursiveArrayTools.jl/issues/49
function Base._unsafe_getindex(
        ::IndexStyle, A::ArrayPartition,
        I::Vararg{Union{Real, AbstractArray}, N}
    ) where {N}
    # This is specifically not inlined to prevent excessive allocations in type unstable code
    shape = Base.index_shape(I...)
    dest = similar(A.x[1], shape)
    Base._unsafe_getindex!(dest, A, I...) # usually a generated function, don't allow it to impact inference result
    return dest
end

function Base._maybe_reshape(
        ::IndexCartesian,
        A::ArrayPartition,
        I::Vararg{Union{Real, AbstractArray}, N}
    ) where {N}
    return Vector(A)
end

## recursive methods

function recursivecopy!(A::ArrayPartition, B::ArrayPartition)
    for (a, b) in zip(A.x, B.x)
        recursivecopy!(a, b)
    end
    return
end
recursivecopy(A::ArrayPartition) = ArrayPartition(copy.(A.x))

function recursivecopy(
        A::ArrayPartition{
            T, S,
        }
    ) where {T, S <: Tuple{Vararg{AbstractVectorOfArray}}}
    return ArrayPartition(map(recursivecopy, A.x))
end

function recursivecopy!(
        A::ArrayPartition{T, S},
        B::ArrayPartition{T, S}
    ) where {T, S <: Tuple{Vararg{AbstractVectorOfArray}}}
    for i in eachindex(A.x, B.x)
        recursivecopy!(A.x[i], B.x[i])
    end
    return A
end

function recursivecopyto!(A::ArrayPartition, B::ArrayPartition)
    for (a, b) in zip(A.x, B.x)
        recursivecopyto!(a, b)
    end
    return A
end

function recursivecopyto!(
        A::ArrayPartition{T, S},
        B::ArrayPartition{T, S}
    ) where {T, S <: Tuple{Vararg{AbstractVectorOfArray}}}
    for i in eachindex(A.x, B.x)
        recursivecopyto!(A.x[i], B.x[i])
    end
    return A
end

function recursive_mean(A::ArrayPartition)
    n = npartitions(A)
    if n == 0
        return zero(eltype(A))
    end
    total = recursive_mean(A.x[1])
    for i in 2:n
        total += recursive_mean(A.x[i])
    end
    return total / n
end

# note: consider only first partition for recursive one and eltype
recursive_one(A::ArrayPartition) = recursive_one(first(A.x))
recursive_eltype(A::ArrayPartition) = recursive_eltype(first(A.x))

## iteration

Base.iterate(A::ArrayPartition) = iterate(Chain(A.x))
Base.iterate(A::ArrayPartition, state) = iterate(Chain(A.x), state)

Base.length(A::ArrayPartition) = sum(broadcast(length, A.x); init = 0)
Base.size(A::ArrayPartition) = (length(A),)

# redefine first and last to avoid slow and not type-stable indexing
Base.first(A::ArrayPartition) = first(first(A.x))
Base.last(A::ArrayPartition) = last(last(A.x))

## display
Base.summary(A::ArrayPartition) = string(typeof(A), " with arrays:")
Base.show(io::IO, m::MIME"text/plain", A::ArrayPartition) = show(io, m, A.x)

## broadcasting

struct ArrayPartitionStyle{Style <: Broadcast.BroadcastStyle} <:
    Broadcast.AbstractArrayStyle{Any} end
ArrayPartitionStyle(::S) where {S} = ArrayPartitionStyle{S}()
ArrayPartitionStyle(::S, ::Val{N}) where {S, N} = ArrayPartitionStyle(S(Val(N)))
function ArrayPartitionStyle(::Val{N}) where {N}
    return ArrayPartitionStyle{Broadcast.DefaultArrayStyle{N}}()
end

# promotion rules
@inline function Broadcast.BroadcastStyle(
        ::ArrayPartitionStyle{AStyle},
        ::ArrayPartitionStyle{BStyle}
    ) where {
        AStyle,
        BStyle,
    }
    return ArrayPartitionStyle(Broadcast.BroadcastStyle(AStyle(), BStyle()))
end
function Broadcast.BroadcastStyle(
        ::ArrayPartitionStyle{Style},
        ::Broadcast.DefaultArrayStyle{0}
    ) where {
        Style <:
        Broadcast.BroadcastStyle,
    }
    return ArrayPartitionStyle{Style}()
end
function Broadcast.BroadcastStyle(
        ::ArrayPartitionStyle,
        ::Broadcast.DefaultArrayStyle{N}
    ) where {N}
    return Broadcast.DefaultArrayStyle{N}()
end

combine_styles(::Type{Tuple{}}) = Broadcast.DefaultArrayStyle{0}()
function combine_styles(::Type{T}) where {T}
    return Broadcast.result_style(
        Broadcast.BroadcastStyle(T.parameters[1]),
        combine_styles(Tuple{Base.tail((T.parameters...,))...})
    )
end

function Broadcast.BroadcastStyle(::Type{ArrayPartition{T, S}}) where {T, S}
    Style = combine_styles(S)
    return ArrayPartitionStyle(Style)
end

@inline function Base.copy(
        bc::Broadcast.Broadcasted{
            ArrayPartitionStyle{Style},
        }
    ) where {
        Style,
    }
    N = npartitions(bc)
    @inline function f(i)
        return copy(Broadcast.instantiate(unpack(bc, i)))
    end
    return ArrayPartition(f, N)
end

# Whether every partition of an ArrayPartition, or every ArrayPartition argument of a
# Broadcasted tree, has the same partition type. A type-level check so it constant-folds.
@inline function _homog_ap(::ArrayPartition{T, S}) where {T, S}
    # `fieldcount` throws for a tuple type of indefinite length such as `Tuple`
    isconcretetype(S) || return false
    return fieldcount(S) == 0 || S <: NTuple{fieldcount(S), fieldtype(S, 1)}
end
@inline _homog_ap(bc::Broadcast.Broadcasted) = _homog_ap_args(bc.args)
@inline _homog_ap(x) = true
@inline _homog_ap_args(args::Tuple) = _homog_ap(first(args)) && _homog_ap_args(Base.tail(args))
@inline _homog_ap_args(::Tuple{}) = true

@inline function Base.copyto!(
        dest::ArrayPartition,
        bc::Broadcast.Broadcasted{ArrayPartitionStyle{Style}}
    ) where {Style}
    N = npartitions(dest, bc)
    # If dest and every ArrayPartition argument share a single partition type, use a
    # for-loop; otherwise unroll into an ntuple so each partition's type is known.
    if _homog_ap(dest) && _homog_ap(bc)
        @inbounds for i in 1:N
            copyto!(dest.x[i], Broadcast.instantiate(unpack(bc, i)))
        end
    else
        # Fall back to original implementation for complex broadcasts
        @inline function f(i)
            return copyto!(dest.x[i], Broadcast.instantiate(unpack(bc, i)))
        end
        ntuple(f, Val(N))
    end
    return dest
end

## broadcasting utils

"""
    npartitions(A...)

Retrieve number of partitions of `ArrayPartitions` in `A...`, or throw an error if there are
`ArrayPartitions` with a different number of partitions.
"""
npartitions(A) = 0
npartitions(A::ArrayPartition) = length(A.x)
npartitions(bc::Broadcast.Broadcasted) = _npartitions(bc.args)
npartitions(A, Bs...) = common_number(npartitions(A), _npartitions(Bs))

@inline function _npartitions(args::Tuple)
    return common_number(npartitions(args[1]), _npartitions(Base.tail(args)))
end
_npartitions(args::Tuple{Any}) = npartitions(args[1])
_npartitions(args::Tuple{}) = 0

# drop axes because it is easier to recompute
@inline function unpack(bc::Broadcast.Broadcasted{Style}, i) where {Style}
    return Broadcast.Broadcasted(bc.f, unpack_args(i, bc.args))
end
@inline function unpack(
        bc::Broadcast.Broadcasted{ArrayPartitionStyle{Style}},
        i
    ) where {Style}
    return Broadcast.Broadcasted(bc.f, unpack_args(i, bc.args))
end
@inline function unpack(
        bc::Broadcast.Broadcasted{Style},
        i
    ) where {Style <: Broadcast.DefaultArrayStyle}
    return Broadcast.Broadcasted{Style}(bc.f, unpack_args(i, bc.args))
end
@inline function unpack(
        bc::Broadcast.Broadcasted{ArrayPartitionStyle{Style}},
        i
    ) where {Style <: Broadcast.DefaultArrayStyle}
    unpacked = Broadcast.Broadcasted(bc.f, unpack_args(i, bc.args))
    # The outer style describes all siblings. A nested partition needs its own style.
    return unpacked.style isa ArrayPartitionStyle ? unpacked :
        Broadcast.Broadcasted{Style}(unpacked.f, unpacked.args)
end
@inline unpack(x, ::Any) = x
@inline unpack(x::ArrayPartition, i) = x.x[i]

@inline function unpack_args(i, args::Tuple)
    return (unpack(args[1], i), unpack_args(i, Base.tail(args))...)
end
@inline unpack_args(i, args::Tuple{Any}) = (unpack(args[1], i),)
unpack_args(::Any, args::Tuple{}) = ()

## utils
function common_number(a, b)
    return a == 0 ? b :
        (
            b == 0 ? a :
            (
                a == b ? a :
                throw(DimensionMismatch("number of partitions must be equal"))
            )
        )
end

## Linear Algebra

const PartitionNormReal = Union{Integer, Rational, Float16, Float32, Float64, BigFloat}
const PartitionNormNumber = Union{PartitionNormReal, Complex{<:PartitionNormReal}}

_is_gpu_partition(x) = x isa GPUArraysCore.AnyGPUArray
_is_gpu_partition(x::ArrayPartition) = any(_is_gpu_partition, x.x)

_host_partition(x) = x
_host_partition(x::GPUArraysCore.AnyGPUArray) = Array(x)
function _host_partition(x::ArrayPartition{T}) where {T}
    parts = map(_host_partition, x.x)
    return ArrayPartition{T, typeof(parts)}(parts)
end

_partition_leaves(x) = (x,)
_partition_leaves(x::ArrayPartition) =
    mapreduce(_partition_leaves, (a, b) -> (a..., b...), x.x; init = ())

_partition_pow(v, q) = isone(q) ? v : q == 2 ? abs2(v) : v^q
_partition_root(v, q) = isone(q) ? v : q == 2 ? sqrt(v) : v^inv(q)

# Each leaf is summarized as `(scale, sum((abs(v) / scale)^p))` in a type its storage
# supports, so a narrow leaf cannot overflow before the host combines the summaries.
function _partition_norm_summary(x, ::Type{W}, p) where {W}
    S = real(W)
    magnitude(v) = abs(convert(W, v))
    pick = p > 0 ? max : min
    identity = p > 0 ? zero(S) : S(Inf)
    isempty(x) && return (identity, zero(S))
    scale = mapreduce(magnitude, pick, x; init = identity)
    (iszero(scale) || !isfinite(scale) || isinf(p)) && return (scale, zero(scale))
    q = convert(S, p)
    sums = mapreduce(v -> _partition_pow(magnitude(v) / scale, q), +, x; init = zero(scale))
    return (scale, sums)
end

_partition_leaf_worktype(x) =
    promote_type(_is_gpu_partition(x) ? Float32 : Float64, float(eltype(x)))

function _partition_norm_abs_sum(x, ::Type{W}) where {W}
    init = zero(real(W))
    isempty(x) && return init
    return mapreduce(v -> abs(convert(W, v)), +, x; init)
end

_partition_norm_sum(partials, ::Type{W}) where {W} = sum(s -> convert(W, s), partials)

function _partition_norm_combine(summaries, p, ::Type{W}) where {W}
    scale = mapreduce(s -> convert(W, first(s)), p > 0 ? max : min, summaries)
    (iszero(scale) || !isfinite(scale) || isinf(p)) && return scale
    q = convert(W, p)
    sums = sum(s -> last(s) * _partition_pow(first(s) / scale, q), summaries)
    return scale * _partition_root(sums, q)
end

function _partition_norm(parts, p)
    R = real(promote_type(map(x -> float(eltype(x)), parts)...))
    return _partition_norm(parts, p, R)
end

function _partition_norm(parts, p, ::Type{R}) where {R}
    worktypes = map(x -> promote_type(_partition_leaf_worktype(x), R), parts)
    # GPU backends do not share a common interface for wider arithmetic.
    parts = map(parts, worktypes) do x, W
        return W === _partition_leaf_worktype(x) ? x : _host_partition(x)
    end
    if isone(p)
        partials = map((x, W) -> _partition_norm_abs_sum(x, W), parts, worktypes)
        if all(isfinite, partials)
            W = promote_type(map(typeof, partials)...)
            return convert(R, _partition_norm_sum(partials, W))
        end
    end
    summaries = map((x, W) -> _partition_norm_summary(x, W, p), parts, worktypes)
    W = promote_type(map(s -> typeof(first(s)), summaries)...)
    return convert(R, _partition_norm_combine(summaries, p, W))
end

function _partition_norm_supported(parts)
    return all(parts) do x
        T = eltype(x)
        isconcretetype(T) && T <: PartitionNormNumber
    end
end

function _gpu_partition_norm(A, p)
    isempty(A) && return float(norm(zero(eltype(A))))
    if p isa Union{PartitionNormReal, Irrational} && (p >= 1 || p < -1)
        parts = _partition_leaves(A)
        if _partition_norm_supported(parts)
            return _partition_norm(parts, p)
        end
        nonempty = filter(!isempty, parts)
        if _partition_norm_supported(nonempty)
            return _partition_norm(nonempty, p)
        end
    end
    return invoke(norm, Tuple{Any, Real}, _host_partition(A), p)
end

_has_empty_norm_leaf(x) = isempty(x)
_has_empty_norm_leaf(x::ArrayPartition) = any(_has_empty_norm_leaf, x.x)

Base.@constprop :aggressive @noinline function _cpu_norm_empty_blocks(A, p)
    isempty(A) && return float(norm(zero(eltype(A))))
    parts = _partition_leaves(A)
    if p isa Union{PartitionNormReal, Irrational} && (p >= 1 || p < -1) &&
            _partition_norm_supported(parts)
        return _partition_norm(parts, p)
    end
    nonempty = ArrayPartition(filter(!isempty, parts))
    return invoke(norm, Tuple{Any, Real}, nonempty, p)
end

# LinearAlgebra can start directly in the first block when all blocks are nonempty.
struct NonemptyPartitionNormInput{A <: ArrayPartition}
    partition::A
end

Base.length(A::NonemptyPartitionNormInput) = length(A.partition)
Base.isempty(::NonemptyPartitionNormInput) = false
Base.eltype(A::NonemptyPartitionNormInput) = eltype(A.partition)
Base.mapreduce(f, op, A::NonemptyPartitionNormInput) = mapreduce(f, op, A.partition)

function Base.iterate(A::NonemptyPartitionNormInput)
    value, state = iterate(first(A.partition.x))::Tuple
    return value, (1, state)
end

Base.iterate(A::NonemptyPartitionNormInput, state) = iterate(A.partition, state)

_nonempty_norm_input(A) = A
function _nonempty_norm_input(
        A::ArrayPartition{
            <:Any, <:Tuple{
                Array{<:Union{Float32, Float64}}, Vararg{Array{<:Union{Float32, Float64}}},
            },
        }
    )
    return NonemptyPartitionNormInput(A)
end

function LinearAlgebra.norm(A::ArrayPartition)
    _is_gpu_partition(A) && return _gpu_partition_norm(A, 2)
    _has_empty_norm_leaf(A) && return _cpu_norm_empty_blocks(A, 2)
    # Older compilers box elements when iterating across heterogeneous CPU blocks.
    @static if VERSION < v"1.12"
        parts = _partition_leaves(A)
        if _partition_norm_supported(parts) && !all(x -> eltype(x) === eltype(first(parts)), parts)
            return _partition_norm(parts, 2)
        end
        return invoke(norm, Tuple{Any, Real}, _nonempty_norm_input(A), 2)
    else
        return invoke(norm, Tuple{Any}, _nonempty_norm_input(A))
    end
end

Base.@constprop :aggressive function LinearAlgebra.norm(A::ArrayPartition, p::Real)
    p == 2 && return norm(A)
    _is_gpu_partition(A) && return _gpu_partition_norm(A, p)
    _has_empty_norm_leaf(A) && return _cpu_norm_empty_blocks(A, p)
    return invoke(norm, Tuple{Any, Real}, _nonempty_norm_input(A), p)
end

function LinearAlgebra.dot(A::ArrayPartition{T}, B::ArrayPartition) where {T}
    if !any(_is_gpu_partition, A.x) && !any(_is_gpu_partition, B.x)
        # Preserve the scalar products and accumulation order of the flattened vector.
        return invoke(dot, Tuple{AbstractArray, AbstractArray}, A, B)
    end

    lx = length(A)
    ly = length(B)
    lx == ly || throw(
        DimensionMismatch(
            "first array has length $lx which does not match the length of the second, $ly."
        )
    )
    isempty(A) && return zero(dot(zero(eltype(A)), zero(eltype(B))))

    a = filter(!isempty, A.x)
    b = filter(!isempty, B.x)
    if T <: Union{Float32, Float64, ComplexF32, ComplexF64} && length(a) == length(b) &&
            all(
            map(a, b) do x, y
                x isa GPUArraysCore.AbstractGPUArray{T} &&
                    y isa typeof(x) && length(x) == length(y)
            end
        )
        result = mapreduce(((x, y),) -> dot(vec(x), vec(y)), +, zip(a, b))
        isfinite(result) && return result
    end

    return invoke(dot, Tuple{AbstractArray, AbstractArray}, _host_partition(A), _host_partition(B))
end

function ArrayInterface.zeromatrix(A::ArrayPartition)
    # Use foldl with explicit init to preserve array type (important for GPU arrays)
    # Starting with vec of first element ensures the result type matches the input
    vecs = vec.(A.x)
    rest = Base.tail(vecs)
    x = isempty(rest) ? vecs[1] : foldl(vcat, rest; init = vecs[1])
    return x .* x' .* false
end

function _ldiv_array_partition!(A, b::ArrayPartition)
    x = ldiv!(A, Array(b))
    return copyto!(b, x)
end

LinearAlgebra.ldiv!(A::LinearAlgebra.QR, b::ArrayPartition) =
    _ldiv_array_partition!(A, b)

LinearAlgebra.ldiv!(
    A::LinearAlgebra.SVD{T, Tr, M}, b::ArrayPartition
) where {T, Tr, M <: AbstractArray{T}} = _ldiv_array_partition!(A, b)

function LinearAlgebra.ldiv!(
        A::LinearAlgebra.QRPivoted{T, <:StridedMatrix{T}, <:AbstractVector{T}},
        b::ArrayPartition{T}
    ) where {T <: Union{Float32, Float64, ComplexF64, ComplexF32}}
    x = ldiv!(A, Array(b))
    return copyto!(b, x)
end

function LinearAlgebra.ldiv!(
        A::LinearAlgebra.QRCompactWY{T, M, C},
        b::ArrayPartition
    ) where {
        T <: Union{Float32, Float64, ComplexF64, ComplexF32},
        M <: AbstractMatrix{T},
        C <: AbstractMatrix{T},
    }
    (x = ldiv!(A, Array(b)); copyto!(b, x))
end

for type in [LU, LU{T, Tridiagonal{T, V}} where {T, V}]
    @eval function LinearAlgebra.ldiv!(A::$type, b::ArrayPartition)
        LinearAlgebra._ipiv_rows!(A, 1:length(A.ipiv), b)
        ldiv!(UpperTriangular(A.factors), ldiv!(UnitLowerTriangular(A.factors), b))
        return b
    end
end

# block matrix indexing
@inbounds function getblock(A, lens, i, j)
    ii1 = i == 1 ? 0 : sum(ii -> lens[ii], 1:(i - 1))
    jj1 = j == 1 ? 0 : sum(ii -> lens[ii], 1:(j - 1))
    ij1 = CartesianIndex(ii1, jj1)
    cc1 = CartesianIndex((1, 1))
    inc = CartesianIndex(lens[i], lens[j])
    return @view A[(ij1 + cc1):(ij1 + inc)]
end
# fast ldiv for UpperTriangular and UnitLowerTriangular
# [U11  U12  U13]   [ b1 ]
# [ 0   U22  U23] \ [ b2 ]
# [ 0    0   U33]   [ b3 ]
for basetype in [UnitUpperTriangular, UpperTriangular, UnitLowerTriangular, LowerTriangular]
    for type in [
            basetype, basetype{T, <:Adjoint{T}} where {T},
            basetype{T, <:Transpose{T}} where {T},
        ]
        j_iter, i_iter = if basetype <: UnitUpperTriangular || basetype <: UpperTriangular
            (:(n:-1:1), :((j - 1):-1:1))
        else
            (:(1:n), :((j + 1):n))
        end
        @eval function LinearAlgebra.ldiv!(A::$type, bb::ArrayPartition)
            A = A.data
            n = npartitions(bb)
            b = bb.x
            lens = map(length, b)
            @inbounds for j in $j_iter
                Ajj = $basetype(getblock(A, lens, j, j))
                xj = ldiv!(Ajj, vec(b[j]))
                for i in $i_iter
                    Aij = getblock(A, lens, i, j)
                    # bi = -Aij * xj + bi
                    mul!(vec(b[i]), Aij, xj, -1, true)
                end
            end
            return bb
        end
    end
end

# TODO: optimize
function LinearAlgebra._ipiv_rows!(A::LU, order::OrdinalRange, B::ArrayPartition)
    for i in order
        if i != A.ipiv[i]
            LinearAlgebra._swap_rows!(B, i, A.ipiv[i])
        end
    end
    return B
end
function LinearAlgebra._swap_rows!(B::ArrayPartition, i::Integer, j::Integer)
    B[i], B[j] = B[j], B[i]
    return B
end

# linalg mul! overloads for ArrayPartition
function LinearAlgebra.mul!(C::ArrayPartition, A::ArrayPartition, B::AbstractArray)
    if length(C.x) != length(A.x)
        throw(DimensionMismatch("Length of C, $(length(C.x)), does not match length of A, $(length(A.x))"))
    end

    for index in 1:length(C.x)
        mul!(C.x[index], A.x[index], B)
    end
    return C
end

function LinearAlgebra.mul!(C::ArrayPartition, A::ArrayPartition, B::ArrayPartition)
    if length(C.x) != length(A.x)
        throw(DimensionMismatch("Length of C, $(length(C.x)), does not match length of A, $(length(B.x))"))
    end
    if length(A.x) != length(B.x)
        throw(DimensionMismatch("Length of A, $(length(A.x)), does not match length of B, $(length(B.x))"))
    end

    for index in 1:length(C.x)
        mul!(C.x[index], A.x[index], B.x[index])
    end
    return C
end

function Base.convert(
        ::Type{ArrayPartition{T, S}},
        A::ArrayPartition{<:Any, <:NTuple{N, Any}}
    ) where {
        N, T,
        S <:
        NTuple{N, Any},
    }
    return ArrayPartition{T, S}(
        ntuple(
            (@inline i -> convert(S.parameters[i], A.x[i])),
            Val(N)
        )
    )
end

@generated function Base.length(
        ::Type{
            <:ArrayPartition{F, T},
        }
    ) where {
        F, N,
        T <: NTuple{
            N,
            StaticArraysCore.StaticArray,
        },
    }
    sum_expr = Expr(:call, :+)
    for param in T.parameters
        push!(sum_expr.args, :(length($param)))
    end
    return sum_expr
end

function Adapt.adapt_structure(to, ap::ArrayPartition)
    return ArrayPartition(map(x -> Adapt.adapt(to, x), ap.x)...)
end

"""
    AP

Shorthand constructor marker for `ArrayPartition`. Load
`RecursiveArrayToolsShorthandConstructors` to enable `AP[parts...]` syntax.

# Examples

```julia
using RecursiveArrayToolsShorthandConstructors
A = AP[[1, 2], [3.0, 4.0]]
A == ArrayPartition([1, 2], [3.0, 4.0])
```
"""
struct AP end
