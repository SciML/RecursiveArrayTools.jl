"""
    ArrayPartition(parts...)

Wrap arrays with potentially different types as one linear `AbstractVector`. Indexing
traverses the partitions in order, while broadcasting operates partition-by-partition
without losing the individual array types.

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
        if _partition_mightalias(A, src)
            # A write to one partition can overwrite a later source chunk.
            src = copy(src)
        end
        if A.x isa Tuple{Vararg{Array}} && src.x isa Tuple{Vararg{Array}}
            _copy_partition_chunks!(A.x, src.x)
        else
            cnt = 0
            for x in A.x
                for k in eachindex(x)
                    cnt += 1
                    x[k] = src[cnt]
                end
            end
        end
    end
    return A
end

function _partition_mightalias(dest, src)
    if dest isa ArrayPartition
        for d in dest.x
            _partition_mightalias(d, src) && return true
        end
        return false
    elseif src isa ArrayPartition
        for s in src.x
            _partition_mightalias(dest, s) && return true
        end
        return false
    end
    return Base.mightalias(dest, src)
end

function _copy_partition_chunks!(dest, src)
    sidx, soff = 1, 1
    for d in dest
        doff = 1
        while doff <= length(d)
            s = src[sidx]
            if soff > length(s)
                sidx += 1
                soff = 1
                continue
            end
            n = min(length(d) - doff, length(s) - soff) + 1
            if isbitstype(eltype(s))
                copyto!(d, doff, s, soff, n)
            else
                # Reading each element preserves UndefRefError for unassigned slots.
                for i in 0:(n - 1)
                    d[doff + i] = s[soff + i]
                end
            end
            doff += n
            soff += n
        end
    end
    return nothing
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

@inline function _mapreduce_bc_homog(f, op, unpack_fn, bc, N::Int, init)
    if N == 0
        return init isa Base._InitialValue ?
            throw(ArgumentError("reducing over an empty collection of unknown element type is not allowed; supply an `init` value")) :
            init
    end
    acc = init
    @inbounds for i in 1:N
        part = Broadcast.instantiate(unpack_fn(bc, i))
        iszero(length(part)) && continue
        val = mapreduce(f, op, part)
        acc = acc isa Base._InitialValue ? val : op(acc, val)
    end
    if acc isa Base._InitialValue
        return mapreduce(f, op, Broadcast.instantiate(unpack_fn(bc, 1)))
    end
    return acc
end

@inline function _mapreduce_bc_unrolled(
        f, op, unpack_fn, bc, acc, ::Val{I}, ::Val{N}
    ) where {I, N}
    part = Broadcast.instantiate(unpack_fn(bc, I))
    acc_next = if iszero(length(part))
        acc
    else
        val = mapreduce(f, op, part)
        acc isa Base._InitialValue ? val : op(acc, val)
    end
    if I == N
        return acc_next isa Base._InitialValue ?
            mapreduce(f, op, Broadcast.instantiate(unpack_fn(bc, 1))) : acc_next
    end
    return _mapreduce_bc_unrolled(f, op, unpack_fn, bc, acc_next, Val(I + 1), Val(N))
end

@inline function _mapreduce_broadcasted_partitions(f, op, bc, init)
    N = npartitions(bc)
    if N == 0
        return init isa Base._InitialValue ?
            throw(ArgumentError("reducing over an empty collection of unknown element type is not allowed; supply an `init` value")) :
            init
    elseif _homog_ap(bc)
        return _mapreduce_bc_homog(f, op, unpack, bc, N, init)
    else
        return _mapreduce_bc_unrolled(f, op, unpack, bc, init, Val(1), Val(N))
    end
end

@inline function Base.mapreduce(
        f, op, bc::Broadcast.Broadcasted{ArrayPartitionStyle{Style}};
        dims = :, init = Base._InitialValue()
    ) where {Style}
    if !(dims isa Colon)
        return mapreduce(f, op, copy(bc); dims, init)
    end
    return _mapreduce_broadcasted_partitions(f, op, bc, init)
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

# Level-1 operations. The generic LinearAlgebra methods index the whole ArrayPartition, which
# searches for the partition on every access, so run them on one partition at a time.
# `@invoke` keeps their arithmetic and element order, which BLAS methods do not share.
# Only `Array` partitions: other arrays may iterate `eachindex` in another order than their
# linear indices. Only plain value coefficients: anything else (even an isbits type holding a
# pointer) could read the destination, and the generic methods check for zero only once.
const ArrayPartitionOfArrays = ArrayPartition{<:Any, <:Tuple{Array, Vararg{Array}}}

const _ValueCoefficient = Union{
    Float16, Float32, Float64, ComplexF16, ComplexF32, ComplexF64,
    Bool, Int8, Int16, Int32, Int64, Int128, UInt8, UInt16, UInt32, UInt64, UInt128,
}

@inline function _foreach_partition(f::F, A::ArrayPartition, Bs::ArrayPartition...) where {F}
    if _homog_ap(A) && _homog_ap_args(Bs)
        for i in 1:npartitions(A)
            f(A.x[i], map(B -> B.x[i], Bs)...)
        end
    else
        # `map` keeps each partition's type known. Without `@noinline`, every partition would
        # compile its own copy of the loop in `f`, even where the types repeat.
        map((parts...) -> (@noinline f(parts...); nothing), A.x, map(B -> B.x, Bs)...)
    end
    return nothing
end

@inline function _same_partition_lengths(x::ArrayPartition, y::ArrayPartition)
    npartitions(x) == npartitions(y) || return false
    if _homog_ap(x) && _homog_ap(y)
        return all(i -> length(x.x[i]) == length(y.x[i]), 1:npartitions(x))
    end
    return map(length, x.x) == map(length, y.x)
end

function LinearAlgebra.axpy!(
        α::Number, x::ArrayPartitionOfArrays, y::ArrayPartitionOfArrays
    )
    if !(α isa _ValueCoefficient && _same_partition_lengths(x, y))
        return @noinline @invoke LinearAlgebra.axpy!(α::Any, x::AbstractArray, y::AbstractArray)
    end
    _foreach_partition(x, y) do xi, yi
        @invoke LinearAlgebra.axpy!(α::Any, xi::AbstractArray, yi::AbstractArray)
    end
    return y
end

function LinearAlgebra.axpby!(
        α::Number, x::ArrayPartitionOfArrays, β::Number, y::ArrayPartitionOfArrays
    )
    if !(α isa _ValueCoefficient && β isa _ValueCoefficient && _same_partition_lengths(x, y))
        return @noinline @invoke LinearAlgebra.axpby!(α::Any, x::AbstractArray, β::Any, y::AbstractArray)
    end
    _foreach_partition(x, y) do xi, yi
        @invoke LinearAlgebra.axpby!(α::Any, xi::AbstractArray, β::Any, yi::AbstractArray)
    end
    return y
end

function LinearAlgebra.rmul!(X::ArrayPartitionOfArrays, s::Number)
    s isa _ValueCoefficient || return @noinline @invoke LinearAlgebra.rmul!(X::AbstractArray, s::Number)
    _foreach_partition(Xi -> @invoke(LinearAlgebra.rmul!(Xi::AbstractArray, s::Number)), X)
    return X
end

function LinearAlgebra.lmul!(s::Number, X::ArrayPartitionOfArrays)
    s isa _ValueCoefficient || return @noinline @invoke LinearAlgebra.lmul!(s::Number, X::AbstractArray)
    _foreach_partition(Xi -> @invoke(LinearAlgebra.lmul!(s::Number, Xi::AbstractArray)), X)
    return X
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

# Optimized partition-level any/all for ArrayPartition lives in
# RecursiveArrayToolsArrayPartitionAnyAll to avoid ~780 invalidations.
# Without the extension, any/all uses the AbstractArray element-by-element
# fallback, which triggers scalar indexing errors on GPU arrays.
# Load the subpackage to fix:
#     using RecursiveArrayToolsArrayPartitionAnyAll
