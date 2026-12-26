# Based on code from M. Bauman Stackexchange answer + Gitter discussion

"""
    VectorOfArray(u::AbstractVector)

Wrap a collection of equally shaped or ragged arrays as one column-major `AbstractArray`
without materializing a dense concatenation. The last index selects an inner array:
`A[j, i]` accesses component `j` of `A.u[i]`, while `A.u[i]` returns the stored
array itself.

# Arguments

- `u`: an indexable collection of inner arrays. The first inner array determines
  the element type and dimensionality; later arrays may be ragged in size.

# Returns

A mutable `VectorOfArray` with `size(A) == (size(A.u[1])..., length(A.u))` for
rectangular input. Ragged input is represented by the maximum inner size and
reads outside an inner array as zero.

# Notes

`VectorOfArray` implements the `AbstractArray` interface. Use `A.u[i]` or
`A[:, i]` to access an inner array; linear indexing `A[i]` accesses scalar
elements in column-major order.

# Fields

- `u`: the collection of stored arrays.

# Examples

```julia
A = VectorOfArray([[1, 2], [3, 4]])
size(A) == (2, 2)
A[2, 1] == 2
Array(A) == [1 3; 2 4]
```
"""
mutable struct VectorOfArray{T, N, A} <: AbstractVectorOfArray{T, N, A}
    u::A # A <: AbstractArray{<: AbstractArray{T, N - 1}}
end
# VectorOfArray with an added series for time

"""
    DiffEqArray(u::AbstractVector, t::AbstractVector; kwargs...)

Wrap saved state arrays `u` and matching time points `t` as an `AbstractDiffEqArray`.
The result supports the `VectorOfArray` interface and stores metadata used for symbolic
indexing, interpolation, and plotting.

# Arguments

- `u`: an indexable collection of saved state arrays.
- `t`: the time values corresponding to the entries of `u`.

# Keyword Arguments

- `discretes`: discrete parameter timeseries, or `nothing`.
- `variables`: variable symbols used to construct symbolic-indexing metadata.
- `parameters`: parameter symbols used to construct symbolic-indexing metadata.
- `independent_variables`: independent-variable symbols used to construct
  symbolic-indexing metadata.
- `interp`: an interpolation object called as `interp(t, idxs, deriv, p, continuity)`.
- `dense`: whether dense interpolation is available.

# Returns

A mutable `DiffEqArray` with the saved states, times, parameters, and symbolic
indexing metadata. Positional overloads additionally accept `p` and `sys` when
those objects have already been constructed.

# Fields

- `u`: the saved state arrays.
- `t`: the time corresponding to each entry of `u`.
- `p`: parameter values associated with the solution.
- `sys`: symbolic indexing metadata.
- `discretes`: discrete parameter timeseries, or `nothing`.
- `interp`: interpolation object for dense output, or `nothing`.
- `dense`: whether dense interpolation is available.

# Examples

```julia
t = [0.0, 0.5, 1.0]
u = [[sin(ti), cos(ti)] for ti in t]
A = DiffEqArray(u, t)
A[1, :] == sin.(t)
```
"""
mutable struct DiffEqArray{
        T, N, A, B, F, S, D <: Union{Nothing, ParameterTimeseriesCollection}, I,
    } <:
    AbstractDiffEqArray{T, N, A}
    u::A # A <: AbstractVector{<: AbstractArray{T, N - 1}}
    t::B
    p::F
    sys::S
    discretes::D
    interp::I
    dense::Bool
end
### Abstract Interface

"""
    AllObserved()

Sentinel used by symbolic indexing implementations to request all observed variables from
an `AbstractDiffEqArray`. This is a developer interface for packages extending symbolic
indexing.
"""
struct AllObserved
end

function Base.Array(
        VA::AbstractVectorOfArray{
            T,
            N,
            A,
        }
    ) where {
        T, N,
        A <: AbstractVector{
            <:AbstractVector,
        },
    }
    if allequal(length.(VA.u))
        return reduce(hcat, VA.u)
    else
        # Ragged: zero-padded
        s = size(VA)
        result = zeros(T, s)
        for j in 1:length(VA.u)
            u_j = VA.u[j]
            for i in 1:length(u_j)
                result[i, j] = u_j[i]
            end
        end
        return result
    end
end
function Base.Array(
        VA::AbstractVectorOfArray{
            T,
            N,
            A,
        }
    ) where {
        T, N,
        A <:
        AbstractVector{<:Number},
    }
    return VA.u
end
function Base.Matrix(
        VA::AbstractVectorOfArray{
            T,
            N,
            A,
        }
    ) where {
        T, N,
        A <: AbstractVector{
            <:AbstractVector,
        },
    }
    return reduce(hcat, VA.u)
end
function Base.Matrix(
        VA::AbstractVectorOfArray{
            T,
            N,
            A,
        }
    ) where {
        T, N,
        A <:
        AbstractVector{<:Number},
    }
    return Matrix(VA.u)
end
function Base.Vector(
        VA::AbstractVectorOfArray{
            T,
            N,
            A,
        }
    ) where {
        T, N,
        A <: AbstractVector{
            <:AbstractVector,
        },
    }
    return vec(reduce(hcat, VA.u))
end
function Base.Vector(
        VA::AbstractVectorOfArray{
            T,
            N,
            A,
        }
    ) where {
        T, N,
        A <:
        AbstractVector{<:Number},
    }
    return VA.u
end
function Base.Array(VA::AbstractVectorOfArray{T, N}) where {T, N}
    if allequal(size.(VA.u))
        vecs = vec.(VA.u)
        return Array(reshape(reduce(hcat, vecs), size(VA.u[1])..., length(VA.u)))
    else
        # Ragged: create zero-padded dense array
        s = size(VA)
        result = zeros(T, s)
        for j in 1:length(VA.u)
            u_j = VA.u[j]
            for ci in CartesianIndices(size(u_j))
                result[ci, j] = u_j[ci]
            end
        end
        return result
    end
end
function Base.Array{U}(VA::AbstractVectorOfArray{T, N}) where {U, T, N}
    if allequal(size.(VA.u))
        vecs = vec.(VA.u)
        return Array{U}(reshape(reduce(hcat, vecs), size(VA.u[1])..., length(VA.u)))
    else
        s = size(VA)
        result = zeros(U, s)
        for j in 1:length(VA.u)
            u_j = VA.u[j]
            for ci in CartesianIndices(size(u_j))
                result[ci, j] = U(u_j[ci])
            end
        end
        return result
    end
end


function Adapt.adapt_structure(to, VA::AbstractVectorOfArray)
    return VectorOfArray(Adapt.adapt.((to,), VA.u))
end

function Adapt.adapt_structure(to, VA::AbstractDiffEqArray)
    return DiffEqArray(Adapt.adapt.((to,), VA.u), Adapt.adapt(to, VA.t))
end

function VectorOfArray(vec::AbstractVector{T}, ::NTuple{N}) where {T, N}
    return VectorOfArray{eltype(T), N, typeof(vec)}(vec)
end
# Assume that the first element is representative of all other elements
function VectorOfArray(vec::AbstractVector)
    T = eltype(vec[1])
    N = ndims(vec[1])
    if all(x isa Union{<:AbstractArray, <:AbstractVectorOfArray} for x in vec)
        A = Vector{Union{typeof.(vec)...}}
    else
        A = typeof(vec)
    end
    return VectorOfArray{T, N + 1, A}(vec)
end
function VectorOfArray(vec::AbstractVector{VT}) where {T, N, VT <: AbstractArray{T, N}}
    return VectorOfArray{T, N + 1, typeof(vec)}(vec)
end

# allow multi-dimensional arrays as long as they're linearly indexed.
# currently restricted to arrays whose elements are all the same type
function VectorOfArray(array::AbstractArray{AT}) where {T, N, AT <: AbstractArray{T, N}}
    @assert IndexStyle(typeof(array)) isa IndexLinear

    return VectorOfArray{T, N + 1, typeof(array)}(array)
end

Base.parent(vec::VectorOfArray) = vec.u

#### 2-argument

# first element representative
function DiffEqArray(
        vec::AbstractVector, ts::AbstractVector; discretes = nothing,
        variables = nothing, parameters = nothing, independent_variables = nothing,
        interp = nothing, dense = false
    )
    sys = SymbolCache(
        something(variables, []),
        something(parameters, []),
        something(independent_variables, [])
    )
    _size = size(vec[1])
    T = eltype(vec[1])
    return DiffEqArray{
        T,
        length(_size) + 1,
        typeof(vec),
        typeof(ts),
        Nothing,
        typeof(sys),
        typeof(discretes),
        typeof(interp),
    }(
        vec,
        ts,
        nothing,
        sys,
        discretes,
        interp,
        dense
    )
end

# T and N from type
function DiffEqArray(
        vec::AbstractVector{VT}, ts::AbstractVector;
        discretes = nothing, variables = nothing, parameters = nothing,
        independent_variables = nothing, interp = nothing, dense = false
    ) where {T, N, VT <: AbstractArray{T, N}}
    sys = SymbolCache(
        something(variables, []),
        something(parameters, []),
        something(independent_variables, [])
    )
    return DiffEqArray{
        eltype(eltype(vec)),
        N + 1,
        typeof(vec),
        typeof(ts),
        Nothing,
        typeof(sys),
        typeof(discretes),
        typeof(interp),
    }(
        vec,
        ts,
        nothing,
        sys,
        discretes,
        interp,
        dense
    )
end

#### 3-argument

# NTuple, T from type
function DiffEqArray(
        vec::AbstractVector{T}, ts::AbstractVector,
        ::NTuple{N, Int}; discretes = nothing, interp = nothing, dense = false
    ) where {T, N}
    return DiffEqArray{
        eltype(T), N, typeof(vec), typeof(ts), Nothing, Nothing, typeof(discretes),
        typeof(interp),
    }(
        vec,
        ts,
        nothing,
        nothing,
        discretes,
        interp,
        dense
    )
end

# NTuple parameter
function DiffEqArray(
        vec::AbstractVector{VT}, ts::AbstractVector, p::NTuple{N2, Int};
        discretes = nothing, interp = nothing, dense = false
    ) where {T, N, VT <: AbstractArray{T, N}, N2}
    return DiffEqArray{
        eltype(T), N + 1, typeof(vec), typeof(ts), typeof(p), Nothing, typeof(discretes),
        typeof(interp),
    }(
        vec,
        ts,
        p,
        nothing,
        discretes,
        interp,
        dense
    )
end

# first element representative
function DiffEqArray(
        vec::AbstractVector, ts::AbstractVector, p; discretes = nothing,
        variables = nothing, parameters = nothing, independent_variables = nothing,
        interp = nothing, dense = false
    )
    sys = SymbolCache(
        something(variables, []),
        something(parameters, []),
        something(independent_variables, [])
    )
    _size = size(vec[1])
    T = eltype(vec[1])
    return DiffEqArray{
        T,
        length(_size) + 1,
        typeof(vec),
        typeof(ts),
        typeof(p),
        typeof(sys),
        typeof(discretes),
        typeof(interp),
    }(
        vec,
        ts,
        p,
        sys,
        discretes,
        interp,
        dense
    )
end

# T and N from type
function DiffEqArray(
        vec::AbstractVector{VT}, ts::AbstractVector, p;
        discretes = nothing, variables = nothing, parameters = nothing,
        independent_variables = nothing, interp = nothing, dense = false
    ) where {T, N, VT <: AbstractArray{T, N}}
    sys = SymbolCache(
        something(variables, []),
        something(parameters, []),
        something(independent_variables, [])
    )
    return DiffEqArray{
        eltype(T), N + 1, typeof(vec), typeof(ts),
        typeof(p), typeof(sys), typeof(discretes),
        typeof(interp),
    }(
        vec,
        ts,
        p,
        sys,
        discretes,
        interp,
        dense
    )
end

#### 4-argument

# NTuple, T from type
function DiffEqArray(
        vec::AbstractVector{T}, ts::AbstractVector,
        ::NTuple{N, Int}, p; discretes = nothing, interp = nothing, dense = false
    ) where {T, N}
    return DiffEqArray{
        eltype(T), N, typeof(vec), typeof(ts), typeof(p), Nothing, typeof(discretes),
        typeof(interp),
    }(
        vec,
        ts,
        p,
        nothing,
        discretes,
        interp,
        dense
    )
end

# NTuple parameter
function DiffEqArray(
        vec::AbstractVector{VT}, ts::AbstractVector, p::NTuple{N2, Int}, sys;
        discretes = nothing, interp = nothing, dense = false
    ) where {T, N, VT <: AbstractArray{T, N}, N2}
    return DiffEqArray{
        eltype(T), N + 1, typeof(vec), typeof(ts),
        typeof(p), typeof(sys), typeof(discretes),
        typeof(interp),
    }(
        vec,
        ts,
        p,
        sys,
        discretes,
        interp,
        dense
    )
end

# first element representative
function DiffEqArray(
        vec::AbstractVector, ts::AbstractVector, p, sys;
        discretes = nothing, interp = nothing, dense = false
    )
    _size = size(vec[1])
    T = eltype(vec[1])
    return DiffEqArray{
        T,
        length(_size) + 1,
        typeof(vec),
        typeof(ts),
        typeof(p),
        typeof(sys),
        typeof(discretes),
        typeof(interp),
    }(
        vec,
        ts,
        p,
        sys,
        discretes,
        interp,
        dense
    )
end

# T and N from type
function DiffEqArray(
        vec::AbstractVector{VT}, ts::AbstractVector, p, sys;
        discretes = nothing, interp = nothing, dense = false
    ) where {T, N, VT <: AbstractArray{T, N}}
    return DiffEqArray{
        eltype(T), N + 1, typeof(vec), typeof(ts),
        typeof(p), typeof(sys), typeof(discretes),
        typeof(interp),
    }(
        vec,
        ts,
        p,
        sys,
        discretes,
        interp,
        dense
    )
end

#### 5-argument

# NTuple, T from type
function DiffEqArray(
        vec::AbstractVector{T}, ts::AbstractVector,
        ::NTuple{N, Int}, p, sys; discretes = nothing, interp = nothing, dense = false
    ) where {T, N}
    return DiffEqArray{
        eltype(T), N, typeof(vec), typeof(ts), typeof(p), typeof(sys), typeof(discretes),
        typeof(interp),
    }(
        vec,
        ts,
        p,
        sys,
        discretes,
        interp,
        dense
    )
end

has_discretes(::T) where {T <: AbstractDiffEqArray} = hasfield(T, :discretes)
get_discretes(x) = getfield(x, :discretes)

SymbolicIndexingInterface.is_timeseries(::Type{<:AbstractVectorOfArray}) = Timeseries()
function SymbolicIndexingInterface.is_parameter_timeseries(
        ::Type{
            DiffEqArray{
                T, N, A, B,
                F, S, D, I,
            },
        }
    ) where {T, N, A, B, F, S, D <: ParameterIndexingProxy, I}
    return Timeseries()
end
SymbolicIndexingInterface.state_values(A::AbstractDiffEqArray) = A.u
SymbolicIndexingInterface.current_time(A::AbstractDiffEqArray) = A.t
SymbolicIndexingInterface.parameter_values(A::AbstractDiffEqArray) = A.p
# Need explicit 2-arg method since AbstractDiffEqArray <: AbstractArray
# and SymbolicIndexingInterface defines parameter_values(::AbstractArray, i) = arr[i]
function SymbolicIndexingInterface.parameter_values(A::AbstractDiffEqArray, i)
    return parameter_values(A.p, i)
end
SymbolicIndexingInterface.symbolic_container(A::AbstractDiffEqArray) = A.sys
function SymbolicIndexingInterface.get_parameter_timeseries_collection(A::AbstractDiffEqArray)
    return get_discretes(A)
end

## Callable interface for interpolation
#
# Any AbstractDiffEqArray with a non-nothing `interp` field supports `da(t)`.
# The interpolation object is called as `interp(t, idxs, deriv, p, continuity)`.
# SciMLBase's more-specific `(::AbstractODESolution)(t,...)` methods win dispatch
# for solution objects and handle symbolic idxs, discrete params, etc.

function (da::AbstractDiffEqArray)(
        t, ::Type{deriv} = Val{0};
        idxs = nothing, continuity = :left
    ) where {deriv}
    da.interp === nothing &&
        error("No interpolation data is available. Provide an interpolation object via the `interp` keyword.")
    return da.interp(t, idxs, deriv, da.p, continuity)
end

Base.IndexStyle(::Type{<:AbstractVectorOfArray}) = IndexCartesian()


## Linear indexing: convert to Cartesian and dispatch to the N-ary getindex
Base.@propagate_inbounds function Base.getindex(A::AbstractVectorOfArray{T, N}, i::Int) where {T, N}
    @boundscheck checkbounds(A, i)
    if N == 1
        return @inbounds A.u[i]
    end
    return @inbounds A[CartesianIndices(size(A))[i]]
end

Base.@propagate_inbounds function Base.setindex!(A::AbstractVectorOfArray{T, N}, v, i::Int) where {T, N}
    @boundscheck checkbounds(A, i)
    if N == 1
        A.u[i] = v
        return v
    end
    ci = CartesianIndices(size(A))[i]
    return @inbounds A[ci] = v
end


Base.@propagate_inbounds function _getindex(
        A::AbstractVectorOfArray{T, N}, ::NotSymbolic, ::Colon, I::Int
    ) where {T, N}
    u_col = A.u[I]
    s = size(A)
    leading_size = Base.front(s)
    # If inner array matches the rectangular size, return directly
    if size(u_col) == leading_size
        return u_col
    end
    # If inner array has different ndims, return as-is (can't meaningfully reshape)
    if ndims(u_col) != N - 1
        return u_col
    end
    # Zero-padded for ragged arrays with same ndims but different sizes
    result = zeros(T, leading_size)
    for ci in CartesianIndices(size(u_col))
        result[ci] = u_col[ci]
    end
    return result
end

Base.@propagate_inbounds function _getindex(
        A::AbstractDiffEqArray{T, N}, ::NotSymbolic, ::Colon, I::Int
    ) where {T, N}
    u_col = A.u[I]
    s = size(A)
    leading_size = Base.front(s)
    if size(u_col) == leading_size
        return u_col
    end
    if ndims(u_col) != N - 1
        return u_col
    end
    result = zeros(T, leading_size)
    for ci in CartesianIndices(size(u_col))
        result[ci] = u_col[ci]
    end
    return result
end

const _ExplicitSliceIndex = Union{Int, AbstractRange{Int}}

function _can_pad_slice(u, rank)
    return u isa AbstractArray && ndims(u) == rank && all(axis -> first(axis) == 1, axes(u))
end

_within_stored(i::Int, n) = 1 <= i <= n
_within_stored(r::AbstractRange{Int}, n) = isempty(r) || (1 <= minimum(r) && maximum(r) <= n)

# `checkbounds(Bool, u, ...)` on a nested `AbstractVectorOfArray` calls `size(u)`, which
# scans every saved state; a selection stored in each selected state is provably in
# bounds without that scan. Non-array states never pad, so they report in bounds.
_stored_inbounds(u, indices) = !(u isa AbstractArray) || checkbounds(Bool, u, indices...)

function _stored_inbounds(u::AbstractVectorOfArray{T, N}, indices) where {T, N}
    if N > 1 && length(indices) == N
        cols = last(indices)
        if cols isa _ExplicitSliceIndex && !isempty(cols) &&
                _within_stored(cols, length(u.u)) && checkbounds(Bool, u.u, cols)
            inner = Base.front(indices)
            all(col -> _stored_inbounds(u.u[col], inner), cols) && return true
        end
    end
    return checkbounds(Bool, u, indices...)
end

function _needs_padded_stack(states, rank)
    isempty(states) && return false
    stored_axes = axes(first(states))
    return !all(u -> axes(u) == stored_axes, states) && all(u -> _can_pad_slice(u, rank), states)
end

function _stack_padded(states, ::Type{T}, leading_size; dims = :) where {T}
    padded = map(states) do u
        result = zeros(T, leading_size)
        for i in CartesianIndices(u)
            result[i] = u[i]
        end
        return result
    end
    return stack(padded; dims)
end

function _padded_value(u, ::Type{T}, indices) where {T}
    return _stored_inbounds(u, indices) ? u[indices...] : zero(T)
end

_padded_slice(u, ::Type{T}, indices::Tuple{Vararg{Int}}) where {T} =
    _padded_value(u, T, indices)

function _padded_slice(u, ::Type{T}, indices) where {T}
    return T[_padded_value(u, T, index) for index in Iterators.product(indices...)]
end

function _getindex_single_col(A::AbstractVectorOfArray{T, N}, I) where {T, N}
    inner_I = Base.front(I)
    u = A.u[last(I)]
    if length(inner_I) == N - 1 && inner_I isa Tuple{Vararg{_ExplicitSliceIndex}} &&
            !_stored_inbounds(u, inner_I) && _can_pad_slice(u, N - 1)
        checkbounds(CartesianIndices(Base.front(size(A))), inner_I...)
        return _padded_slice(u, T, inner_I)
    end
    return u[inner_I...]
end

function _getindex_multi_col(A::AbstractVectorOfArray{T, N}, I) where {T, N}
    inner_I = Base.front(I)
    cols = last(I)
    states = A.u[cols]
    if N >= 2 && length(inner_I) == N - 1 && cols isa Union{Colon, AbstractRange{Int}}
        if inner_I isa Tuple{Vararg{_ExplicitSliceIndex}}
            if cols isa AbstractRange{Int} && isempty(cols)
                checkbounds(CartesianIndices(Base.front(size(A))), inner_I...)
                dims = map(length, filter(i -> i isa AbstractRange, inner_I))
                return Array{T}(undef, dims..., 0)
            end
            if any(u -> !_stored_inbounds(u, inner_I), states) &&
                    all(u -> _can_pad_slice(u, N - 1), states)
                checkbounds(CartesianIndices(Base.front(size(A))), inner_I...)
                if inner_I isa Tuple{Vararg{Int}}
                    return T[_padded_value(u, T, inner_I) for u in states]
                end
                return stack(map(u -> _padded_slice(u, T, inner_I), states))
            end
        elseif all(i -> i isa Colon, inner_I) && _needs_padded_stack(states, N - 1)
            return _stack_padded(states, T, Base.front(size(A)))
        end
    end
    return stack(getindex.(states, tuple.(inner_I)...))
end

Base.@propagate_inbounds function _getindex(
        A::AbstractVectorOfArray, ::NotSymbolic,
        I::Union{Int, AbstractArray{Int}, AbstractArray{Bool}, Colon}...
    )
    return if last(I) isa Int
        _getindex_single_col(A, I)
    else
        _getindex_multi_col(A, I)
    end
end

Base.@propagate_inbounds function _getindex(
        A::AbstractDiffEqArray, ::NotSymbolic,
        I::Union{Int, AbstractArray{Int}, AbstractArray{Bool}, Colon}...
    )
    return if last(I) isa Int
        _getindex_single_col(A, I)
    else
        col_idxs = last(I)
        # Only preserve DiffEqArray type if all prefix indices are Colons (selecting whole inner arrays)
        if all(idx -> idx isa Colon, Base.front(I))
            # For Colon, select all columns
            if col_idxs isa Colon
                col_idxs = eachindex(A.u)
            end
            # For DiffEqArray, we need to preserve the time values and type
            # Create a vector of sliced arrays instead of stacking into higher-dim array
            u_slice = [A.u[col][Base.front(I)...] for col in col_idxs]
            # Return as DiffEqArray with sliced time values
            return DiffEqArray(u_slice, A.t[col_idxs], parameter_values(A), symbolic_container(A))
        else
            # Prefix indices are not all Colons - do the same as VectorOfArray
            # (stack the results into a higher-dimensional array)
            return _getindex_multi_col(A, I)
        end
    end
end
Base.@propagate_inbounds function _getindex(
        VA::AbstractVectorOfArray{T}, ::NotSymbolic, ii::CartesianIndex
    ) where {T}
    ti = Tuple(ii)
    col = last(ti)
    inner_I = Base.front(ti)
    u_col = VA.u[col]
    # Return zero for indices outside ragged storage
    for d in 1:length(inner_I)
        if inner_I[d] > size(u_col, d)
            return zero(T)
        end
    end
    jj = CartesianIndex(inner_I)
    return u_col[jj]
end

Base.@propagate_inbounds function _getindex(
        A::AbstractVectorOfArray, ::NotSymbolic, ::Colon,
        I::Union{AbstractArray{Int}, AbstractArray{Bool}}
    )
    return VectorOfArray(A.u[I])
end

Base.@propagate_inbounds function _getindex(
        A::AbstractDiffEqArray, ::NotSymbolic, ::Colon,
        I::Union{AbstractArray{Int}, AbstractArray{Bool}}
    )
    return DiffEqArray(A.u[I], A.t[I], parameter_values(A), symbolic_container(A))
end

struct ParameterIndexingError <: Exception
    sym::Any
end

function Base.showerror(io::IO, pie::ParameterIndexingError)
    return print(
        io,
        "Indexing with parameters is deprecated. Use `getp(A, $(pie.sym))` for parameter indexing."
    )
end

# Symbolic Indexing Methods
for (symtype, elsymtype, valtype, errcheck) in [
        (
            ScalarSymbolic, SymbolicIndexingInterface.SymbolicTypeTrait, Any,
            :(is_parameter(A, sym) && !is_timeseries_parameter(A, sym)),
        ),
        (
            ArraySymbolic, SymbolicIndexingInterface.SymbolicTypeTrait, Any,
            :(is_parameter(A, sym) && !is_timeseries_parameter(A, sym)),
        ),
        (
            NotSymbolic, SymbolicIndexingInterface.SymbolicTypeTrait,
            Union{<:Tuple, <:AbstractArray},
            :(all(x -> is_parameter(A, x) && !is_timeseries_parameter(A, x), sym)),
        ),
    ]
    @eval Base.@propagate_inbounds function _getindex(
            A::AbstractDiffEqArray, ::$symtype,
            ::$elsymtype, sym::$valtype, arg...
        )
        if $errcheck
            throw(ParameterIndexingError(sym))
        end
        return getu(A, sym)(A, arg...)
    end
end

Base.@propagate_inbounds function _getindex(
        A::AbstractDiffEqArray, ::ScalarSymbolic,
        ::NotSymbolic, ::SymbolicIndexingInterface.SolvedVariables, args...
    )
    return getindex(A, variable_symbols(A), args...)
end

Base.@propagate_inbounds function _getindex(
        A::AbstractDiffEqArray, ::ScalarSymbolic,
        ::NotSymbolic, ::SymbolicIndexingInterface.AllVariables, args...
    )
    return getindex(A, all_variable_symbols(A), args...)
end


# CartesianIndex with more dimensions than ndims(A) — for heterogeneous inner arrays
# where (inner_indices..., column_index) may have more entries than ndims(A)
Base.@propagate_inbounds function Base.getindex(
        A::AbstractVectorOfArray{T, N}, ii::CartesianIndex
    ) where {T, N}
    ti = Tuple(ii)
    if length(ti) == N
        # Standard case: let AbstractArray handle via the N-ary method
        return A[ti...]
    end
    # Heterogeneous case: last element is column, rest are inner indices
    col = last(ti)
    inner_I = Base.front(ti)
    u_col = A.u[col]
    for d in 1:length(inner_I)
        if inner_I[d] > size(u_col, d)
            return zero(T)
        end
    end
    return u_col[CartesianIndex(inner_I)]
end

Base.@propagate_inbounds function Base.setindex!(
        A::AbstractVectorOfArray{T, N}, x, ii::CartesianIndex
    ) where {T, N}
    ti = Tuple(ii)
    if length(ti) == N
        return A[ti...] = x
    end
    col = last(ti)
    inner_I = Base.front(ti)
    u_col = A.u[col]
    for d in 1:length(inner_I)
        if inner_I[d] > size(u_col, d)
            iszero(x) && return x
            throw(
                ArgumentError(
                    "Cannot set non-zero value at index $ii: outside ragged storage bounds."
                )
            )
        end
    end
    return u_col[CartesianIndex(inner_I)] = x
end

Base.@propagate_inbounds function Base.getindex(A::AbstractVectorOfArray, _arg, args...)
    # Flatten CartesianIndex arguments (e.g. from sum(A; dims=d)) to plain Ints
    # so they hit the N-ary getindex method instead of the symbolic dispatch.
    if _arg isa Int && length(args) == 1 && args[1] isa CartesianIndex
        return A[_arg, Tuple(args[1])...]
    end
    symtype = symbolic_type(_arg)
    elsymtype = symbolic_type(eltype(_arg))
    # For symbolic indices, `A[sym, :]` is semantically equivalent to `A[sym]`
    # (the no-args symbolic getindex already returns the full timeseries).
    # Routing through the no-args path here also avoids a broadcast shape bug
    # in SymbolicIndexingInterface's `GetStateIndex` when the underlying index
    # is a `Vector{Int}` (array-symbolic) combined with a `Colon` time index.
    if (symtype != NotSymbolic() || elsymtype != NotSymbolic()) &&
            length(args) == 1 && args[1] === Colon()
        return A[_arg]
    end

    return if symtype == NotSymbolic() && elsymtype == NotSymbolic()
        if _arg isa Union{Tuple, AbstractArray} &&
                any(x -> symbolic_type(x) != NotSymbolic(), _arg)
            _getindex(A, symtype, elsymtype, _arg, args...)
        else
            _getindex(A, symtype, _arg, args...)
        end
    else
        _getindex(A, symtype, elsymtype, _arg, args...)
    end
end


function _observed(A::AbstractDiffEqArray{T, N}, sym, i::Int) where {T, N}
    return observed(A, sym)(A.u[i], A.p, A.t[i])
end
function _observed(A::AbstractDiffEqArray{T, N}, sym, i::AbstractArray{Int}) where {T, N}
    return observed(A, sym).(A.u[i], (A.p,), A.t[i])
end
function _observed(A::AbstractDiffEqArray{T, N}, sym, ::Colon) where {T, N}
    return observed(A, sym).(A.u, (A.p,), A.t)
end

Base.@propagate_inbounds function Base.setindex!(
        VA::AbstractVectorOfArray{T, N}, v,
        ::Colon, I::Int
    ) where {T, N}
    return VA.u[I] = v
end


Base.@propagate_inbounds function Base.setindex!(
        VA::AbstractVectorOfArray{T, N}, v,
        ::Colon, I::Colon
    ) where {T, N}
    return VA.u[I] = v
end


Base.@propagate_inbounds function Base.setindex!(
        VA::AbstractVectorOfArray{T, N}, v,
        ::Colon, I::AbstractArray{Int}
    ) where {T, N}
    return VA.u[I] = v
end


Base.@propagate_inbounds function Base.setindex!(
        VA::AbstractVectorOfArray{T, N}, v, i::Int,
        ::Colon
    ) where {T, N}
    for j in 1:length(VA.u)
        VA.u[j][i] = v[j]
    end
    return v
end

Base.@propagate_inbounds function Base.setindex!(
        VA::AbstractVectorOfArray{T, N},
        x,
        idxs::Union{Int, Colon, AbstractArray{Int}, AbstractArray{Bool}}...
    ) where {
        T, N,
    }
    v = view(VA, idxs...)
    # error message copied from Base by running `ones(3, 3, 3)[:, 2, :] = 2`
    if length(v) != length(x)
        throw(ArgumentError("indexed assignment with a single value to possibly many locations is not supported; perhaps use broadcasting `.=` instead?"))
    end
    for (i, j) in zip(eachindex(v), eachindex(x))
        v[i] = x[j]
    end
    return x
end

# Interface for the AbstractArray interface
@inline function Base.size(VA::AbstractVectorOfArray{T, N}) where {T, N}
    isempty(VA.u) && return ntuple(_ -> 0, Val(N))
    leading = ntuple(Val(N - 1)) do d
        maximum(size(u, d) for u in VA.u)
    end
    return (leading..., length(VA.u))
end

Base.@propagate_inbounds function Base.setindex!(
        VA::AbstractVectorOfArray{T, N}, v,
        I::Int...
    ) where {T, N}
    col = I[end]
    inner_I = Base.front(I)
    u_col = VA.u[col]
    # Check if within ragged storage bounds
    for d in 1:length(inner_I)
        if inner_I[d] > size(u_col, d)
            iszero(v) && return v
            throw(
                ArgumentError(
                    "Cannot set non-zero value at index $I: outside ragged storage bounds. " *
                        "Inner array $col has size $(size(u_col)) but index requires $(inner_I)."
                )
            )
        end
    end
    return u_col[inner_I...] = v
end

# Core N-dimensional getindex for AbstractArray interface
# Handles ragged arrays by returning zero for out-of-bounds inner indices
Base.@propagate_inbounds function Base.getindex(
        A::AbstractVectorOfArray{T, N}, I::Vararg{Int, N}
    ) where {T, N}
    col = I[N]
    inner_I = Base.front(I)
    u = A.u
    # Fast path avoiding the O(n) `size(A)` scan below. `size(u_col, d) <=
    # size(A, d)` always holds, so a 1-based bound against `size(u_col, d)` is
    # sufficient for an in-bounds index into `A`. Must not use
    # `checkbounds(u_col, ...)`: that respects a non-1-based inner axis (e.g.
    # OffsetArray) and would wrongly accept an index `A`'s 1-based contract
    # must reject. N == 1 stores scalars in `u` directly (no inner array),
    # where `size(A)` is already O(1); skip the fast path there.
    # `A`'s column dimension is likewise 1-based over `length(u)` regardless
    # of `u`'s own axes (e.g. an OffsetVector container): `1 <= col <=
    # length(u)` matches that contract, and `checkbounds(Bool, u, col)` is
    # still required since `u`'s own axes need not be `1:length(u)`.
    if N > 1 && 1 <= col <= length(u) && checkbounds(Bool, u, col)
        u_col = @inbounds u[col]
        in_inner_bounds = true
        for d in 1:(N - 1)
            if !(1 <= inner_I[d] <= size(u_col, d))
                in_inner_bounds = false
                break
            end
        end
        if in_inner_bounds
            return @inbounds u_col[inner_I...]
        end
    end
    @boundscheck checkbounds(A, I...)
    u_col = u[col]
    # Return zero for indices outside ragged storage
    for d in 1:(N - 1)
        if inner_I[d] > size(u_col, d)
            return zero(T)
        end
    end
    return @inbounds u_col[inner_I...]
end

function Base.:(==)(A::AbstractVectorOfArray, B::AbstractVectorOfArray)
    return A.u == B.u
end
# Comparison with plain arrays uses AbstractArray element-wise comparison via default

"""
    tuples(A::DiffEqArray)

Return the saved time/state pairs of `A` as `(t, u)` tuples.

# Examples

```julia
A = DiffEqArray([[1.0], [2.0]], [0.0, 1.0])
tuples(A) == [(0.0, [1.0]), (1.0, [2.0])]
```
"""
tuples(VA::DiffEqArray) = tuple.(VA.t, VA.u)

# Growing the array simply adds to the container vector
function _copyfield(VA, fname)
    return if fname == :u
        copy(VA.u)
    elseif fname == :t
        copy(VA.t)
    else
        getfield(VA, fname)
    end
end
function Base.copy(VA::AbstractVectorOfArray)
    return typeof(VA)((_copyfield(VA, fname) for fname in fieldnames(typeof(VA)))...)
end

function Base.zero(VA::AbstractVectorOfArray)
    T = typeof(VA)
    u_zero = rewrap(VA.u, [zero(u) for u in VA.u])
    fields = [fname == :u ? u_zero : _copyfield(VA, fname) for fname in fieldnames(T)]
    return T(fields...)
end

Base.sizehint!(VA::AbstractVectorOfArray{T, N}, i) where {T, N} = sizehint!(VA.u, i)

Base.reverse!(VA::AbstractVectorOfArray) = reverse!(VA.u)
Base.reverse(VA::AbstractVectorOfArray) = VectorOfArray(reverse(VA.u))
function Base.reverse(VA::AbstractDiffEqArray)
    return DiffEqArray(reverse(VA.u), VA.t, parameter_values(VA), symbolic_container(VA))
end

function Base.resize!(VA::AbstractVectorOfArray, i::Integer)
    if Base.hasproperty(VA, :sys) && VA.sys !== nothing
        error("resize! is not allowed on AbstractVectorOfArray with a sys")
    end
    Base.resize!(VA.u, i)
    return if Base.hasproperty(VA, :t) && VA.t !== nothing
        Base.resize!(VA.t, i)
    end
end

function Base.pointer(VA::AbstractVectorOfArray)
    return Base.pointer(VA.u)
end

function Base.push!(VA::AbstractVectorOfArray{T, N}, new_item::AbstractArray) where {T, N}
    return push!(VA.u, new_item)
end

function Base.append!(
        VA::AbstractVectorOfArray{T, N},
        new_item::AbstractVectorOfArray{T, N}
    ) where {T, N}
    for item in copy(new_item.u)
        push!(VA, item)
    end
    return VA
end

function Base.stack(VA::AbstractVectorOfArray{T, N}; dims = :) where {T, N}
    if N >= 2 && _needs_padded_stack(VA.u, N - 1)
        if dims == N || (dims isa Colon && VA.u isa AbstractVector)
            return Array(VA)
        end
        return _stack_padded(VA.u, T, Base.front(size(VA)); dims)
    end
    # Skipping the per-element `stack` is only valid where it returns an identical
    # copy: it turns `BitArray`s into `Array{Bool}`, narrows abstract eltypes,
    # and throws on 0-d and empty arrays.
    ET = eltype(VA.u)
    if ET <: Array{<:Number} && isconcretetype(ET) && isconcretetype(eltype(ET)) &&
            ndims(ET) >= 1 && !any(isempty, VA.u)
        return stack(VA.u; dims)
    end
    return stack(stack.(VA.u); dims)
end

# AbstractArray methods
function Base.view(
        A::AbstractVectorOfArray{T, N, <:AbstractVector{T}},
        I::Vararg{Any, M}
    ) where {T, N, M}
    @inline
    if length(I) == 1
        J = map(i -> Base.unalias(A, i), to_indices(A, I))
    elseif length(I) == 2 && (I[1] == Colon() || I[1] == 1)
        J = map(i -> Base.unalias(A, i), to_indices(A, Base.tail(I)))
    else
        J = map(i -> Base.unalias(A, i), to_indices(A, I))
    end
    @boundscheck checkbounds(A, J...)
    return SubArray(A, J)
end
function Base.view(A::AbstractVectorOfArray, I::Vararg{Any, M}) where {M}
    @inline
    # Generalized handling for heterogeneous arrays when the last index selects a column (Int)
    # The issue is that `to_indices` uses `axes(A)` which is based on the first element's size.
    # For heterogeneous arrays, use the actual axes of the specific selected inner array.
    if length(I) >= 1 && I[end] isa Int
        i = I[end]
        @boundscheck checkbounds(A.u, i)
        frontI = Base.front(I)
        # Normalize indices against the selected inner array's axes
        frontJ = to_indices(A.u[i], frontI)
        # Unalias indices and construct the full index tuple
        J = (map(j -> Base.unalias(A, j), frontJ)..., i)
        # Bounds check against the selected inner array to avoid relying on A's axes
        @boundscheck checkbounds(Bool, A.u[i], frontJ...) || throw(BoundsError(A, I))
        return SubArray(A, J)
    end
    J = map(i -> Base.unalias(A, i), to_indices(A, I))
    @boundscheck checkbounds(A, J...)
    return SubArray(A, J)
end

function Base.copyto!(
        dest::AbstractVectorOfArray{T, N},
        src::AbstractVectorOfArray{T2, N}
    ) where {T, T2, N}
    for (i, j) in zip(eachindex(dest.u), eachindex(src.u))
        if ArrayInterface.ismutable(dest.u[i]) || dest.u[i] isa AbstractVectorOfArray
            copyto!(dest.u[i], src.u[j])
        else
            dest.u[i] = StaticArraysCore.similar_type(dest.u[i])(src.u[j])
        end
    end
    return
end
function Base.copyto!(
        dest::AbstractVectorOfArray{T, N}, src::AbstractArray{T2, N}
    ) where {T, T2, N}
    for (i, slice) in zip(eachindex(dest.u), eachslice(src, dims = ndims(src)))
        if ArrayInterface.ismutable(dest.u[i]) || dest.u[i] isa AbstractVectorOfArray
            copyto!(dest.u[i], slice)
        else
            dest.u[i] = StaticArraysCore.similar_type(dest.u[i])(slice)
        end
    end
    return dest
end
function Base.copyto!(
        dest::AbstractVectorOfArray{T, N, <:AbstractVector{T}},
        src::AbstractVector{T2}
    ) where {T, T2, N}
    copyto!(dest.u, src)
    return dest
end

# Tools for creating similar objects

# similar(VA) - same type and size
function Base.similar(
        vec::VectorOfArray{
            T, N, AT,
        }
    ) where {T, N, AT <: AbstractArray{<:AbstractArray{T}}}
    return VectorOfArray(similar.(Base.parent(vec)))
end

function Base.similar(
        vec::VectorOfArray{
            T, N, AT,
        }
    ) where {T, N, AT <: AbstractArray{<:StaticArraysCore.StaticVecOrMat{T}}}
    # this avoids behavior such as similar(SVector) returning an MVector
    return VectorOfArray(similar(Base.parent(vec)))
end

# similar(VA, T) - same structure, different element type
@inline function Base.similar(VA::VectorOfArray, ::Type{T}) where {T}
    if eltype(VA.u) <: Union{AbstractArray, AbstractVectorOfArray}
        return VectorOfArray(similar.(VA.u, T))
    else
        return VectorOfArray(similar(VA.u, T))
    end
end

# similar(VA, T, dims) - return a regular Array (standard AbstractArray behavior)
@inline function Base.similar(
        VA::AbstractVectorOfArray, ::Type{T}, dims::Tuple{Vararg{Int}}
    ) where {T}
    return Array{T}(undef, dims...)
end
@inline function Base.similar(
        VA::AbstractVectorOfArray, ::Type{T}, dims::Tuple{
            Union{Integer, Base.OneTo},
            Vararg{Union{Integer, Base.OneTo}},
        }
    ) where {T}
    return similar(Array{T}, dims)
end
# Disambiguates against Base's integer-dimension similar fallback on Julia ≤ 1.11.
@inline function Base.similar(
        VA::AbstractVectorOfArray, ::Type{T}, dims::Tuple{Integer, Vararg{Integer}}
    ) where {T}
    return similar(Array{T}, dims)
end


# fill!
# For DiffEqArray it ignores ts and fills only u
function Base.fill!(VA::AbstractVectorOfArray, x)
    for i in eachindex(VA.u)
        # Fill the inner array directly instead of through `VA[:, i]`, which
        # for a ragged inner array builds and returns a zero-padded *copy* —
        # filling that copy does not touch (and silently drops writes to) the
        # real storage.
        ui = VA.u[i]
        if ui isa Union{AbstractArray, AbstractVectorOfArray}
            if ArrayInterface.ismutable(ui) || ui isa AbstractVectorOfArray
                fill!(ui, x)
            else
                # For immutable arrays like SVector, create a new filled array
                VA.u[i] = fill(x, StaticArraysCore.similar_type(ui))
            end
        else
            VA.u[i] = x
        end
    end
    return VA
end
"""
    vecarr_to_vectors(A::AbstractVectorOfArray)

Collect the component time series of `A` as one vector per component.

# Examples

```julia
A = VectorOfArray([[1, 2], [3, 4]])
vecarr_to_vectors(A) == [[1, 3], [2, 4]]
```
"""
vecarr_to_vectors(VA::AbstractVectorOfArray) = [VA[i, :] for i in eachindex(VA.u[1])]
# linear algebra
ArrayInterface.issingular(va::AbstractVectorOfArray) = ArrayInterface.issingular(Matrix(va))

# The `::` assertion pins the return type so Julia 1.10's inference does not bail
# (widening to `Any`) on the self-recursion of `sum(::AbstractVectorOfArray)` for
# deeply nested VectorOfArrays. It must be the type `sum` actually produces -- the
# `add_sum` accumulator type -- and NOT the element type `T`, which over-constrains
# the result for promoting eltypes (`Int8` -> `Int64`) and for AD scalars whose
# summation drops metadata (e.g. `ReverseDiff.TrackedReal` origin); see issue #595.
function Base.sum(VA::AbstractVectorOfArray{T}) where {T}
    return sum(sum, VA.u)::Base.promote_op(Base.add_sum, T, T)
end

function Base.sum(f::F, VA::AbstractVectorOfArray{T}) where {F, T}
    return sum(u -> sum(f, u), VA.u)
end

# make it show just like its data
function Base.show(io::IO, m::MIME"text/plain", x::AbstractVectorOfArray)
    (println(io, summary(x), ':'); show(io, m, x.u))
end
function Base.summary(A::AbstractVectorOfArray{T, N}) where {T, N}
    return string("VectorOfArray{", T, ",", N, "}")
end

function Base.show(io::IO, m::MIME"text/plain", x::AbstractDiffEqArray)
    (print(io, "t: "); show(io, m, x.t); println(io); print(io, "u: "); show(io, m, x.u))
end

# plot recipes
@recipe function f(VA::AbstractVectorOfArray)
    convert(Array, VA)
end

## Plotting helper functions (shared with SciMLBase)

"""
    DEFAULT_PLOT_FUNC(x, y)
    DEFAULT_PLOT_FUNC(x, y, z)

Default transformation used by plotting helpers when no custom plotting
function is supplied. This is a developer interface for plot recipe implementations.
"""
DEFAULT_PLOT_FUNC(x, y) = (x, y)
DEFAULT_PLOT_FUNC(x, y, z) = (x, y, z)

"""
    plottable_indices(x)

Return the default component indices to plot for `x`.

This is a developer interface for plot recipe implementations.
"""
plottable_indices(x::AbstractArray) = 1:length(x)
plottable_indices(x::Number) = 1

"""
    plot_indices(A::AbstractArray)

Return the index iterator used when expanding array-valued data into plot
series.

This is a developer interface for plot recipe implementations.
"""
plot_indices(A::AbstractArray) = eachindex(A)

"""
    getindepsym_defaultt(A)

Return the independent variable symbol for `A`, defaulting to `:t`.

This is a developer interface for plot recipe implementations.
"""
function getindepsym_defaultt(A)
    syms = independent_variable_symbols(A)
    return isempty(syms) ? :t : first(syms)
end

"""
    interpret_vars(vars, A)

Normalize user-provided variable specifications into a standard internal format:
a list of tuples `(func, xvar, yvar[, zvar])`. Index `0` represents the
independent variable (time).

This is a developer interface for plot recipe implementations.
"""
function interpret_vars(vars, A)
    if vars === nothing
        if A[:, 1] isa Union{Tuple, AbstractArray}
            vars = collect((DEFAULT_PLOT_FUNC, 0, i) for i in plot_indices(A[:, 1]))
        else
            vars = [(DEFAULT_PLOT_FUNC, 0, 1)]
        end
    end

    if vars isa Base.Integer
        vars = [(DEFAULT_PLOT_FUNC, 0, vars)]
    end

    if vars isa AbstractArray
        tmp = Tuple[]
        for x in vars
            if x isa Tuple
                if x[1] isa Int
                    push!(tmp, tuple(DEFAULT_PLOT_FUNC, x...))
                else
                    push!(tmp, x)
                end
            else
                push!(tmp, (DEFAULT_PLOT_FUNC, 0, x))
            end
        end
        vars = tmp
    end

    if vars isa Tuple
        if vars[end - 1] isa AbstractArray
            if vars[end] isa AbstractArray
                vars = collect(
                    zip(
                        [DEFAULT_PLOT_FUNC for i in eachindex(vars[end - 1])],
                        vars[end - 1], vars[end]
                    )
                )
            else
                vars = [(DEFAULT_PLOT_FUNC, x, vars[end]) for x in vars[end - 1]]
            end
        else
            if vars[2] isa AbstractArray
                vars = [(DEFAULT_PLOT_FUNC, vars[end - 1], y) for y in vars[end]]
            else
                if vars[1] isa Int || symbolic_type(vars[1]) != NotSymbolic()
                    vars = [tuple(DEFAULT_PLOT_FUNC, vars...)]
                else
                    vars = [vars]
                end
            end
        end
    end

    @assert(typeof(vars) <: AbstractArray)
    @assert(eltype(vars) <: Tuple)
    return vars
end

function _var_label(A, x)
    varsyms = variable_symbols(A)
    if symbolic_type(x) != NotSymbolic()
        return string(x)
    elseif !isempty(varsyms) && x isa Integer && x > 0 && x <= length(varsyms)
        return string(varsyms[x])
    elseif x isa Integer
        return x == 0 ? "t" : "u[$x]"
    else
        return string(x)
    end
end

"""
    add_labels!(labels, x, dims, A, strs)

Append the plot label for the variable tuple `x` to `labels`.

This is a developer interface for plot recipe implementations.
"""
function add_labels!(labels, x, dims, A, strs)
    if ((x[2] isa Integer && x[2] == 0) || isequal(x[2], getindepsym_defaultt(A))) &&
            dims == 2 && x[1] === DEFAULT_PLOT_FUNC
        push!(labels, strs[end])
    elseif x[1] !== DEFAULT_PLOT_FUNC
        push!(labels, "f($(join(strs, ',')))")
    else
        push!(labels, "($(join(strs, ',')))")
    end
    return labels
end

"""
    diffeq_to_arrays(A, denseplot, plotdensity, tspan, vars, tscale, plotat)

Convert an `AbstractDiffEqArray` into plot-ready arrays. Returns `(plot_vecs, labels)`.

This is a developer interface for plot recipe implementations.
"""
function diffeq_to_arrays(
        A, denseplot, plotdensity, tspan, vars, tscale, plotat
    )
    if tspan === nothing
        start_idx = 1
        end_idx = length(A.u)
    else
        start_idx = searchsortedfirst(A.t, tspan[1])
        end_idx = searchsortedlast(A.t, tspan[end])
    end

    densetspacer = if tscale in [:ln, :log10, :log2]
        (start, stop, n) -> exp10.(range(log10(start), stop = log10(stop), length = n))
    else
        (start, stop, n) -> range(start; stop = stop, length = n)
    end

    if plotat !== nothing
        plott = plotat
    elseif denseplot
        if tspan === nothing
            plott = collect(densetspacer(A.t[start_idx], A.t[end_idx], plotdensity))
        else
            plott = collect(densetspacer(tspan[1], tspan[end], plotdensity))
        end
    else
        plott = A.t[start_idx:end_idx]
    end

    return solplot_vecs_and_labels(length(vars[1]) - 1, vars, plott, A)
end

"""
    solplot_vecs_and_labels(dims, vars, plott, A)

Build plot vectors and labels for interpreted plotting variables over the
sample points `plott`.

The `dims` argument is accepted for API compatibility and ignored; the plotted
dimension is taken from each series transform's evaluated output.

This is a developer interface for plot recipe implementations.
"""
function solplot_vecs_and_labels(dims, vars, plott, A)
    plot_vecs = []
    labels = String[]
    # Ignore caller-supplied `dims`; recompute from evaluated series output.
    dims = 0
    batch_symbolic_vars = []
    for x in vars
        for j in 2:length(x)
            if (x[j] isa Integer && x[j] == 0) || isequal(x[j], getindepsym_defaultt(A))
            else
                push!(batch_symbolic_vars, x[j])
            end
        end
    end
    batch_symbolic_vars = identity.(batch_symbolic_vars)

    # Use callable if available, otherwise index directly
    has_interp = hasproperty(A, :interp) && A.interp !== nothing
    if has_interp
        indexed_solution = A(plott; idxs = batch_symbolic_vars)
    else
        # For non-interpolating DiffEqArrays, find matching time indices
        # plott should be a subset of A.t in this case
        indexed_solution = A
    end

    idxx = 0
    for x in vars
        tmp = []
        strs = String[]
        for j in 2:length(x)
            if (x[j] isa Integer && x[j] == 0) || isequal(x[j], getindepsym_defaultt(A))
                push!(tmp, plott)
                push!(strs, "t")
            else
                idxx += 1
                if has_interp
                    push!(tmp, indexed_solution[idxx, :])
                else
                    # Direct indexing: extract component from each time point
                    idx = batch_symbolic_vars[idxx]
                    if idx isa Integer
                        push!(tmp, [A.u[ti][idx] for ti in eachindex(plott)])
                    else
                        push!(tmp, [A[idx, ti] for ti in eachindex(plott)])
                    end
                end
                push!(strs, _var_label(A, x[j]))
            end
        end

        f = x[1]
        tmp = map(f, tmp...)
        series_dims = length(tmp[1])
        if isempty(plot_vecs)
            dims = series_dims
        elseif series_dims != dims
            throw(
                ArgumentError(
                    "Plot idxs series must all have the same output dimension, but got $dims and $series_dims. " *
                        "Output dimension is the number of coordinates returned by each series transform " *
                        "(e.g. `(t, u)` is 2-D), not the number of input indices in the idxs tuple."
                )
            )
        end
        tmp = tuple((getindex.(tmp, i) for i in eachindex(tmp[1]))...)
        for i in eachindex(tmp)
            if length(plot_vecs) < i
                push!(plot_vecs, [])
            end
            push!(plot_vecs[i], tmp[i])
        end
        add_labels!(labels, x, dims, A, strs)
    end

    plot_vecs = [hcat(x...) for x in plot_vecs]
    return plot_vecs, labels
end

@recipe function f(
        VA::AbstractDiffEqArray;
        denseplot = (
            hasproperty(VA, :dense) && VA.dense &&
                hasproperty(VA, :interp) && VA.interp !== nothing
        ),
        plotdensity = max(1000, 10 * length(VA.u)),
        tspan = nothing, plotat = nothing,
        idxs = nothing
    )

    idxs_input = idxs === nothing ? plottable_indices(VA.u[1]) : idxs
    if !(idxs_input isa Union{Tuple, AbstractArray})
        vars = interpret_vars([idxs_input], VA)
    else
        vars = interpret_vars(idxs_input, VA)
    end

    tdir = sign(VA.t[end] - VA.t[1])
    xflip --> tdir < 0
    seriestype --> :path

    tscale = get(plotattributes, :xscale, :identity)
    plot_vecs, labels = diffeq_to_arrays(
        VA, denseplot, plotdensity, tspan, vars, tscale, plotat
    )

    # Axis labels for tuple-style idxs
    if idxs_input isa Tuple && vars[1][1] === DEFAULT_PLOT_FUNC
        for (guide, idx) in [(:xguide, 2), (:yguide, 3)]
            if idx <= length(vars[1])
                guide --> _var_label(VA, vars[1][idx])
            end
        end
        if length(vars[1]) > 3
            zguide --> _var_label(VA, vars[1][4])
        end
    end

    # Default xguide for time-vs-variable plots
    if all(
            x -> (x[2] isa Integer && x[2] == 0) ||
                isequal(x[2], getindepsym_defaultt(VA)), vars
        )
        xguide --> "$(getindepsym_defaultt(VA))"
        if tspan === nothing
            if tdir > 0
                xlims --> (VA.t[1], VA.t[end])
            else
                xlims --> (VA.t[end], VA.t[1])
            end
        else
            xlims --> (tspan[1], tspan[end])
        end
    end

    label --> reshape(labels, 1, length(labels))
    (plot_vecs...,)
end
@recipe function f(VA::DiffEqArray{T, 1}) where {T}
    VA.t, VA.u
end
## broadcasting

struct VectorOfArrayStyle{N} <: Broadcast.AbstractArrayStyle{N} end # N is only used when voa sees other abstract arrays
VectorOfArrayStyle{N}(::Val{N}) where {N} = VectorOfArrayStyle{N}()
VectorOfArrayStyle(::Val{N}) where {N} = VectorOfArrayStyle{N}()

# The order is important here. We want to override Base.Broadcast.DefaultArrayStyle to return another Base.Broadcast.DefaultArrayStyle.
Broadcast.BroadcastStyle(a::VectorOfArrayStyle, ::Base.Broadcast.DefaultArrayStyle{0}) = a
function Broadcast.BroadcastStyle(
        ::VectorOfArrayStyle{N},
        a::Base.Broadcast.DefaultArrayStyle{M}
    ) where {M, N}
    return Base.Broadcast.DefaultArrayStyle(Val(max(M, N)))
end
function Broadcast.BroadcastStyle(
        ::VectorOfArrayStyle{N},
        a::Base.Broadcast.AbstractArrayStyle{M}
    ) where {M, N}
    return typeof(a)(Val(max(M, N)))
end
function Broadcast.BroadcastStyle(
        ::VectorOfArrayStyle{M},
        ::VectorOfArrayStyle{N}
    ) where {M, N}
    return VectorOfArrayStyle(Val(max(M, N)))
end
function Broadcast.BroadcastStyle(::Type{<:AbstractVectorOfArray{T, N}}) where {T, N}
    return VectorOfArrayStyle{N}()
end

# Prefer a full-rank operand that spans the combined outer axis, so a singleton
# wrapped operand cannot determine the result's slice count or parent layout.
@inline function find_VoA_parent(args::Tuple{Any, Vararg}, rank, outer_length, fallback = nothing)
    arg = first(args)
    if arg isa AbstractVectorOfArray && ndims(arg) == rank
        storage = arg isa AbstractDiffEqArray ? arg.u : parent(arg)
        length(storage) == outer_length && return storage
        fallback = isnothing(fallback) ? storage : fallback
    end
    return find_VoA_parent(Base.tail(args), rank, outer_length, fallback)
end

@inline function find_VoA_parent(::Tuple{}, rank, outer_length, fallback)
    fallback === nothing && throw(ArgumentError("broadcast has no full-rank VectorOfArray operand"))
    return fallback
end

# Throws `DimensionMismatch` unless `bc` broadcasts to the axes of `dest`.
@inline function check_broadcast_destination(
        dest::AbstractVectorOfArray, bc::Broadcast.Broadcasted
    )
    Broadcast.instantiate(Broadcast.Broadcasted(bc.f, bc.args, axes(dest)))
    return nothing
end

# Instantiate the inner broadcast against the axes of the destination slice `inner`.
@inline function instantiate_slice(inner_bc::Broadcast.Broadcasted, inner)
    return Broadcast.instantiate(Broadcast.Broadcasted(inner_bc.f, inner_bc.args, axes(inner)))
end

# Materialize the inner broadcast into a new static array of the type of `inner`.
@inline function materialize_static_slice(inner, inner_bc::Broadcast.Broadcasted)
    unpacked = instantiate_slice(inner_bc, inner)
    return StaticArraysCore.similar_type(inner)(unpacked[j] for j in eachindex(unpacked))
end

# Every slice of the destination reads a reused operand, so one that shares storage with
# a slice written earlier would be read after that write. `stage_reused_sources` copies
# such operands once; it leaves operands that are disjoint from the destination alone.
# With `ordered`, slices are written in order and the last one is only written once
# every other slice has read the operand, so it does not need to be compared.
@inline function stage_reused_sources(
        dest::AbstractVectorOfArray, bc::Broadcast.Broadcasted, n::Val, ordered::Bool
    )
    length(dest.u) > 1 || return bc
    return stage_source(dest.u, bc, n, ordered)
end
function stage_source(u, bc::Broadcast.Broadcasted{S}, n, ordered) where {S}
    args = map(arg -> stage_source(u, arg, n, ordered), bc.args)
    return Broadcast.Broadcasted{S}(bc.f, args, bc.axes)
end
stage_source(u, x, n, ordered) = x
function stage_source(u, x::AbstractArray, n, ordered)
    return is_reused(x, n) && overlaps_destination(u, x, ordered) ? detached_copy(x) : x
end

# `copy` of a `VectorOfArray` shares the inner arrays.
detached_copy(x) = copy(x)
detached_copy(x::AbstractVectorOfArray) = VectorOfArray(map(detached_copy, x.u))

# Whether every destination slice reads the same entries of `x`.
is_reused(x::AbstractArray{T, M}, ::Val{N}) where {T, M, N} = M < N || size(x, N) == 1
function is_reused(x::AbstractVectorOfArray{T, M}, ::Val{N}) where {T, M, N}
    return M == N ? length(x.u) == 1 : M < N || size(x, N) == 1
end

# Calls `pred` on the id of each allocation behind `x`, following the parents of views,
# reshapes, transposes and permutations, and stops at the first `true`.
any_storage_id(pred::P, x::Array) where {P} = any(pred, Base.dataids(x))
function any_storage_id(pred::P, x::AbstractArray) where {P}
    any(pred, Base.dataids(x)) && return true
    p = parent(x)
    return p !== x && any_storage_id(pred, p)
end
function any_storage_id(pred::P, x::SubArray{T, M, <:VectorOfArray{T, N}}) where {P, T, M, N}
    any(pred, Base.dataids(x)) && return true
    p = parent(x)
    indices = parentindices(x)
    if N > 1 && indices isa Tuple{Vararg{Union{Int, AbstractArray{Int}}, N}} &&
            last(indices) isa Int
        any_storage_id(pred, p.u) && return true
        slice = p.u[last(indices)]
        return slice isa AbstractArray && any_storage_id(pred, slice)
    end
    return any_storage_id(pred, p)
end
function any_storage_id(pred::P, x::AbstractVectorOfArray) where {P}
    any_storage_id(pred, x.u) && return true
    for slice in x.u
        slice isa AbstractArray && any_storage_id(pred, slice) && return true
    end
    return false
end

# Writes land in the slices that are mutable arrays and, for the other slices, in `u`.
function any_destination_id(pred::P, u, ordered) where {P}
    any_storage_id(pred, u) && return true
    for k in firstindex(u):(ordered ? lastindex(u) - 1 : lastindex(u))
        slice = u[k]
        slice isa AbstractArray && ArrayInterface.ismutable(slice) &&
            any_storage_id(pred, slice) && return true
    end
    return false
end

function overlaps_destination_hashed(u, x, ordered)
    ids = Set{UInt}()
    any_destination_id(id -> (push!(ids, id); false), u, ordered)
    return any_storage_id(in(ids), x)
end

overlaps_destination(u, x::AbstractVectorOfArray, ordered) = overlaps_destination_hashed(u, x, ordered)
overlaps_destination(u, x::Array, ordered) = any_destination_id(in(Base.dataids(x)), u, ordered)

function overlaps_destination(u, x::AbstractArray, ordered)
    ids = UInt[]
    # A wrapper can reach many slices. Keep linear membership bounded before hashing.
    many_ids = any_storage_id(x) do id
        id in ids && return false
        length(ids) == 8 && return true
        push!(ids, id)
        return false
    end
    many_ids && return overlaps_destination_hashed(u, x, ordered)
    return any_destination_id(in(ids), u, ordered)
end
@inline function Base.copy(bc::Broadcast.Broadcasted{<:VectorOfArrayStyle})
    bc = Broadcast.flatten(bc)
    broadcast_axes = axes(bc)
    outer_length = length(last(broadcast_axes))
    parent = find_VoA_parent(bc.args, ndims(bc), outer_length)
    u = if parent isa AbstractVector
        map(1:outer_length) do i
            copy(unpack_voa(bc, i, Val(ndims(bc))))
        end
    else
        map(enumerate(Iterators.product(axes(parent)...))) do (i, _)
            copy(unpack_voa(bc, i, Val(ndims(bc))))
        end
    end
    return VectorOfArray(rewrap(parent, u))
end

rewrap(::Array, u) = u
rewrap(parent, u) = convert(typeof(parent), u)

for type in (
        Broadcast.Broadcasted{<:VectorOfArrayStyle},
        Broadcast.Broadcasted{<:Broadcast.DefaultArrayStyle},
    )
    @eval @inline function Base.copyto!(
            dest::AbstractVectorOfArray,
            bc::$type
        )
        bc = Broadcast.flatten(bc)
        check_broadcast_destination(dest, bc)
        sources = stage_reused_sources(dest, bc, Val(ndims(dest)), true)
        return copyto_voa_slices!(dest, sources)
    end
end

# Staging can change operand types. Specialize the slice loop on the resulting broadcast.
@noinline function copyto_voa_slices!(dest::AbstractVectorOfArray, sources::Broadcast.Broadcasted)
    @inbounds for i in 1:length(dest.u)
        # Use dest.u[i] directly to get the actual inner array without
        # zero-padding (dest[:, i] zero-pads ragged arrays, causing
        # DimensionMismatch when the source inner array has a different size)
        inner = dest.u[i]
        if inner isa AbstractArray
            if ArrayInterface.ismutable(inner)
                Broadcast.materialize!(inner, unpack_voa(sources, i, Val(ndims(dest))))
            else
                inner_bc = unpack_voa(sources, i, Val(ndims(dest)))
                unpacked = instantiate_slice(inner_bc, inner)
                arr_type = StaticArraysCore.similar_type(inner)
                dest.u[i] = if length(unpacked) == 1 && length(inner) == 1
                    arr_type(unpacked[1])
                elseif length(unpacked) == 1
                    fill(copy(unpacked), arr_type)
                else
                    arr_type(unpacked[j] for j in eachindex(unpacked))
                end
            end
        else
            dest.u[i] = copy(unpack_voa(sources, i, Val(ndims(dest))))
        end
    end
    return dest
end

struct _UnpackVOA{N} end
@inline (::_UnpackVOA{N})(bc, i) where {N} = unpack_voa(bc, i, Val(N))

@inline function Base.mapreduce(
        f, op, bc::Broadcast.Broadcasted{VectorOfArrayStyle{D}};
        dims = :, init = Base._InitialValue()
    ) where {D}
    if !(dims isa Colon)
        return mapreduce(f, op, copy(bc); dims, init)
    end
    return _mapreduce_bc_homog(f, op, _UnpackVOA{D}(), bc, length(last(axes(bc))), init)
end

## broadcasting utils

"""
    narrays(A...)

Retrieve number of arrays in the AbstractVectorOfArrays of a broadcast.
"""
narrays(A) = 0
narrays(A::AbstractVectorOfArray) = length(A.u)
narrays(bc::Broadcast.Broadcasted) = _narrays(bc.args)
narrays(A, Bs...) = common_length(narrays(A), _narrays(Bs))

function common_length(a, b)
    return a == 0 ? b :
        (
            b == 0 ? a :
            (
                a == b ? a :
                throw(DimensionMismatch("number of arrays must be equal"))
            )
        )
end

_narrays(args::AbstractVectorOfArray) = length(args.u)
@inline _narrays(args::Tuple) = common_length(narrays(args[1]), _narrays(Base.tail(args)))
_narrays(args::Tuple{Any}) = _narrays(args[1])
_narrays(::Any) = 0

# Slice along the destination's outer dimension; lower-dimensional arguments
# broadcast across all inner arrays.
@inline function unpack_voa(bc::Broadcast.Broadcasted, i, n)
    return Broadcast.Broadcasted(bc.f, unpack_args_voa(i, n, bc.args))
end
unpack_voa(x, ::Any, ::Any) = x
function unpack_voa(x::AbstractVectorOfArray{T, M}, i, n::Val{N}) where {T, M, N}
    # A wrapper left in the inner broadcast hands static materializers its dynamic axes.
    if M < N
        length(x.u) == 1 && return x.u[1]
        # GPU kernels cannot capture a host wrapper view; stack slices on their backend.
        any(u -> u isa GPUArraysCore.AnyGPUArray, x.u) && return stack(x.u)
        return view(x, ntuple(_ -> Colon(), Val(M))...)
    end
    M == N && return x.u[length(x.u) == 1 ? 1 : i]
    # The outer axis is a trailing singleton here, so slice the sole inner array.
    return unpack_voa(x.u[1], i, n)
end
function unpack_voa(x::AbstractArray{T, M}, i, ::Val{N}) where {T, M, N}
    M < N && return x
    return @view x[
        ntuple(_ -> Colon(), Val(N - 1))...,
        size(x, N) == 1 ? 1 : i,
        ntuple(_ -> 1, Val(M - N))...,
    ]
end

@inline function unpack_args_voa(i, n, args::Tuple)
    return (unpack_voa(args[1], i, n), unpack_args_voa(i, n, Base.tail(args))...)
end
unpack_args_voa(::Any, ::Any, args::Tuple{}) = ()

"""
    VA

Shorthand constructor marker for `VectorOfArray`. Load
`RecursiveArrayToolsShorthandConstructors` to enable `VA[arrays...]` syntax.

# Examples

```julia
using RecursiveArrayToolsShorthandConstructors
A = VA[[1, 2], [3, 4]]
A == VectorOfArray([[1, 2], [3, 4]])
```
"""
struct VA end
