__precompile__()
"""
    RecursiveArrayTools

Array types and utilities for working with recursively nested arrays. The package
provides array-compatible wrappers such as [`VectorOfArray`](@ref), [`DiffEqArray`](@ref),
[`ArrayPartition`](@ref), and [`NamedArrayPartition`](@ref).
"""
module RecursiveArrayTools

    using ArrayInterface: ArrayInterface
    using LinearAlgebra: LinearAlgebra, Adjoint, I, LU, LowerTriangular, Transpose,
        Tridiagonal, UnitLowerTriangular,
        UnitUpperTriangular, UpperTriangular, ldiv!, mul!
    using RecipesBase: RecipesBase, @recipe
    using SciMLPublic: @public
    using SciMLStructures: SciMLStructures, Tunable
    using StaticArraysCore: StaticArraysCore
    using SymbolicIndexingInterface: SymbolicIndexingInterface, ArraySymbolic,
        NotSymbolic, ParameterIndexingProxy, ParameterTimeseriesCollection,
        ScalarSymbolic, SymbolCache, Timeseries, all_variable_symbols, getu,
        independent_variable_symbols, is_parameter, is_timeseries_parameter,
        observed, parameter_values, symbolic_container, symbolic_type,
        variable_symbols

    import Adapt

    """
        AbstractVectorOfArray{T, N, A}

    An AbstractVectorOfArray is an object which represents arrays of arrays,
    and arbitrary recursive nesting of arrays, as a single array-like object.
    Thus a canonical example of an AbstractVectorOfArray is something of the
    form `VectorOfArray([[1,2],[3,4]])`, which "acts" like the matrix `[1 3; 2 4]`
    where the data is stored and accessed in a column-ordered fashion (as is typical
    in Julia), but the actual matrix is never constructed and instead lazily represented
    through the type.

    An AbstractVectorOfArray subtype should match the following behaviors.

    !!! note

        As of v4.0, `AbstractVectorOfArray <: AbstractArray`. Linear indexing `A[i]`
        now returns the `i`th element in column-major order, matching standard Julia
        `AbstractArray` behavior. To access the `i`th inner array, use `A.u[i]` or
        `A[:, i]`. For ragged arrays (inner arrays of different sizes), `size(A)`
        reports the maximum size in each dimension and out-of-bounds elements are
        interpreted as zero (sparse representation). This means all standard linear
        algebra operations work out of the box.

    ## Fields

    Concrete subtypes must expose the following field:

      - `u`, an indexable collection holding the inner arrays. The last index of
        the array interface selects an entry of `u`.

    Concrete subtypes must also implement `size`, `getindex`, and `setindex!` as
    appropriate for their storage. They must preserve the column-major convention:
    `A[I..., j]` indexes `A.u[j]`, and `A[:, j]` returns that inner array (or its
    rectangular, zero-padded view when the inner arrays are ragged). The generic
    copying, filling, conversion, and component-series functions in
    `RecursiveArrayTools` are defined in terms of this contract.

    ## Array Interface

    The general operations are as follows. Use

    ```julia
    A.u[j]
    ```

    to access the `j`th array. For multidimensional systems, this
    will address first by component and lastly by time, and thus

    ```julia
    A[i, j]
    ```

    will be the `i`th component at array `j`. Hence, `A[j][i] == A[i, j]`. This is done
    because Julia is column-major, so the leading dimension should be contiguous in memory.
    If the independent variables had shape (for example, was a matrix), then `i` is the
    linear index. We can also access solutions with shape:

    ```julia
    A[i, k, j]
    ```

    gives the `[i,k]` component of the system at array `j`. The colon operator is
    supported, meaning that

    ```julia
    A[i, :]
    ```

    gives the timeseries for the `i`th component.

    ## Using the AbstractArray Interface

    The `AbstractArray` interface can be directly used. For example, for a vector
    system of variables `A[i,j]` is a matrix with rows being the variables and
    columns being the timepoints. Operations like `A'` will
    transpose the solution type. Functionality written for `AbstractArray`s can
    directly use this. For example, the Base `cov` function computes correlations
    amongst columns, and thus:

    ```julia
    cov(A)
    ```

    computes the correlation of the system state in time, whereas

    ```julia
    cov(A, 2)
    ```

    computes the correlation between the variables. Similarly, `mean(A,2)` is the
    mean of the variable in time, and `var(A,2)` is the variance. Other statistical
    functions and packages which work on `AbstractArray` types will work on the
    solution type.

    ## Conversions

    At anytime, a true `Array` can be created using `Array(A)`, or more generally `stack(A)`
    to make the array type match the internal array type (for example, if `A` is an array
    of GPU arrays, `stack(A)` will be a GPU array).
    """
    abstract type AbstractVectorOfArray{T, N, A} <: AbstractArray{T, N} end

    Base._parentsmatch(::AbstractArray, ::AbstractVectorOfArray) = false
    Base._parentsmatch(::AbstractVectorOfArray, ::AbstractArray) = false
    Base._parentsmatch(::AbstractVectorOfArray, ::AbstractVectorOfArray) = false

    """
        AbstractDiffEqArray{T, N, A} <: AbstractVectorOfArray{T, N, A}

    An AbstractVectorOfArray object which has extra information of a time array `A.t`
    in order to specify a time series. A canonical AbstractDiffEqArray is for example
    the pairing `DiffEqArray([[1,2],[3,4]],[1.0,2.0])` which means that at time 1.0
    the values were `[1,2]` and at time 2.0 the values were `[3,4]`.

    An AbstractDiffEqArray has all of the same behaviors as an AbstractVectorOfArray with
    the additional properties:

    ## Fields

    Concrete subtypes of AbstractDiffEqArray add the following fields:

      - `t`, the time corresponding to each entry of `u`.
      - `p`, the parameter values associated with the saved states.
      - `sys`, symbolic-indexing metadata such as a `SymbolCache`, or `nothing`.
      - `discretes`, discrete parameter timeseries, or `nothing`.
      - `interp`, an interpolation object for dense output, or `nothing`.
      - `dense`, whether dense interpolation is available.

    The lengths of `u` and `t` must stay aligned when the container is resized or
    otherwise mutated. A subtype with a non-`nothing` `interp` field must accept
    the callable interface below; otherwise calling it should report that no
    interpolation data is available.

    ## Callable Interface

    When `interp` is not `nothing`, the array supports callable syntax for interpolation:

    ```julia
    da(t)                           # interpolate at time t
    da(t, Val{1})                   # first derivative at time t
    da(t; idxs=1)                   # interpolate component 1
    da(t; idxs=[1,2])              # interpolate components 1 and 2
    da(t; continuity=:right)        # right-continuity at discontinuities
    ```

    The interpolation object is called as `interp(t, idxs, deriv, p, continuity)`.
    """
    abstract type AbstractDiffEqArray{T, N, A} <: AbstractVectorOfArray{T, N, A} end

    """
        AbstractRaggedVectorOfArray{T, N, A}

    Abstract supertype for ragged (non-rectangular) vector-of-array types that
    preserve the true ragged structure without zero-padding. Unlike
    `AbstractVectorOfArray`, this does **not** subtype `AbstractArray` — indexing
    returns actual stored data and `A[:, i]` gives the `i`-th inner array with
    its original size.

    # Developer Interface

    Concrete subtypes must expose an indexable `u` collection containing the
    stored inner arrays. They preserve each inner array's true shape and should
    implement the ragged indexing, iteration, copying, and broadcasting behavior
    documented by `RecursiveArrayToolsRaggedArrays`. They must not introduce
    zero-padding or claim the rectangular `AbstractArray` interface.

    This is a developer API for packages implementing ragged array containers.
    Concrete implementations belong in `RecursiveArrayToolsRaggedArrays` to
    avoid method invalidations on the root package's hot path. Application code
    should construct `RaggedVectorOfArray` rather than subtype this interface.
    """
    abstract type AbstractRaggedVectorOfArray{T, N, A} end

    """
        AbstractRaggedDiffEqArray{T, N, A} <: AbstractRaggedVectorOfArray{T, N, A}

    Abstract supertype for ragged diff-eq arrays that carry a time vector `t`,
    parameters `p`, and symbolic system `sys` alongside ragged solution data.

    # Developer Interface

    Subtypes must satisfy the `AbstractRaggedVectorOfArray` contract and expose
    `t`, `p`, and `sys` metadata compatible with `DiffEqArray`. They may also
    expose `discretes`, `interp`, and `dense` fields for discrete parameters and
    interpolation. The metadata must remain aligned with the entries of `u`
    whenever the container is mutated. Application code should use the generic
    symbolic-indexing methods on the subtype rather than inspecting these fields
    directly.
    Application code should construct `RaggedDiffEqArray` instead of subtyping
    this interface.
    """
    abstract type AbstractRaggedDiffEqArray{T, N, A} <: AbstractRaggedVectorOfArray{T, N, A} end

    include("utils.jl")
    include("vector_of_array.jl")
    include("array_partition.jl")
    include("named_array_partition.jl")
    include("scimlstructures.jl")

    function Base.show(io::IO, x::ArrayPartition)
        return invoke(show, Tuple{typeof(io), Any}, io, x)
    end
    # AbstractVectorOfArray uses AbstractArray's show

    import GPUArraysCore
    # GPU conversion via stack (stays on device, avoids materializing dense Array).
    # Only define convert — do NOT define a constructor (::Type{<:AbstractGPUArray})(::AbstractVectorOfArray)
    # because it creates an unresolvable ambiguity with CUDA.jl's CuArray(::AbstractArray{T,N}).
    # Instead, the KernelAbstractions extension defines the concrete CuArray dispatch.
    Base.convert(::Type{T}, VA::AbstractVectorOfArray) where {T <: GPUArraysCore.AnyGPUArray} = T(stack(VA.u))

    export VectorOfArray, VA, DiffEqArray, AbstractVectorOfArray, AbstractDiffEqArray,
        AllObserved, vecarr_to_vectors, tuples

    # Plotting helpers (used by SciMLBase recipe delegation)
    export DEFAULT_PLOT_FUNC, plottable_indices, plot_indices, getindepsym_defaultt,
        interpret_vars, add_labels!, diffeq_to_arrays, solplot_vecs_and_labels

    export recursivecopy, recursivecopy!, recursivecopyto!, recursivefill!, vecvecapply,
        copyat_or_push!,
        vecvec_to_mat, recursive_one, recursive_mean, recursive_bottom_eltype,
        recursive_unitless_bottom_eltype, recursive_unitless_eltype

    export ArrayPartition, AP, NamedArrayPartition

    @public AbstractRaggedVectorOfArray, AbstractRaggedDiffEqArray

    include("precompilation.jl")

end # module
