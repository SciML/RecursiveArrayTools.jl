module RecursiveArrayToolsFastBroadcastExt

using RecursiveArrayTools
using FastBroadcast
using FastBroadcast: Serial, Threaded
using StaticArraysCore

const AbstractVectorOfSArray = AbstractVectorOfArray{
    T, N, <:AbstractVector{<:StaticArraysCore.SArray},
} where {T, N}

const THREADS_PACKAGE = pkgversion(FastBroadcast) < v"2" ? "Polyester" : "OhMyThreads"

@inline function FastBroadcast.fast_materialize!(
        ::Serial, dst::AbstractVectorOfSArray,
        bc::Broadcast.Broadcasted{S}
    ) where {S}
    if FastBroadcast.use_fast_broadcast(S)
        RecursiveArrayTools.check_broadcast_destination(dst, bc)
        rank = Val(ndims(dst))
        outer_length = length(dst.u)
        prepared = RecursiveArrayTools.prepare_voa_broadcast(bc, rank, outer_length)
        for i in 1:outer_length
            dst.u[i] = RecursiveArrayTools.materialize_static_slice(
                dst.u[i], RecursiveArrayTools.unpack_voa(prepared, i, rank)
            )
        end
    else
        Broadcast.materialize!(dst, bc)
    end
    return dst
end

# Fallback for non-SArray VectorOfArray: the generic threaded path splits along
# the last axis via views, which does not correctly partition work for
# VectorOfArray. Fall back to serial broadcasting.
# For SArray VectorOfArray, throw an informative error telling the user to
# load the package that threads FastBroadcast.
@inline function FastBroadcast.fast_materialize!(
        ::Threaded, dst::AbstractVectorOfArray,
        bc::Broadcast.Broadcasted
    )
    # When THREADS_PACKAGE is loaded, its extension defines more-specific methods
    # for AbstractVectorOfSArray, so reaching this method with an SArray VoA means
    # it is not loaded.
    if dst isa AbstractVectorOfSArray
        error(
            "Threaded FastBroadcast on VectorOfArray{SArray} requires $THREADS_PACKAGE.jl. " *
                "Add `using $THREADS_PACKAGE` to enable threaded broadcasting, or use " *
                "`@.. thread=false` for serial broadcasting."
        )
    end
    return FastBroadcast.fast_materialize!(Serial(), dst, bc)
end

end # module
