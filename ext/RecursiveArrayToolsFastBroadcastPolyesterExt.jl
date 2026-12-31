module RecursiveArrayToolsFastBroadcastPolyesterExt

using RecursiveArrayTools
using FastBroadcast
using FastBroadcast: Serial, Threaded
using Polyester
using StaticArraysCore

const AbstractVectorOfSArray = AbstractVectorOfArray{
    T, N, <:AbstractVector{<:StaticArraysCore.SArray},
} where {T, N}

@inline function _polyester_fast_materialize!(
        dst::AbstractVectorOfSArray,
        bc::Broadcast.Broadcasted{S}
    ) where {S}
    if FastBroadcast.use_fast_broadcast(S)
        RecursiveArrayTools.check_broadcast_destination(dst, bc)
        rank = Val(ndims(dst))
        prepared = RecursiveArrayTools.prepare_voa_broadcast(bc, rank, length(dst.u))
        @batch for i in 1:length(dst.u)
            dst.u[i] = RecursiveArrayTools.materialize_static_slice(
                dst.u[i], RecursiveArrayTools.unpack_voa(prepared, i, rank)
            )
        end
    else
        Broadcast.materialize!(dst, bc)
    end
    return dst
end

# FastBroadcast 2 threads with OhMyThreads; see
# RecursiveArrayToolsFastBroadcastOhMyThreadsExt.
@static if pkgversion(FastBroadcast) < v"2"
    @inline function FastBroadcast.fast_materialize!(
            ::Threaded, dst::AbstractVectorOfSArray,
            bc::Broadcast.Broadcasted{S}
        ) where {S}
        return _polyester_fast_materialize!(dst, bc)
    end

    # Disambiguation: this method is more specific than both the base ext's
    # (::Threaded, ::AbstractVectorOfArray, ::Broadcasted) fallback and
    # the above (::Threaded, ::AbstractVectorOfSArray, ::Broadcasted{S}).
    @inline function FastBroadcast.fast_materialize!(
            ::Threaded, dst::AbstractVectorOfSArray,
            bc::Broadcast.Broadcasted
        )
        return _polyester_fast_materialize!(dst, bc)
    end
end

end # module
