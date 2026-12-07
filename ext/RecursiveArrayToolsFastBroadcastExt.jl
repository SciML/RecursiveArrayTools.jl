module RecursiveArrayToolsFastBroadcastExt

using RecursiveArrayTools
using FastBroadcast
using FastBroadcast: Serial, Threaded
using StaticArraysCore

const AbstractVectorOfSArray = AbstractVectorOfArray{
    T, N, <:AbstractVector{<:StaticArraysCore.SArray},
} where {T, N}

@inline function FastBroadcast.fast_materialize!(
        ::Serial, dst::AbstractVectorOfSArray,
        bc::Broadcast.Broadcasted{S}
    ) where {S}
    if FastBroadcast.use_fast_broadcast(S)
        if RecursiveArrayTools.check_broadcast_destination(dst, bc)
            copied = RecursiveArrayTools.copy_reused_sources(bc, Val(ndims(dst)))
            FastBroadcast.fast_materialize!(Serial(), dst, copied)
            return dst
        end
        for i in 1:length(dst.u)
            inner_bc = RecursiveArrayTools.unpack_voa(bc, i, Val(ndims(dst)))
            unpacked = Broadcast.instantiate(
                Broadcast.Broadcasted(inner_bc.f, inner_bc.args, axes(dst.u[i]))
            )
            dst.u[i] = StaticArraysCore.similar_type(dst.u[i])(
                unpacked[j]
                    for j in eachindex(unpacked)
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
# load Polyester.jl for threaded broadcasting.
@inline function FastBroadcast.fast_materialize!(
        ::Threaded, dst::AbstractVectorOfArray,
        bc::Broadcast.Broadcasted
    )
    # When Polyester is loaded, RecursiveArrayToolsFastBroadcastPolyesterExt
    # defines more-specific methods for AbstractVectorOfSArray, so reaching
    # this method with an SArray VoA means Polyester is not loaded.
    if dst isa AbstractVectorOfSArray
        error(
            "Threaded FastBroadcast on VectorOfArray{SArray} requires Polyester.jl. " *
                "Add `using Polyester` to enable threaded broadcasting, or use " *
                "`@.. thread=false` for serial broadcasting."
        )
    end
    return FastBroadcast.fast_materialize!(Serial(), dst, bc)
end

end # module
