module RecursiveArrayToolsFastBroadcastOhMyThreadsExt

using RecursiveArrayTools
using FastBroadcast
using FastBroadcast: Threaded
using OhMyThreads: TeamScheduler, tforeach
using StaticArraysCore

const AbstractVectorOfSArray = AbstractVectorOfArray{
    T, N, <:AbstractVector{<:StaticArraysCore.SArray},
} where {T, N}

@inline function materialize_inner(inner, bc, i, n)
    inner_bc = RecursiveArrayTools.unpack_voa(bc, i, n)
    unpacked = Broadcast.instantiate(
        Broadcast.Broadcasted(inner_bc.f, inner_bc.args, axes(inner))
    )
    return StaticArraysCore.similar_type(inner)(unpacked[j] for j in eachindex(unpacked))
end

# FastBroadcast 1 threads with Polyester; see
# RecursiveArrayToolsFastBroadcastPolyesterExt.
@static if pkgversion(FastBroadcast) >= v"2"
    @inline function FastBroadcast.fast_materialize!(
            ::Threaded, dst::AbstractVectorOfSArray,
            bc::Broadcast.Broadcasted{S}
        ) where {S <: Union{Nothing, Broadcast.BroadcastStyle}}
        if FastBroadcast.use_fast_broadcast(S)
            RecursiveArrayTools.check_broadcast_destination(dst, bc)
            sources = RecursiveArrayTools.stage_reused_sources(
                dst, bc, Val(ndims(dst)), false
            )
            tforeach(eachindex(dst.u); scheduler = TeamScheduler()) do i
                dst.u[i] = materialize_inner(dst.u[i], sources, i, Val(ndims(dst)))
            end
        else
            Broadcast.materialize!(dst, bc)
        end
        return dst
    end
end

end # module
