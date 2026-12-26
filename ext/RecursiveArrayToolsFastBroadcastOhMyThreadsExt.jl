module RecursiveArrayToolsFastBroadcastOhMyThreadsExt

using RecursiveArrayTools
using FastBroadcast
using FastBroadcast: Threaded
using OhMyThreads: TeamScheduler, tforeach
using StaticArraysCore

const AbstractVectorOfSArray = AbstractVectorOfArray{
    T, N, <:AbstractVector{<:StaticArraysCore.SArray},
} where {T, N}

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
                dst.u[i] = RecursiveArrayTools.materialize_static_slice(
                    dst.u[i], RecursiveArrayTools.unpack_voa(sources, i, Val(ndims(dst)))
                )
            end
        else
            Broadcast.materialize!(dst, bc)
        end
        return dst
    end
end

end # module
