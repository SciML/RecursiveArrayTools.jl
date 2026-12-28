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
            tforeach(1:length(dst.u); scheduler = TeamScheduler()) do i
                unpacked = RecursiveArrayTools.unpack_voa(bc, i)
                k = RecursiveArrayTools._column_index(dst.u, i)
                dst.u[k] = StaticArraysCore.similar_type(dst.u[k])(
                    unpacked[j]
                        for j in eachindex(unpacked)
                )
            end
        else
            Broadcast.materialize!(dst, bc)
        end
        return dst
    end
end

end # module
