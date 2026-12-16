"""
    RecursiveArrayToolsArrayPartitionAnyAll

Install partition-wise `any` and `all` methods for CPU, mixed-storage and nested
`ArrayPartition` layouts. GPUArrays-based backends automatically enable public
methods for partitions whose immediate blocks are all GPU arrays. The broader
methods are opt-in because they can invalidate compiled code on older Julia
versions.

```julia
using RecursiveArrayToolsArrayPartitionAnyAll
```
"""
module RecursiveArrayToolsArrayPartitionAnyAll

using RecursiveArrayTools: ArrayPartition

for op in (:any, :all)
    @eval begin
        Base.$op(f::Function, A::ArrayPartition) = $op(x -> $op(f, x), A.x)
        Base.$op(f, A::ArrayPartition) = $op(x -> f(x), A)
        Base.$op(A::ArrayPartition) = $op(identity, A)
    end
end

end
