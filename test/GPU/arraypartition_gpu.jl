using RecursiveArrayTools, RecursiveArrayToolsArrayPartitionAnyAll, ArrayInterface, CUDA, Adapt, Test
CUDA.allowscalar(false)

# Test indexing with colon
a = (CUDA.zeros(5), CUDA.zeros(5))
pA = ArrayPartition(a)
pA[:, :]

# Indexing with boolean masks does not work yet
mask = pA .> 0
# pA[mask]

# Test recursive filling is done using GPU kernels and not scalar indexing
RecursiveArrayTools.recursivefill!(pA, true)
@test all(pA .== true)

# Test that regular filling is done using GPU kernels and not scalar indexing
fill!(pA, false)
@test all(pA .== false)

a = ArrayPartition(([1.0f0] |> cu, [2.0f0] |> cu, [3.0f0] |> cu))
b = ArrayPartition(([0.0f0] |> cu, [0.0f0] |> cu, [0.0f0] |> cu))
@. a + b

# Test adapt from ArrayPartition with CuArrays to ArrayPartition with CPU arrays

a = CuArray(Float64.([1.0, 2.0, 3.0, 4.0]))
b = CuArray(Float64.([1.0, 2.0, 3.0, 4.0]))
part_a_gpu = ArrayPartition(a, b)
part_a = adapt(Array{Float32}, part_a_gpu)

c = Float32.([1.0, 2.0, 3.0, 4.0])
d = Float32.([1.0, 2.0, 3.0, 4.0])
part_b = ArrayPartition(c, d)

@test part_a == part_b # Test equality

for i in 1:length(part_a.x)
    sub_a = part_a.x[i]
    sub_b = part_b.x[i]
    @test sub_a == sub_b # Test for value equality in sub-arrays
    @test typeof(sub_a) === typeof(sub_b) # Test type equality
end

x = ArrayPartition((CUDA.zeros(2), CUDA.zeros(2)))
@test ArrayInterface.zeromatrix(x) isa CuMatrix
@test size(ArrayInterface.zeromatrix(x)) == (4, 4)
@test maximum(abs, x) == 0.0f0

# Lazy Broadcasted mapreduce must stay on the GPU without scalar indexing
ap1 = ArrayPartition(CuArray(Float32[1, 2]), CuArray(Float32[3, 4]))
ap2 = ArrayPartition(CuArray(Float32[5, 6]), CuArray(Float32[7, 8]))
bc_ap = Broadcast.instantiate(Broadcast.broadcasted(+, ap1, ap2))
@test maximum(bc_ap; init = 0.0f0) == 12.0f0
@test sum(bc_ap; init = 0.0f0) == 36.0f0

aph1 = ArrayPartition(CuArray(Float32[1, 2]), CuArray(Float32[3 4; 5 6]))
aph2 = ArrayPartition(CuArray(Float32[10, 20]), CuArray(Float32[30 40; 50 60]))
bc_aph = Broadcast.instantiate(Broadcast.broadcasted(+, aph1, aph2))
@test maximum(bc_aph; init = 0.0f0) == 66.0f0
@test sum(bc_aph; init = 0.0f0) == 231.0f0

ape = ArrayPartition(CuArray(Float32[]), CuArray(Float32[3, 4]))
bc_ape = Broadcast.instantiate(Broadcast.broadcasted(+, ape, ape))
@test maximum(bc_ape; init = 0.0f0) == 8.0f0

apn1 = ArrayPartition(ArrayPartition(CuArray(Float32[1]), CuArray(Float32[2])), CuArray(Float32[3]))
apn2 = ArrayPartition(ArrayPartition(CuArray(Float32[10]), CuArray(Float32[20])), CuArray(Float32[30]))
bc_apn = Broadcast.instantiate(Broadcast.broadcasted(+, apn1, apn2))
@test maximum(bc_apn; init = 0.0f0) == 33.0f0
@test sum(bc_apn; init = 0.0f0) == 66.0f0

nap1 = NamedArrayPartition(a = CuArray(Float32[1, 2]), b = CuArray(Float32[3, 4]))
nap2 = NamedArrayPartition(a = CuArray(Float32[5, 6]), b = CuArray(Float32[7, 8]))
bc_nap = Broadcast.instantiate(Broadcast.broadcasted(+, nap1, nap2))
@test maximum(bc_nap; init = 0.0f0) == 12.0f0
@test sum(bc_nap; init = 0.0f0) == 36.0f0
