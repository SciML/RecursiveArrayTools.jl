using JET, LinearAlgebra, Test, RecursiveArrayTools
using AllocCheck: check_allocs

JET.@test_opt target_modules = (RecursiveArrayTools,) Array(VectorOfArray([ones(Float32, 2, 2)]))

# Get all reports first
result = JET.report_package(RecursiveArrayTools; target_modules = (RecursiveArrayTools,))
reports = JET.get_reports(result)

# Filter out known false positives
filtered_reports = filter(reports) do report
    s = string(report)
    # StaticArraysCore similar_type inference
    occursin("similar_type", s) && occursin("StaticArraysCore", s) && return false
    # RecipesBase user recipe keywords (denseplot, plotdensity, etc.) are dynamic
    occursin("is_key_supported", s) && occursin("RecipesBase", s) && return false
    return true
end

# Check if there are any non-filtered errors
@test isempty(filtered_reports)

@testset "Dense ArrayPartition chunk copy" begin
    src = ArrayPartition([1.0, 2.0], [3.0, 4.0])
    dest = ArrayPartition(zeros(3), zeros(1))
    JET.@test_opt target_modules = (RecursiveArrayTools,) copyto!(dest, src)
    @test isempty(check_allocs(RecursiveArrayTools._copy_partition_chunks!, typeof((dest.x, src.x))))
end

@testset "ArrayPartition level-1 operations" begin
    same = ArrayPartition([1.0, 2.0], [3.0, 4.0])
    mixed = ArrayPartition([1.0, 2.0], [3.0 4.0], Float32[5.0])
    for x in (same, mixed)
        JET.@test_opt target_modules = (RecursiveArrayTools,) rmul!(x, 0.5)
        JET.@test_opt target_modules = (RecursiveArrayTools,) lmul!(0.5, x)
        @test isempty(check_allocs(rmul!, (typeof(x), Float64)))
        @test isempty(check_allocs(lmul!, (Float64, typeof(x))))
    end
    JET.@test_opt target_modules = (RecursiveArrayTools,) axpy!(0.5, same, copy(same))
    JET.@test_opt target_modules = (RecursiveArrayTools,) axpby!(0.5, same, 0.5, copy(same))
    @test isempty(check_allocs(axpy!, (Float64, typeof(same), typeof(same))))
    @test isempty(check_allocs(axpby!, (Float64, typeof(same), Float64, typeof(same))))
end
