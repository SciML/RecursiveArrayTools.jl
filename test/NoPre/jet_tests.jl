using JET, Test, RecursiveArrayTools
using AllocCheck: check_allocs

let u = [ArrayPartition(ones(Float32, 2), ones(Float32, 3))]
    JET.@test_opt target_modules = (RecursiveArrayTools,) Array(first(u))
    JET.@test_opt target_modules = (RecursiveArrayTools,) Array(VectorOfArray(u))
end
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

@testset "Dense component slice inference" begin
    u = [[1.0, 2.0], [3.0, 4.0]]
    va = VectorOfArray(u)
    da = DiffEqArray(u, 1:2)
    JET.@test_opt target_modules = (RecursiveArrayTools,) va[1, :]
    JET.@test_opt target_modules = (RecursiveArrayTools,) da[1, :]
end
