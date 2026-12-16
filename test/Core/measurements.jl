using RecursiveArrayTools, LinearAlgebra, Measurements, Test

x = 1.0 ± 0.0
@test recursive_unitless_bottom_eltype(x) === Measurements.Measurement{Float64}
@test recursive_unitless_eltype(x) === Measurements.Measurement{Float64}

@testset "ArrayPartition norm with Measurements" begin
    a = ArrayPartition([measurement(0.0, 0.2)], [3.0])
    for (r, expected_val, expected_unc) in (
            (norm(a), 3.0, 0.0),
            (norm(a, 1), 3.0, 0.2),
            (norm(a, 3), 3.0, 0.0),
        )
        @test Measurements.value(r) ≈ expected_val
        @test Measurements.uncertainty(r) ≈ expected_unc
    end
end
