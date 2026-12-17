using Test
using PseudoPotentialData
using PseudoPotentialIO
using Polynomials
using SpecialFunctions

using SphericalBesselTransforms

# Base.logrange needs Julia 1.11
loggrid(a, b, n) = exp.(range(log(a), log(b), n))

@testset "SphericalBesselTransforms.jl" begin
    @testset "sanity" begin
        @test_throws "Input r must be log" sbtfreq(1.0:0.1:10.0; kmax = 500)
        @test_throws "Input r must be log" SBTPlan{Float64}(1.0:0.1:10.0; lmax = 0, kmax = 10.0)
        plan = SBTPlan{Float64}(collect(loggrid(1e-5, 20, 10)); lmax = 0, kmax = 10.0)
        @test_throws "outside 0:0" sbt(1, zeros(10), plan)
    end

    @testset "sbtfreq" begin
        for n in [5, 7, 9, 10, 100, 101, 102, 1000, 1013, 78934]
            k = sbtfreq(loggrid(1e-5, 20, n); kmax = 500)
            plan = SBTPlan{Float64}(loggrid(1e-5, 20, n); lmax = 0, kmax = 500.0)
            @test all(k .== plan.k)
        end
    end

    @testset "β³/2 exp(-βr)" begin
        N = 256
        rmin = 1.0 / 1024 / 32
        rmax = 20.0
        r = collect(loggrid(rmin, rmax, N))
        k = sbtfreq(r; kmax = 500)
        β = 2.0
        f_true = @. β^3 / 2 * exp(-β * r)
        g_true = @. sqrt(2/π) * β^4 / (k^2 + β^2)^2
        g_sbt = sbt(0, f_true, r; kmax = 500, normalize=true)
        @test all(isapprox.(g_sbt, g_true, atol=1e-10))
        f_sbt = isbt(0, g_sbt, k; rmax, normalize=true)
        @test all(isapprox.(f_sbt, f_true, atol=1e-1))  # limited by cutting off the k^-4 tail of g at kmax
    end
    @testset "r^l exp(-r), $T" for T in (Float32, Float64)
        # g(k) = ∫ r^(l+2) j_l(kr) exp(-r) dr
        g_exact(l, k) = 2^(l + 1) * factorial(l + 1) * k^l / (1 + k^2)^(l + 2)
        plan = SBTPlan{T}(1e-5, 80.0, 1024; lmax = 6, kmax = 200)
        for l in 0:6
            f = @. plan.r^l * exp(-plan.r)
            g_true = g_exact.(l, Float64.(plan.k))
            g_sbt = sbt(l, f, plan)
            @test maximum(abs.(g_sbt .- g_true)) <= 100eps(T) * maximum(abs, g_true)
        end
    end
    include("hgh.jl")
end
