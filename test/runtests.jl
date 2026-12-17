using Test
using LinearAlgebra: mul!
using PseudoPotentialData
using PseudoPotentialIO
using Polynomials
using SpecialFunctions

using SphericalBesselTransforms

function _logrange(a, b, n)
    @static if VERSION < v"1.11"
        return exp.(range(log(a), log(b), n))
    else
        return logrange(a, b, n)
    end
end

@testset "SphericalBesselTransforms.jl" begin
    @testset "sanity" begin
        @test_throws "Input r must be log" sbtfreq(1.0:0.1:10.0; kmax = 500)
        @test_throws "Input r must be log" SBTPlan{Float64}(1.0:0.1:10.0, 0; kmax = 10.0)
        @test_throws "non-negative" SBTPlan(_logrange(1e-5, 20, 10), -1; kmax = 10.0)
    end

    @testset "sbtfreq" begin
        for n in [5, 7, 9, 10, 100, 101, 102, 1000, 1013, 78934]
            k = sbtfreq(_logrange(1e-5, 20, n); kmax = 500)
            plan = SBTPlan{Float64}(_logrange(1e-5, 20, n), 0; kmax = 500.0)
            @test all(k .== plan.k)
        end
    end

    @testset "β³/2 exp(-βr)" begin
        N = 256
        rmin = 1.0 / 1024 / 32
        rmax = 20.0
        r = collect(_logrange(rmin, rmax, N))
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
        for l in 0:6
            plan = SBTPlan{T}(1e-5, 80.0, 1024, l; kmax = 200)
            f = @. plan.r^l * exp(-plan.r)
            g_true = g_exact.(l, Float64.(plan.k))
            g_sbt = plan * f
            @test maximum(abs.(g_sbt .- g_true)) <= 100eps(T) * maximum(abs, g_true)
        end
    end

    @testset "np, r^(l + 2n) exp(-r²/2)" begin
        # Generalized Laguerre polynomial L_n^(a)(x), by its three-term recurrence
        function laguerre(n, a, x)
            n == 0 && return one(x)
            L0, L1 = one(x), 1 + a - x
            for m in 1:(n - 1)
                L0, L1 = L1, ((2m + 1 + a - x) * L1 - (m + a) * L0) / (m + 1)
            end
            return L1
        end
        # g(k) = ∫ r^(l+2n+2) j_l(kr) exp(-r²/2) dr
        g_exact(l, n, k) = sqrt(π / 2) * 2^n * factorial(n) * k^l * exp(-k^2 / 2) *
            laguerre(n, l + 1 / 2, k^2 / 2)
        # f ∝ r^(l + 2n) as r → 0, so the right np is 2n. With rmin this large, the part of
        # the integral below the grid matters, and the right np must beat its neighbours.
        for l in 0:3, n in 0:1
            plan = SBTPlan(0.2, 30.0, 256, l; kmax = 30.0)
            f = @. plan.r^(l + 2n) * exp(-plan.r^2 / 2)
            g_true = g_exact.(l, n, plan.k)
            err(np) = maximum(abs, mul!(similar(f), plan, f; np) .- g_true) /
                maximum(abs, g_true)
            @test err(2n) <= 1.0e-4
            @test 5err(2n) <= min(err(2n - 1), err(2n + 1))
        end
    end

    @testset "non-integer np, r^(l + ν) exp(-r²/2)" begin
        # ₁F₁(a; b; -z) = exp(-z) ₁F₁(b - a; b; z) (Kummer), summed in BigFloat: for z ≥ 0
        # the second series has no cancellation (its terms keep one sign once n > a - b).
        function hyp1f1_neg(a, b, z)
            a, b, z = big(b - a), big(b), big(z)
            s, t, n = big(1), big(1), 0
            while n <= z || abs(t) > eps(Float64)^2 * abs(s)
                t *= (a + n) * z / ((b + n) * (n + 1))
                s += t
                n += 1
            end
            return exp(-z) * s
        end
        # g(k) = ∫ r^(l+ν+2) j_l(kr) exp(-r²/2) dr, with h = l + (ν + 3)/2
        function g_exact(l, ν, k)
            h = l + (ν + big(3)) / 2
            g = sqrt(big(π) / 2) * big(k)^l * gamma(h) * big(2)^(h - l - big(3) / 2) /
                gamma(l + big(3) / 2) * hyp1f1_neg(h, l + big(3) / 2, big(k)^2 / 2)
            return Float64(g)
        end
        setprecision(BigFloat, 512) do
            # f ∝ r^(l + ν) as r → 0, so the right np is ν, and it must beat np = ν ± 1/2.
            for l in 0:2, ν in (-0.27, 0.5)
                plan = SBTPlan(0.2, 30.0, 256, l; kmax = 30.0)
                f = @. plan.r^(l + ν) * exp(-plan.r^2 / 2)
                g_true = g_exact.(l, ν, plan.k)
                err(np) = maximum(abs, mul!(similar(f), plan, f; np) .- g_true) /
                    maximum(abs, g_true)
                @test err(ν) <= 1.0e-4
                @test 5err(ν) <= min(err(ν - 1 / 2), err(ν + 1 / 2))
            end
        end
    end

    include("hgh.jl")
end
