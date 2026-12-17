module SphericalBesselTransforms

using LinearAlgebra
using Bessels: sphericalbesselj
using SpecialFunctions: loggamma
using FFTW

export SBTPlan
export SBTWorkspace
export sbt!
export sbt
export sbtfreq

"""
Precompute the FFT convolution kernels `Mℓ_t` (large-`k` branch) and `M̄ℓ_t`
(small-`k` branch) for angular momenta `0:ℓmax`.
"""
function construct_Mℓ_t(ℓmax, nr, Δt, κmin, ρmin, Δρ)
    t = collect(0:(nr - 1)) * Δt
    Mℓ_t = zeros(Complex{Float64}, nr, ℓmax + 1)

    # ℓ=0
    # Eq.(19)
    Φ₁ = imag.(loggamma.(1 / 2 .- im * t))
    Φ₂ = -atan.(tanh.(π * t / 2))
    # Talman halves the t = 0 term here.
    # The large-k branch's irfft does that implicitly,
    # so we do not halve it.
    Mℓ_t[:, 1] .= sqrt(π / 2) * exp.(im * (Φ₁ + Φ₂)) / nr
    Mℓ_t[:, 1] .*= exp.(im * t * (κmin + ρmin))

    # ℓ=1
    # Eq.(16)
    if ℓmax >= 1
        ϕ = atan.(tanh.(π * t / 2)) - atan.(2t)
        Mℓ_t[:, 2] .= exp.(2im * ϕ) .* Mℓ_t[:, 1]
    end

    # ℓ=2...ℓmax
    # Eq.(24)
    for ℓ in 2:ℓmax
        iℓ = ℓ + 1
        ϕ = atan.(2t / (2 * (ℓ - 1) + 1))
        Mℓ_t[:, iℓ] .= exp.(-2im * ϕ) .* Mℓ_t[:, iℓ - 2]
    end

    # Eq.(35)
    ℓs = 0:ℓmax
    xs = exp.(ρmin .+ κmin .+ collect(0:(2nr - 1)) .* Δρ)
    jℓ_x = [sphericalbesselj(ℓ, x) for x in xs, ℓ in ℓs]
    M̄ℓ_t = conj.(ifft(jℓ_x, 1)[1:(nr + 1), :])
    return (; Mℓ_t, M̄ℓ_t)
end

"""
Throw an error unless `r` is an increasing, logarithmically spaced grid.
"""
function check_log_grid(r)
    @static if VERSION < v"1.11"
        gridcheck = all(r .≈ exp.(range(log(minimum(r)), log(maximum(r)), length(r))))
    else
        gridcheck = all(r .≈ logrange(minimum(r), maximum(r), length(r)))
    end
    if !gridcheck
        error("Input r must be logarithmically spaced")
    end
    return nothing
end

"""
Return the logarithmic `k` grid conjugate to a logarithmic radial grid `r`,
with maximum value `kmax`.
"""
function sbtfreq(r, kmax = 500)
    check_log_grid(r)
    ρmin = log(minimum(r))
    ρmax = log(maximum(r))
    Δρ = (ρmax - ρmin) / (length(r) - 1)
    κmax = log(kmax)
    κmin = κmax - (ρmax - ρmin)
    return exp(κmin) * exp.(collect(0:(length(r) - 1)) .* Δρ)
end

"""
Precomputed plan for spherical Bessel transforms on a logarithmic radial
grid, holding FFT plans and convolution kernels. A plan is read-only during
transforms and can be shared between tasks; scratch space lives in an
[`SBTWorkspace`](@ref).
"""
struct SBTPlan{T}
    ℓmax::Int
    r::Vector{T}
    rmin::T
    nr::Int
    Δρ::T
    k::Vector{T}
    kmin::T
    rext::Vector{T}
    post_div_fac::Vector{T}
    Mℓ_t::Matrix{Complex{T}}
    M̄ℓ_t::Matrix{Complex{T}}
    r32::Vector{T} # r^(3/2)
    rmin32::T # rmin^(3/2)
    rext32::Vector{T} # rext^(3/2)
    rfft_plan  # length 2nr → nr + 1
    irfft_plan  # length nr + 1 → 2nr
end

"""
Scratch buffers for transforms with an [`SBTPlan`](@ref). Each task that
transforms concurrently needs its own workspace.
"""
struct SBTWorkspace{T}
    frα::Vector{T}  # 2nr: FFT input, then output
    spec::Vector{Complex{T}}  # nr + 1: spectrum
end

SBTWorkspace(plan::SBTPlan{T}) where {T} = SBTWorkspace{T}(
    zeros(T, 2plan.nr), zeros(Complex{T}, plan.nr + 1)
)

# The transform loops skip bounds checks, so every index they use is checked here.
function check_args(g, ℓ, f, plan::SBTPlan, ws::SBTWorkspace)
    if !(0 <= ℓ <= plan.ℓmax)
        throw(ArgumentError("ℓ = $ℓ is outside 0:$(plan.ℓmax) supported by the plan"))
    end
    if length(f) != plan.nr || length(g) != plan.nr
        throw(DimensionMismatch(
            "f and g must have length nr = $(plan.nr), got $(length(f)) and $(length(g))"
        ))
    end
    if length(ws.frα) != 2plan.nr || length(ws.spec) != plan.nr + 1
        throw(DimensionMismatch("workspace does not match plan (nr = $(plan.nr))"))
    end
    return nothing
end

function SBTPlan{T}(r::AbstractVector{T}, ℓmax::Int = 10, kmax::T = T(500)) where {T}
    check_log_grid(r)
    nr = length(r)
    rmin = minimum(r)

    ρmin = log(minimum(r))
    ρmax = log(maximum(r))
    Δρ = (ρmax - ρmin) / (nr - 1)

    κmax = log(kmax)
    κmin = κmax - (ρmax - ρmin)
    k = exp(κmin) * exp.(collect(0:(nr - 1)) .* Δρ)
    kmin = minimum(k)

    rext = minimum(r) * exp.(collect(-nr:-1) .* Δρ)
    post_div_fac = exp.(-collect(0:(nr - 1)) * 3 / 2 * Δρ)

    Δt = 2π / (2nr * Δρ)
    Mℓ_t, M̄ℓ_t = construct_Mℓ_t(ℓmax, nr, Δt, κmin, ρmin, Δρ)

    # Profiling showed that these are expensive to compute
    # in the sbt function, so we precompute them here.
    r32 = r .^ (3 / 2)
    rmin32 = rmin^(3 / 2)
    rext32 = rext .^ (3 / 2)

    rfft_plan = plan_rfft(zeros(T, 2nr))
    irfft_plan = plan_irfft(zeros(Complex{T}, nr + 1), 2nr)

    return SBTPlan{T}(
        ℓmax,
        r, rmin, nr, Δρ,
        k, kmin,
        rext, post_div_fac,
        Mℓ_t, M̄ℓ_t,
        r32, rmin32, rext32,
        rfft_plan, irfft_plan
    )
end

"""
Construct an `SBTPlan` for radial grid `r`, supporting angular momenta
`0:ℓmax` and transform frequencies up to `kmax`. `r` must be logarithmically
spaced.
"""
function SBTPlan(r::AbstractVector, ℓmax = 10, kmax = 500)
    T = promote_type(eltype(r), typeof(kmax))
    return SBTPlan{T}(convert.(T, r), ℓmax, convert(T, kmax))
end

"""
Compute the spherical Bessel transform of `f` via the large-`k` FFT branch,
writing the result into `g`. Accurate away from `k = 0`.
"""
function sbt_large_k!(
        g::AbstractVector{T},
        ℓ::Integer,
        f::AbstractVector{T},
        plan::SBTPlan{T},
        ws::SBTWorkspace{T},
        np_in::Integer,
        direction::Symbol,
        normalize::Bool
    ) where {T}
    check_args(g, ℓ, f, plan, ws)

    # Follows the procedure outlined in Sec.(3) of the paper following Eq.(32)
    sqrt_2_over_π = normalize ? sqrt(2 / T(π)) : T(1)
    if direction == :forward
        rmin = plan.rmin
        kmin = plan.kmin
    elseif direction == :inverse
        rmin = plan.kmin
        kmin = plan.rmin
    else
        error("Invalid direction: $direction")
    end

    # Step 1
    @inbounds for i in 1:plan.nr
        ws.frα[i] = (
            f[1] * (plan.rext[i] / plan.rmin)^(np_in + ℓ) * plan.rext32[i] / plan.rmin32
        )
    end
    @inbounds for i in 1:plan.nr
        ws.frα[plan.nr + i] = f[i] * plan.r32[i] / plan.rmin32
    end

    # Step 2
    mul!(ws.spec, plan.rfft_plan, ws.frα)

    # Step 3
    @inbounds for i in 1:plan.nr
        ws.spec[i] = conj(ws.spec[i]) * plan.Mℓ_t[i, ℓ + 1]
    end
    ws.spec[plan.nr + 1] = zero(Complex{T})

    # Steps 4 and 5
    # The real part of the inverse FFT of the zero-padded length-2nr spectrum
    # is half the irfft of its first nr + 1 entries (t = 0 term not halved).
    mul!(ws.frα, plan.irfft_plan, ws.spec)
    c = (rmin / kmin)^(3 / 2) * plan.nr * sqrt_2_over_π
    @inbounds for i in 1:plan.nr
        g[i] = c * ws.frα[plan.nr + i] * plan.post_div_fac[i]
    end
    return g
end

"""
Out-of-place version of [`sbt_large_k!`](@ref).
"""
function sbt_large_k(
        ℓ::Integer,
        f::AbstractVector{T},
        plan::SBTPlan{T},
        np_in::Integer,
        direction::Symbol,
        normalize::Bool
    ) where {T}
    g = zeros(T, plan.nr)
    return sbt_large_k!(g, ℓ, f, plan, SBTWorkspace(plan), np_in, direction, normalize)
end

"""
Compute the spherical Bessel transform of `f` via the small-`k` FFT branch,
writing the result into `g`. Accurate near `k = 0`.
"""
function sbt_small_k!(
        g::AbstractVector{T},
        ℓ::Integer,
        f::AbstractVector{T},
        plan::SBTPlan{T},
        ws::SBTWorkspace{T},
        direction::Symbol,
        normalize::Bool
    ) where {T}
    check_args(g, ℓ, f, plan, ws)
    sqrt_2_over_π = normalize ? sqrt(2 / T(π)) : T(1)
    if direction == :forward
        ws.frα[1:plan.nr] .= plan.r .^ 3 .* f
    elseif direction == :inverse
        ws.frα[1:plan.nr] .= plan.k .^ 3 .* f
    else
        error("Invalid direction: $direction")
    end
    ws.frα[(plan.nr + 1):end] .= T(0)
    mul!(ws.spec, plan.rfft_plan, ws.frα)
    @inbounds for i in 1:plan.nr + 1
        ws.spec[i] = conj(ws.spec[i]) * plan.M̄ℓ_t[i, ℓ + 1] * sqrt_2_over_π
    end
    mul!(ws.frα, plan.irfft_plan, ws.spec)
    # g may be view(ws.frα, 1:plan.nr),
    # but each element is read before it is written.
    @inbounds for i in 1:plan.nr
        g[i] = ws.frα[i] * 2plan.nr * plan.Δρ
    end
    return g
end

"""
Out-of-place version of [`sbt_small_k!`](@ref).
"""
function sbt_small_k(
        ℓ::Integer,
        f::AbstractVector{T},
        plan::SBTPlan{T},
        direction::Symbol,
        normalize::Bool
    ) where {T}
    g = zeros(T, plan.nr)
    return sbt_small_k!(g, ℓ, f, plan, SBTWorkspace(plan), direction, normalize)
end

"""
Compute the spherical Bessel transform of order `ℓ` of `f` in place into `g`,
using `plan`. Blends the small- and large-`k` branches at the point where
they best agree.

`direction` is `:forward` (`r → k`, the default) or `:inverse` (`k → r`).
`f` is extrapolated as `r^(np_in + ℓ)` (or `k^(np_in + ℓ)`) below the first
grid point for the large-`k` branch. If `normalize`, the result is scaled by
`sqrt(2/π)`. `g` and `f` must not alias.

Scratch space comes from `workspace`, which is allocated if not given; pass an
[`SBTWorkspace`](@ref) to avoid allocation. Concurrent tasks may share `plan`
but each needs its own workspace.
"""
function sbt!(
        g::AbstractVector{T},
        ℓ::Integer,
        f::AbstractVector{T},
        plan::SBTPlan{T},
        np_in::Integer = 1; normalize = false,
        direction = :forward,
        workspace::SBTWorkspace{T} = SBTWorkspace(plan)
    ) where {T}
    Base.mightalias(g, f) && throw(ArgumentError("g and f must not alias"))
    sbt_large_k!(g, ℓ, f, plan, workspace, np_in, direction, normalize)
    # The small-k result is left in the first half of the FFT buffer.
    g_small = view(workspace.frα, 1:plan.nr)
    sbt_small_k!(g_small, ℓ, f, plan, workspace, direction, normalize)
    minloc = argmin(i -> abs(g[i] - g_small[i]), 1:plan.nr)
    copy!(view(g, 1:minloc), view(g_small, 1:minloc))
    return g
end

"""
Out-of-place version of [`sbt!`](@ref).
"""
function sbt(
        ℓ::Integer,
        f::AbstractVector{T},
        plan::SBTPlan{T},
        np_in::Integer = 1; kwargs...
    ) where {T}
    g = zeros(T, plan.nr)
    return sbt!(g, ℓ, f, plan, np_in; kwargs...)
end

"""
Construct an `SBTPlan` for logarithmic grid `r` and return the spherical
Bessel transform of order `ℓ` of `f`, along with the conjugate `k` grid.

See [`sbt!`](@ref) for the meaning of `np_in` and remaining `kwargs`.
"""
function sbt(
        ℓ::Integer,
        f::AbstractVector{T},
        r::AbstractVector{T};
        kmax = 500, np_in = 1,
        kwargs...
    ) where {T}
    plan = SBTPlan{T}(r, ℓ, convert(T, kmax))
    return sbt(ℓ, f, plan, np_in; kwargs...), plan.k
end

end # module SphericalBesselTransforms
