module SphericalBesselTransforms

using LinearAlgebra
using Bessels: sphericalbesselj
using SpecialFunctions: loggamma
using FFTW

export SBTPlan
export SBTWorkspace
export sbt!
export sbt
export isbt!
export isbt
export sbtfreq

# Equation numbers refer to J. D. Talman, "NumSBT: A subroutine for calculating
# spherical Bessel transforms numerically", Comput. Phys. Commun. 180, 332 (2009).

"""
Precompute the convolution kernels for angular momenta `0:ℓmax`
 - `Mℓ_t` for the large-``k`` branch (Eqs. (12)-(24) and (32))
 - `Âℓ` for the small-``k`` branch (Eq. (37))
"""
function construct_kernels(ℓmax, nr, Δρ, κρmin)
    # κρmin = κmin + ρmin = log(kmin rmin); Δρ Δt = 2π/N with N = 2nr, after Eq. (30)
    Δt = 2π / (2nr * Δρ)
    t = (0:(nr - 1)) .* Δt  # t_n of Eq. (31)
    Mℓ_t = zeros(Complex{eltype(t)}, nr, ℓmax + 1)

    # ℓ = 0, Eqs. (19)–(21)
    Φ₁ = imag.(loggamma.(1 / 2 .- im .* t))
    Φ₂ = -atan.(tanh.(π .* t ./ 2))
    # The factor 2/N of Eq. (32) with N = 2nr, and the phase exp(i(κmin + ρmin)t),
    # are folded into the kernel, as in Talman's code. The kernel depends on the
    # grids only through κmin + ρmin, so it serves both directions (end of Sec. 3).
    # Talman also halves the t = 0 term (trapezoidal end weight, Eq. (31)); the
    # large-k branch's irfft does that implicitly, so it is not halved here.
    Mℓ_t[:, 1] .= sqrt(π / 2) .* exp.(im .* (Φ₁ .+ Φ₂ .+ κρmin .* t)) ./ nr

    # ℓ = 1, Eq. (16)
    if ℓmax >= 1
        φ = -Φ₂ .- atan.(2 .* t)
        Mℓ_t[:, 2] .= exp.(2im .* φ) .* Mℓ_t[:, 1]
    end

    # ℓ ≥ 2, Eq. (24): M_ℓ = exp(-2iφ_{ℓ-1}) M_{ℓ-2}
    for ℓ in 2:ℓmax
        φ = atan.(2 .* t ./ (2ℓ - 1))
        Mℓ_t[:, ℓ + 1] .= exp.(-2im .* φ) .* Mℓ_t[:, ℓ - 1]
    end

    # a_n of Eq. (35) and its transform â_k of Eq. (37).
    # With Julia's sign convention (opposite to Eq. (30)), â*_k is rfft(a)_k.
    xs = exp.(κρmin .+ (0:(2nr - 1)) .* Δρ)
    jℓ_x = [sphericalbesselj(ℓ, x) for x in xs, ℓ in 0:ℓmax]
    Âℓ = rfft(jℓ_x, 1)
    return (; Mℓ_t, Âℓ)
end

function _logrange(a, b, n)
    @static if VERSION < v"1.11"
        return exp.(range(log(a), log(b), n))
    else
        return logrange(a, b, n)
    end
end

function _check_log_grid(r)
    if length(r) < 2 || minimum(r) <= 0
        throw(ArgumentError("Input r must have at least 2 points, all positive"))
    end
    if !all(r .≈ _logrange(minimum(r), maximum(r), length(r)))
        throw(ArgumentError("Input r must be logarithmically spaced and increasing"))
    end
    return nothing
end

_kgrid(r, kmax) = collect(_logrange(kmax * first(r) / last(r), kmax, length(r)))

"""
    sbtfreq(r; kmax = 500)

Construct the logarithmic ``k`` grid conjugate to a logarithmic radial grid `r`,
with maximum value `kmax`: ``k_i = k_{\\max} \\, r_i / r_{\\max}``.
The relation is symmetric: `sbtfreq(k; kmax = rmax)` recovers `r`.
"""
function sbtfreq(r::AbstractVector{<:Real}; kmax::Real = 500)
    _check_log_grid(r)
    return _kgrid(float.(r), float(eltype(r))(kmax))
end

"""
Precomputed plan for spherical Bessel transforms on a logarithmic radial
grid, holding FFT plans and convolution kernels. A plan is read-only during
transforms and can be shared between tasks; scratch space lives in an
[`SBTWorkspace`](@ref).
"""
struct SBTPlan{T, P, IP}
    """Largest angular momentum ``\\ell`` the kernels are built for."""
    ℓmax::Int
    """Logarithmic radial grid."""
    r::Vector{T}  # nr
    """First (smallest) point of `r`."""
    rmin::T
    """Number of grid points."""
    nr::Int
    """
    Logarithmic grid spacing ``Δρ = \\log(r_{i+1}/r_i)`` of both grids.
    """
    Δρ::T
    """Logarithmic ``k`` grid conjugate to `r`, ending at `kmax`."""
    k::Vector{T}  # nr
    """First (smallest) point of `k`."""
    kmin::T
    """
    Ratios to the first grid point (same on the ``r`` and ``k`` grids).
    The powers ``3/2`` come from ``α = 3/2`` in Eqs. (10)-(14).
    ``(x/x_{\\min})^{3/2}`` on the input grid.
    """
    premult::Vector{T}  # nr
    """``(y/y_{\\min})^{-3/2}`` on the output grid."""
    postdiv::Vector{T}  # nr
    """Large-``k`` kernel."""
    Mℓ_t::Matrix{Complex{T}}  # nr × (ℓmax + 1)
    """Small-``k`` kernel."""
    Âℓ::Matrix{Complex{T}}  # (nr + 1) × (ℓmax + 1)
    """FFTW plan for the forward real FFT."""
    rfft_plan::P  # 2nr → nr + 1
    """FFTW plan for the inverse real FFT."""
    irfft_plan::IP  # nr + 1 → 2nr
end

"""
    SBTPlan(r; ℓmax = 10, kmax = 500)
    SBTPlan{T}(r; ℓmax = 10, kmax = 500)

Construct an `SBTPlan` for the logarithmic radial grid `r`, supporting angular
momenta `0:ℓmax` and the conjugate ``k`` grid ending at `kmax` (see
[`sbtfreq`](@ref)). `r` must be increasing and logarithmically spaced; it is
copied.

The plan works in precision `T`: `float(eltype(r))` unless given as
`SBTPlan{T}(r; ...)`. `T` must be `Float32` or `Float64` (FFTW).
"""
SBTPlan(r::AbstractVector{<:Real}; kwargs...) = SBTPlan{float(eltype(r))}(r; kwargs...)

function SBTPlan{T}(
        r::AbstractVector{<:Real}; ℓmax::Integer = 10, kmax::Real = 500
    ) where {T}
    T in (Float32, Float64) ||
        throw(ArgumentError("SBTPlan supports Float32 and Float64 (FFTW), got $T"))
    ℓmax >= 0 || throw(ArgumentError("ℓmax must be non-negative, got $ℓmax"))
    kmax > 0 || throw(ArgumentError("kmax must be positive, got $kmax"))
    _check_log_grid(r)

    r = Vector{T}(r)
    k = _kgrid(r, T(kmax))
    nr = length(r)
    Δρ = log(last(r) / first(r)) / (nr - 1)

    premult = exp.(3 / 2 * Δρ .* (0:(nr - 1)))
    postdiv = exp.(-3 / 2 * Δρ .* (0:(nr - 1)))

    Mℓ_t, Âℓ = construct_kernels(ℓmax, nr, Δρ, log(first(k) * first(r)))

    rfft_plan = plan_rfft(zeros(T, 2nr))
    irfft_plan = plan_irfft(zeros(Complex{T}, nr + 1), 2nr)

    return SBTPlan{T, typeof(rfft_plan), typeof(irfft_plan)}(
        Int(ℓmax),
        r, minimum(r), nr, Δρ,
        k, minimum(k),
        premult, postdiv,
        Mℓ_t, Âℓ,
        rfft_plan, irfft_plan
    )
end

"""
    SBTPlan(rmin, rmax, nr; ℓmax = 10, kmax = 500)
    SBTPlan{T}(rmin, rmax, nr; ℓmax = 10, kmax = 500)

Construct an `SBTPlan` on the logarithmic grid of `nr` points from `rmin` to `rmax`.
"""
function SBTPlan(rmin::Real, rmax::Real, nr::Integer; kwargs...)
    T = float(promote_type(typeof(rmin), typeof(rmax)))
    return SBTPlan{T}(rmin, rmax, nr; kwargs...)
end

function SBTPlan{T}(rmin::Real, rmax::Real, nr::Integer; kwargs...) where {T}
    0 < rmin < rmax || throw(ArgumentError("need 0 < rmin < rmax, got $rmin and $rmax"))
    nr >= 2 || throw(ArgumentError("nr must be at least 2, got $nr"))
    return SBTPlan{T}(_logrange(T(rmin), T(rmax), nr); kwargs...)
end

"""Scratch buffers for transforms with an [`SBTPlan`](@ref)."""
struct SBTWorkspace{T}
    """
    Real side of the rfft/irfft pair.
    Used for both the FFT input
     - ``f \\cdot (x/x_{\\min})^{3/2}`` on the extended grid for large ``k``
     - ``x^3 f`` zero-padded for small ``k``
    and the inverse FFT output.
    """
    signal::Vector{T}  # 2nr
    """Complex side of the rfft/irfft pair."""
    spectrum::Vector{Complex{T}}  # nr + 1
end

function SBTWorkspace(plan::SBTPlan{T}) where {T}
    return SBTWorkspace{T}(zeros(T, 2plan.nr), zeros(Complex{T}, plan.nr + 1))
end

function _check_args(g, ℓ, f, plan::SBTPlan, ws::SBTWorkspace)
    if !(0 <= ℓ <= plan.ℓmax)
        throw(ArgumentError("ℓ = $ℓ is outside 0:$(plan.ℓmax) supported by the plan"))
    end
    if length(f) != plan.nr || length(g) != plan.nr
        throw(DimensionMismatch(
            "f and g must have length nr = $(plan.nr), got $(length(f)) and $(length(g))"
        ))
    end
    if length(ws.signal) != 2plan.nr || length(ws.spectrum) != plan.nr + 1
        throw(DimensionMismatch("workspace does not match plan (nr = $(plan.nr))"))
    end
    return nothing
end

function sbt_large_k!(
        g::AbstractVector{<:Real},
        ℓ::Integer,
        f::AbstractVector{<:Real},
        plan::SBTPlan{T},
        ws::SBTWorkspace{T},
        x::AbstractVector{T},
        y::AbstractVector{T},
        np::Integer
    ) where {T}
    _check_args(g, ℓ, f, plan, ws)
    xmin, ymin = first(x), first(y)
    # The steps listed after Eq. (32), on the input grid extended below xmin.
    # Step 1: multiply f by (x/xmin)^(3/2).
    # Below xmin, f is extrapolated as C x^(np + ℓ) (Sec. 4):
    # at the extension points x_i = xmin exp(-(nr + 1 - i)Δρ),
    # f·(x/xmin)^(3/2) is f[1] exp(-(np + ℓ + 3/2)(nr + 1 - i)Δρ),
    # built here as a running product.
    q = exp(-(np + ℓ + T(3) / 2) * plan.Δρ)
    v = T(f[1])
    @inbounds for i in plan.nr:-1:1
        v *= q
        ws.signal[i] = v
    end
    @inbounds for i in 1:plan.nr
        ws.signal[plan.nr + i] = f[i] * plan.premult[i]
    end
    # Step 2: FFT to obtain ζ_n of Eq. (29)
    # (conjugated: Julia's sign convention is opposite to Eq. (30)).
    mul!(ws.spectrum, plan.rfft_plan, ws.signal)
    # Step 3: multiply by the kernel and keep n < N/2 (Eq. (31)).
    @inbounds for i in 1:plan.nr
        ws.spectrum[i] = conj(ws.spectrum[i]) * plan.Mℓ_t[i, ℓ + 1]
    end
    ws.spectrum[plan.nr + 1] = zero(Complex{T})
    # Steps 4 and 5: inverse FFT and divide by (y/ymin)^(3/2).
    # The real part of the inverse FFT of the zero-padded length-2nr spectrum
    # is half the irfft of its first nr + 1 entries (t = 0 term not halved).
    mul!(ws.signal, plan.irfft_plan, ws.spectrum)
    c = (xmin / ymin)^(T(3) / 2) * plan.nr
    @inbounds for i in 1:plan.nr
        g[i] = c * ws.signal[plan.nr + i] * plan.postdiv[i]
    end
    return g
end

function sbt_small_k!(
        g::AbstractVector{<:Real},
        ℓ::Integer,
        f::AbstractVector{<:Real},
        plan::SBTPlan{T},
        ws::SBTWorkspace{T},
        x::AbstractVector{T}
    ) where {T}
    _check_args(g, ℓ, f, plan, ws)
    # Eq. (34) with α = 0: the convolution s_m = Σ_n a_{m+n} b_n of Eq. (35),
    # with b_n = x_n³ f_n zero-padded to 2nr, evaluated with FFTs (Eqs. (36)–(38)).
    ws.signal[1:plan.nr] .= x .^ 3 .* f
    ws.signal[(plan.nr + 1):end] .= T(0)
    mul!(ws.spectrum, plan.rfft_plan, ws.signal)
    @inbounds for i in 1:plan.nr + 1
        ws.spectrum[i] = conj(ws.spectrum[i]) * plan.Âℓ[i, ℓ + 1]
    end
    mul!(ws.signal, plan.irfft_plan, ws.spectrum)
    # g may be view(ws.signal, 1:plan.nr), but each element is read before it is written.
    @inbounds for i in 1:plan.nr
        g[i] = ws.signal[i] * plan.Δρ
    end
    return g
end

# Transform f on the grid x into g on the conjugate grid y, scaled by `scale`.
function _sbt!(
    g, ℓ, f, plan::SBTPlan{T}, ws::SBTWorkspace{T}, x, y, np, scale
) where {T}
    Base.mightalias(g, f) && throw(ArgumentError("input and output must not alias"))
    sbt_large_k!(g, ℓ, f, plan, ws, x, y, np)
    # The small-k result is left in the first half of the FFT buffer.
    g_small = view(ws.signal, 1:plan.nr)
    sbt_small_k!(g_small, ℓ, f, plan, ws, x)
    # Switch where the branches' absolute difference is smallest (end of Sec. 4).
    minloc, mindiff = 0, typemax(T)
    @inbounds for i in 1:plan.nr
        diff = abs(g[i] - g_small[i])
        if diff < mindiff
            minloc, mindiff = i, diff
        end
    end
    copyto!(g, 1, g_small, 1, minloc)
    isone(scale) || (g .*= scale)
    return g
end

"""
    sbt(ℓ, f, plan::SBTPlan; np = 0, normalize = false, workspace = SBTWorkspace(plan))

Compute the spherical Bessel transform of order `ℓ` of `f`, given on `plan.r`,
returning ``g`` on `plan.k`:

```math
g(k) = \\int_0^\\infty r^2 j_ℓ(kr) f(r) \\, dr
```

Blends the small- and large-``k`` branches at the point where they best agree.
[`isbt`](@ref) is the inverse.

`f` is extrapolated as ``r^{np + ℓ}`` below the first grid point for the
large-``k`` branch. If `normalize`, the result is scaled by ``\\sqrt{2/π}``, the
symmetric convention in which `sbt` and `isbt` share the same prefactor.

Scratch space comes from `workspace`, which is allocated if not given; pass an
[`SBTWorkspace`](@ref) to avoid allocation. Concurrent tasks may share `plan`
but each needs its own workspace.
"""
function sbt(ℓ::Integer, f::AbstractVector{<:Real}, plan::SBTPlan{T}; kwargs...) where {T}
    return sbt!(zeros(T, plan.nr), ℓ, f, plan; kwargs...)
end

"""
    sbt!(g, ℓ, f, plan::SBTPlan; np = 0, normalize = false, workspace = SBTWorkspace(plan))

In-place version of [`sbt`](@ref), writing into `g`. `g` and `f` must not alias.
"""
function sbt!(
        g::AbstractVector{<:Real},
        ℓ::Integer,
        f::AbstractVector{<:Real},
        plan::SBTPlan{T};
        np::Integer = 0,
        normalize::Bool = false,
        workspace::SBTWorkspace{T} = SBTWorkspace(plan)
    ) where {T}
    scale = normalize ? sqrt(2 / T(π)) : one(T)
    return _sbt!(g, ℓ, f, plan, workspace, plan.r, plan.k, np, scale)
end

"""
    sbt(ℓ, f, r; kmax, np = 0, normalize = false)

Return the spherical Bessel transform of order `ℓ` of `f`, given on the
logarithmic grid `r`, on the grid `sbtfreq(r; kmax)`. Builds a plan on each
call; reuse an [`SBTPlan`](@ref) for repeated transforms. See [`sbt`](@ref) for
`np` and `normalize`.
"""
function sbt(
        ℓ::Integer,
        f::AbstractVector{<:Real},
        r::AbstractVector{<:Real};
        kmax::Real,
        np::Integer = 0,
        normalize::Bool = false
    )
    return sbt(ℓ, f, SBTPlan(r; ℓmax = ℓ, kmax); np, normalize)
end

"""
    isbt(ℓ, g, plan::SBTPlan; np = 0, normalize = false, workspace = SBTWorkspace(plan))

Compute the inverse spherical Bessel transform of order `ℓ` of `g`, given on
`plan.k`, returning ``f`` on `plan.r`:

```math
f(r) = \\frac{2}{π} \\int_0^\\infty k^2 j_ℓ(kr) g(k) \\, dk
```

so that `isbt(ℓ, sbt(ℓ, f, plan), plan) ≈ f`. If `normalize`, the prefactor is
``\\sqrt{2/π}`` instead of ``2/π``, matching `sbt(...; normalize = true)`.
`np` and `workspace` are as for [`sbt`](@ref), with ``k`` in place of ``r``.
"""
function isbt(ℓ::Integer, g::AbstractVector{<:Real}, plan::SBTPlan{T}; kwargs...) where {T}
    return isbt!(zeros(T, plan.nr), ℓ, g, plan; kwargs...)
end

"""
    isbt!(f, ℓ, g, plan::SBTPlan; np = 0, normalize = false, workspace = SBTWorkspace(plan))

In-place version of [`isbt`](@ref), writing into `f`.
"""
function isbt!(
        f::AbstractVector{<:Real},
        ℓ::Integer,
        g::AbstractVector{<:Real},
        plan::SBTPlan{T};
        np::Integer = 0,
        normalize::Bool = false,
        workspace::SBTWorkspace{T} = SBTWorkspace(plan)
    ) where {T}
    scale = normalize ? sqrt(2 / T(π)) : 2 / T(π)
    return _sbt!(f, ℓ, g, plan, workspace, plan.k, plan.r, np, scale)
end

"""
    isbt(ℓ, g, k; rmax, np = 0, normalize = false)

Return the inverse spherical Bessel transform of order `ℓ` of `g`, given on the
logarithmic grid `k`, on the grid `sbtfreq(k; kmax = rmax)`. Builds a plan on
each call; reuse an [`SBTPlan`](@ref) for repeated transforms. See
[`isbt`](@ref) for `np` and `normalize`.
"""
function isbt(
        ℓ::Integer,
        g::AbstractVector{<:Real},
        k::AbstractVector{<:Real};
        rmax::Real,
        np::Integer = 0,
        normalize::Bool = false
    )
    # The grids are interchangeable (k_i = kmax r_i / rmax), so a plan built on k
    # with kmax = rmax has plan.r == k and plan.k == r: transform forward on it.
    plan = SBTPlan(k; ℓmax = ℓ, kmax = rmax)
    T = eltype(plan.r)
    scale = normalize ? sqrt(2 / T(π)) : 2 / T(π)
    return _sbt!(
        zeros(T, plan.nr), ℓ, g, plan, SBTWorkspace(plan), plan.r, plan.k, np, scale
    )
end

end # module SphericalBesselTransforms
