module SphericalBesselTransforms

using LinearAlgebra
using Bessels: sphericalbesselj
using DocStringExtensions: TYPEDSIGNATURES
using SpecialFunctions: loggamma
using FFTW

export SBTPlan
export SBTWorkspace
export sbt!
export sbt
export sbtfreq

# Equation numbers refer to J. D. Talman, "NumSBT: A subroutine for calculating
# spherical Bessel transforms numerically", Comput. Phys. Commun. 180, 332 (2009).

"""
Precompute the convolution kernels for angular momenta `0:ℓmax`
 - `Mℓ_t` for the large-``k`` branch (Eqs. (12)-(24) and (32))
 - `Âℓ` for the small-``k`` branch (Eq. (37))
"""
function construct_Mℓ_t(ℓmax, nr, Δt, κmin, ρmin, Δρ)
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
    Mℓ_t[:, 1] .= sqrt(π / 2) .* exp.(im .* (Φ₁ .+ Φ₂ .+ (κmin + ρmin) .* t)) ./ nr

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
    xs = exp.(ρmin + κmin .+ (0:(2nr - 1)) .* Δρ)
    jℓ_x = [sphericalbesselj(ℓ, x) for x in xs, ℓ in 0:ℓmax]
    Âℓ = rfft(jℓ_x, 1)
    return (; Mℓ_t, Âℓ)
end

"""
Throw an error unless `r` is an increasing, logarithmically spaced grid.
"""
function check_log_grid(r)
    if length(r) < 2 || minimum(r) <= 0
        throw(ArgumentError("Input r must have at least 2 points, all positive"))
    end
    @static if VERSION < v"1.11"
        gridcheck = all(r .≈ exp.(range(log(minimum(r)), log(maximum(r)), length(r))))
    else
        gridcheck = all(r .≈ logrange(minimum(r), maximum(r), length(r)))
    end
    if !gridcheck
        throw(ArgumentError("Input r must be logarithmically spaced and increasing"))
    end
    return nothing
end

# ρmin, Δρ and κmin for the logarithmic grid r, and the k grid ending at kmax.
# The k grid has the same spacing as r (Δκ = Δρ, Sec. 3). r is not checked here.
function log_grids(r, kmax)
    ρmin = log(minimum(r))
    ρmax = log(maximum(r))
    Δρ = (ρmax - ρmin) / (length(r) - 1)
    κmin = log(kmax) - (ρmax - ρmin)
    k = exp.(κmin .+ (0:(length(r) - 1)) .* Δρ)
    return ρmin, Δρ, κmin, k
end

"""
$(TYPEDSIGNATURES)

Return the logarithmic ``k`` grid conjugate to a logarithmic radial grid `r`,
with maximum value `kmax`: ``k_i = k_{\\max} \\, r_i / r_{\\max}``.
The grid has the precision of `r`: `float(eltype(r))`.
"""
function sbtfreq(r::AbstractVector{<:Real}; kmax::Real = 500)
    check_log_grid(r)
    T = float(eltype(r))
    return log_grids(float.(r), T(kmax))[4]
end

"""
Precomputed plan for spherical Bessel transforms on a logarithmic radial
grid, holding FFT plans and convolution kernels. A plan is read-only during
transforms and can be shared between tasks; scratch space lives in an
[`SBTWorkspace`](@ref).
"""
struct SBTPlan{T, P, IP}
    """Largest angular momentum ``ℓ`` the kernels are built for."""
    ℓmax::Int
    """Logarithmic radial grid."""
    r::Vector{T}  # nr
    """First (smallest) point of `r`."""
    rmin::T
    """Number of grid points."""
    nr::Int
    """
    Logarithmic grid spacing ``Δρ = \\log(r_{i+1}/r_i)``; also the spacing of ``\\log k``.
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
Scratch buffers for transforms with an [`SBTPlan`](@ref). Each task that
transforms concurrently needs its own workspace.
"""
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

"""
$(TYPEDSIGNATURES)

Allocate a workspace for transforms with `plan`.
"""
SBTWorkspace(plan::SBTPlan{T}) where {T} = SBTWorkspace{T}(
    zeros(T, 2plan.nr), zeros(Complex{T}, plan.nr + 1)
)

function check_args(g, ℓ, f, plan::SBTPlan, ws::SBTWorkspace)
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

"""
$(TYPEDSIGNATURES)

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

    check_log_grid(r)
    r = Vector{T}(r)
    ρmin, Δρ, κmin, k = log_grids(r, T(kmax))
    nr = length(r)

    premult = exp.(3 / 2 * Δρ .* (0:(nr - 1)))
    postdiv = exp.(-3 / 2 * Δρ .* (0:(nr - 1)))

    Δt = 2π / (2nr * Δρ)  # Δρ Δt = 2π/N with N = 2nr, after Eq. (30)
    Mℓ_t, Âℓ = construct_Mℓ_t(ℓmax, nr, Δt, κmin, ρmin, Δρ)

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
$(TYPEDSIGNATURES)

Construct an `SBTPlan` on the logarithmic grid of `nr` points from `rmin` to
`rmax`. The precision is `float(promote_type(typeof(rmin), typeof(rmax)))`
unless given as `SBTPlan{T}(rmin, rmax, nr; ...)`. Keywords as for
`SBTPlan(r; ℓmax, kmax)`.
"""
function SBTPlan(rmin::Real, rmax::Real, nr::Integer; kwargs...)
    T = float(promote_type(typeof(rmin), typeof(rmax)))
    return SBTPlan{T}(rmin, rmax, nr; kwargs...)
end

function SBTPlan{T}(rmin::Real, rmax::Real, nr::Integer; kwargs...) where {T}
    0 < rmin < rmax || throw(ArgumentError("need 0 < rmin < rmax, got $rmin and $rmax"))
    nr >= 2 || throw(ArgumentError("nr must be at least 2, got $nr"))
    r = @static if VERSION < v"1.11"
        exp.(range(log(T(rmin)), log(T(rmax)), nr))
    else
        logrange(T(rmin), T(rmax), nr)
    end
    return SBTPlan{T}(r; kwargs...)
end

# Input grid, its first point, and the first point of the output grid.
function grids(plan::SBTPlan, direction::Symbol)
    direction == :forward && return plan.r, plan.rmin, plan.kmin
    direction == :inverse && return plan.k, plan.kmin, plan.rmin
    throw(ArgumentError("Invalid direction: $direction"))
end

"""
Compute the spherical Bessel transform of `f` via the large-``k`` FFT branch,
writing the result into `g`. Accurate away from ``k = 0``.
"""
function sbt_large_k!(
        g::AbstractVector{<:Real},
        ℓ::Integer,
        f::AbstractVector{<:Real},
        plan::SBTPlan{T},
        ws::SBTWorkspace{T},
        np::Integer,
        xmin::T,
        ymin::T
    ) where {T}
    check_args(g, ℓ, f, plan, ws)
    # The steps listed after Eq. (32),
    # on the input grid extended below xmin.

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
    c = (xmin / ymin)^(3 / 2) * plan.nr
    @inbounds for i in 1:plan.nr
        g[i] = c * ws.signal[plan.nr + i] * plan.postdiv[i]
    end
    return g
end

"""
Out-of-place version of [`sbt_large_k!`](@ref).
"""
function sbt_large_k(
        ℓ::Integer,
        f::AbstractVector{<:Real},
        plan::SBTPlan{T},
        np::Integer,
        direction::Symbol
    ) where {T}
    g = zeros(T, plan.nr)
    _, xmin, ymin = grids(plan, direction)
    return sbt_large_k!(g, ℓ, f, plan, SBTWorkspace(plan), np, xmin, ymin)
end

"""
Compute the spherical Bessel transform of `f` via the small-``k`` FFT branch,
writing the result into `g`. Accurate near ``k = 0``.
"""
function sbt_small_k!(
        g::AbstractVector{<:Real},
        ℓ::Integer,
        f::AbstractVector{<:Real},
        plan::SBTPlan{T},
        ws::SBTWorkspace{T},
        x::AbstractVector{T}
    ) where {T}
    check_args(g, ℓ, f, plan, ws)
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

"""
Out-of-place version of [`sbt_small_k!`](@ref).
"""
function sbt_small_k(
        ℓ::Integer,
        f::AbstractVector{<:Real},
        plan::SBTPlan{T},
        direction::Symbol
    ) where {T}
    g = zeros(T, plan.nr)
    x, _, _ = grids(plan, direction)
    return sbt_small_k!(g, ℓ, f, plan, SBTWorkspace(plan), x)
end

"""
$(TYPEDSIGNATURES)

Compute the spherical Bessel transform of order `ℓ` of `f` in place into `g`,
using `plan`:

```math
g(k) = \\int_0^\\infty r^2 j_ℓ(kr) f(r) \\, dr
```

(with ``r`` and ``k`` exchanged for `direction = :inverse`). Blends the small-
and large-``k`` branches at the point where they best agree.

`direction` is `:forward` (``r → k``, the default) or `:inverse` (``k → r``).
`f` is extrapolated as ``r^{np + ℓ}`` (or ``k^{np + ℓ}``) below the first
grid point for the large-``k`` branch. If `normalize`, the result is scaled by
``\\sqrt{2/π}``. `g` and `f` must not alias.

Scratch space comes from `workspace`, which is allocated if not given; pass an
[`SBTWorkspace`](@ref) to avoid allocation. Concurrent tasks may share `plan`
but each needs its own workspace.
"""
function sbt!(
        g::AbstractVector{<:Real},
        ℓ::Integer,
        f::AbstractVector{<:Real},
        plan::SBTPlan{T},
        np::Integer = 0;
        normalize = false,
        direction = :forward,
        workspace::SBTWorkspace{T} = SBTWorkspace(plan)
    ) where {T}
    Base.mightalias(g, f) && throw(ArgumentError("g and f must not alias"))
    x, xmin, ymin = grids(plan, direction)
    sbt_large_k!(g, ℓ, f, plan, workspace, np, xmin, ymin)
    # The small-k result is left in the first half of the FFT buffer.
    g_small = view(workspace.signal, 1:plan.nr)
    sbt_small_k!(g_small, ℓ, f, plan, workspace, x)
    # Switch where the branches' absolute difference is smallest (end of Sec. 4).
    minloc, mindiff = 0, typemax(T)
    @inbounds for i in 1:plan.nr
        diff = abs(g[i] - g_small[i])
        if diff < mindiff
            minloc, mindiff = i, diff
        end
    end
    copy!(view(g, 1:minloc), view(g_small, 1:minloc))
    normalize && (g .*= sqrt(2 / T(π)))
    return g
end

"""
$(TYPEDSIGNATURES)

Out-of-place version of [`sbt!`](@ref).
"""
function sbt(
        ℓ::Integer,
        f::AbstractVector{<:Real},
        plan::SBTPlan{T},
        np::Integer = 0;
        kwargs...
    ) where {T}
    g = zeros(T, plan.nr)
    return sbt!(g, ℓ, f, plan, np; kwargs...)
end

"""
$(TYPEDSIGNATURES)

Construct an `SBTPlan` for logarithmic grid `r` and return the spherical
Bessel transform of order `ℓ` of `f`, along with the conjugate ``k`` grid.

See [`sbt!`](@ref) for the meaning of `np` and remaining `kwargs`.
"""
function sbt(
        ℓ::Integer,
        f::AbstractVector{<:Real},
        r::AbstractVector{<:Real};
        kmax = 500,
        np = 0,
        kwargs...
    )
    plan = SBTPlan(r; ℓmax = ℓ, kmax)
    return sbt(ℓ, f, plan, np; kwargs...), plan.k
end

end # module SphericalBesselTransforms
