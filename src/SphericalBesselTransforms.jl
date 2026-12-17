"""
Spherical Bessel transforms on logarithmic grids with Talman's NumSBT algorithm:
J. D. Talman, "NumSBT: A subroutine for calculating spherical Bessel transforms
numerically", Comput. Phys. Commun. 180, 332 (2009).
"""
module SphericalBesselTransforms

using LinearAlgebra: mul!
using Bessels: sphericalbesselj
using SpecialFunctions: loggamma
using FFTW: plan_rfft, plan_irfft, rfft

export SBTPlan
export SBTWorkspace
export sbt!
export sbt
export isbt!
export isbt
export sbtfreq

# Equation numbers refer to the paper cited in the module docstring.

# Precisions supported by FFTW.
const FFTWFloat = Union{Float32, Float64}

# j_l(x), with 0 where Bessels.jl returns NaN in place of an underflowing value (it
# does for some l ≥ 38 at small x). |j_l(x)| ≤ x^l / (2l + 1)!! bounds the true value.
function _sphericalbesselj(l, x)
    j = sphericalbesselj(l, x)
    isfinite(j) && return j
    log_double_factorial = loggamma(2l + 2) - l * log(2) - loggamma(l + 1)
    if l * log(x) - log_double_factorial < log(eps(x)^4)
        return zero(j)
    end
    throw(DomainError(x, "sphericalbesselj($l, $x) is not finite"))
end

# Kernels for l in 0:lmax: Ml_t for the large-k branch (Eqs. (12)–(24) and (32)) and
# Âl for the small-k branch (Eq. (37)). κρmin = κmin + ρmin = log(kmin rmin).
function _construct_kernels(lmax, nr, Δρ, κρmin)
    Δt = 2π / (2nr * Δρ)  # Δρ Δt = 2π/N with N = 2nr, after Eq. (30)
    t = (0:(nr - 1)) .* Δt  # t_n of Eq. (31)
    Ml_t = zeros(Complex{eltype(t)}, nr, lmax + 1)

    # l = 0, Eqs. (19)–(20)
    Φ₁ = imag.(loggamma.(1 / 2 .- im .* t))
    Φ₂ = -atan.(tanh.(π .* t ./ 2))
    # The 2/N of Eq. (32) and the phase exp(i(κmin + ρmin)t) are folded into the
    # kernel. The kernel depends on the grids only through κmin + ρmin, so it serves
    # both directions (end of Sec. 3).
    Ml_t[:, 1] .= sqrt(π / 2) .* exp.(im .* (Φ₁ .+ Φ₂ .+ κρmin .* t)) ./ nr

    # l = 1, Eq. (21)
    if lmax >= 1
        φ = -Φ₂ .- atan.(2 .* t)
        Ml_t[:, 2] .= exp.(2im .* φ) .* Ml_t[:, 1]
    end

    # l ≥ 2, Eq. (24): M_l = exp(-2iφ_{l-1}) M_{l-2}
    for l in 2:lmax
        φ = atan.(2 .* t ./ (2l - 1))
        Ml_t[:, l + 1] .= exp.(-2im .* φ) .* Ml_t[:, l - 1]
    end

    # a_n of Eq. (35) and its transform â_k of Eq. (37).
    # With Julia's sign convention (opposite to Eq. (30)), â*_k is rfft(a)_k.
    xs = exp.(κρmin .+ (0:(2nr - 1)) .* Δρ)
    jl_x = [_sphericalbesselj(l, x) for x in xs, l in 0:lmax]
    Âl = rfft(jl_x, 1)
    all(isfinite, Ml_t) && all(isfinite, Âl) ||
        error("non-finite SBT kernels (lmax = $lmax, nr = $nr)")
    return (; Ml_t, Âl)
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
    sbtfreq(r; kmax)

Return the logarithmic ``k`` grid conjugate to the logarithmic grid `r`, ending
at `kmax`: ``k_i = k_{\\max} \\, r_i / r_{\\max}``. `sbtfreq(k; kmax = rmax)`
recovers `r`.
"""
function sbtfreq(r::AbstractVector{<:Real}; kmax::Real)
    _check_log_grid(r)
    return _kgrid(float.(r), float(eltype(r))(kmax))
end

"""
    SBTPlan

Precomputed plan for spherical Bessel transforms with [`sbt`](@ref) and
[`isbt`](@ref) on a logarithmic grid. Its public fields are
 - `r`: the radial grid,
 - `k`: the conjugate grid (see [`sbtfreq`](@ref)),
 - `nr`: the number of points of each grid,
 - `lmax`: the largest supported order ``l``.

A plan is not modified by transforms and can be shared between tasks.
"""
struct SBTPlan{T <: FFTWFloat, P, IP}
    lmax::Int
    nr::Int
    r::Vector{T}
    k::Vector{T}
    Δρ::T  # log(r[i+1] / r[i]), the same on both grids
    premult::Vector{T}  # (x/xmin)^(3/2) on either grid; α = 3/2 of Eqs. (10)–(14)
    Ml_t::Matrix{Complex{T}}  # nr × (lmax + 1)
    Âl::Matrix{Complex{T}}  # (nr + 1) × (lmax + 1)
    rfft_plan::P  # 2nr → nr + 1
    irfft_plan::IP  # nr + 1 → 2nr
end

"""
    SBTPlan(r; kmax, lmax = 10)
    SBTPlan{T}(r; kmax, lmax = 10)

Construct an `SBTPlan` for orders `0:lmax` on the logarithmic grid `r` and the
conjugate grid `sbtfreq(r; kmax)`. `r` is copied.

The plan works in precision `T`, `float(eltype(r))` by default; `Float32` and
`Float64` are supported.
"""
SBTPlan(r::AbstractVector{<:Real}; kwargs...) = SBTPlan{float(eltype(r))}(r; kwargs...)

function SBTPlan{T}(
        r::AbstractVector{<:Real}; kmax::Real, lmax::Integer = 10
    ) where {T <: FFTWFloat}
    _check_log_grid(r)
    return _sbtplan(T, r, kmax, lmax)
end

"""
    SBTPlan(rmin, rmax, nr; kmax, lmax = 10)
    SBTPlan{T}(rmin, rmax, nr; kmax, lmax = 10)

Construct an `SBTPlan` on the logarithmic grid of `nr` points from `rmin` to `rmax`.
"""
function SBTPlan(rmin::Real, rmax::Real, nr::Integer; kwargs...)
    T = float(promote_type(typeof(rmin), typeof(rmax)))
    return SBTPlan{T}(rmin, rmax, nr; kwargs...)
end

function SBTPlan{T}(
        rmin::Real, rmax::Real, nr::Integer; kmax::Real, lmax::Integer = 10
    ) where {T <: FFTWFloat}
    0 < rmin < rmax || throw(ArgumentError("need 0 < rmin < rmax, got $rmin and $rmax"))
    nr >= 2 || throw(ArgumentError("nr must be at least 2, got $nr"))
    return _sbtplan(T, _logrange(Float64(rmin), Float64(rmax), nr), kmax, lmax)
end

# Build a plan on the validated logarithmic grid r.
function _sbtplan(::Type{T}, r, kmax, lmax) where {T}
    lmax >= 0 || throw(ArgumentError("lmax must be non-negative, got $lmax"))
    kmax > 0 || throw(ArgumentError("kmax must be positive, got $kmax"))
    nr = length(r)

    # The kernels are computed in Float64 whatever T: the phase κρmin t of the
    # large-k kernel reaches thousands of radians.
    rmin, rmax = Float64(first(r)), Float64(last(r))
    Δρ = log(rmax / rmin) / (nr - 1)
    κρmin = log(Float64(kmax) * rmin^2 / rmax)
    Ml_t, Âl = _construct_kernels(lmax, nr, Δρ, κρmin)

    r = Vector{T}(r)
    k = _kgrid(r, T(kmax))
    premult = exp.(3 / 2 * Δρ .* (0:(nr - 1)))

    rfft_plan = plan_rfft(zeros(T, 2nr))
    irfft_plan = plan_irfft(zeros(Complex{T}, nr + 1), 2nr)

    return SBTPlan{T, typeof(rfft_plan), typeof(irfft_plan)}(
        Int(lmax), nr, r, k, T(Δρ), T.(premult),
        Complex{T}.(Ml_t), Complex{T}.(Âl),
        rfft_plan, irfft_plan
    )
end

"""
    SBTWorkspace(plan)

Scratch buffers for [`sbt!`](@ref) and [`isbt!`](@ref) with `plan`. Each
concurrent task needs its own.
"""
struct SBTWorkspace{T}
    signal::Vector{T}  # 2nr, real side of the rfft/irfft pair
    spectrum::Vector{Complex{T}}  # nr + 1, complex side of the rfft/irfft pair
    small_k::Vector{T}  # nr, result of the small-k branch
end

function SBTWorkspace(plan::SBTPlan{T}) where {T}
    return SBTWorkspace{T}(
        zeros(T, 2plan.nr), zeros(Complex{T}, plan.nr + 1), zeros(T, plan.nr)
    )
end

function _check_args(g, l, f, plan::SBTPlan, ws::SBTWorkspace, np)
    if !(0 <= l <= plan.lmax)
        throw(ArgumentError("l = $l is outside 0:$(plan.lmax) supported by the plan"))
    end
    # Below the first grid point f·(x/xmin)^(3/2) ∝ x^(l + np + 3/2) must decay.
    if l + np < -1
        throw(ArgumentError("need l + np ≥ -1, got l = $l and np = $np"))
    end
    Base.require_one_based_indexing(f, g)
    if length(f) != plan.nr || length(g) != plan.nr
        throw(
            DimensionMismatch(
                "input and output must have length nr = $(plan.nr), " *
                    "got $(length(f)) and $(length(g))"
            )
        )
    end
    if length(ws.signal) != 2plan.nr || length(ws.spectrum) != plan.nr + 1 ||
            length(ws.small_k) != plan.nr
        throw(DimensionMismatch("workspace does not match plan (nr = $(plan.nr))"))
    end
    if _aliases(f, ws) || _aliases(g, ws)
        throw(ArgumentError("input and output must not alias the workspace"))
    end
    Base.mightalias(g, f) && throw(ArgumentError("input and output must not alias"))
    return nothing
end

function _aliases(a, ws::SBTWorkspace)
    return Base.mightalias(a, ws.signal) || Base.mightalias(a, ws.spectrum) ||
        Base.mightalias(a, ws.small_k)
end

# Large-k branch (α = 3/2), scaled by c.
function _sbt_large_k!(g, l, f, plan::SBTPlan{T}, ws::SBTWorkspace{T}, np, c) where {T}
    nr = plan.nr
    # The steps listed after Eq. (32), on the input grid extended below xmin.
    # Below xmin, f is extrapolated as C x^(np + l) (Sec. 4):
    # at the extension points x_i = xmin exp(-(nr + 1 - i)Δρ),
    # f·(x/xmin)^(3/2) is f[1] exp(-(np + l + 3/2)(nr + 1 - i)Δρ),
    # built here as a running product.
    q = exp(-(np + l + T(3) / 2) * plan.Δρ)
    v = T(f[1])
    @inbounds for i in nr:-1:1
        v *= q
        ws.signal[i] = v
    end
    @inbounds for i in 1:nr
        ws.signal[nr + i] = f[i] * plan.premult[i]
    end
    # Step 2: FFT to obtain ζ_n of Eq. (29)
    # (conjugated: Julia's sign convention is opposite to Eq. (30)).
    mul!(ws.spectrum, plan.rfft_plan, ws.signal)
    # Step 3: multiply by the kernel and keep n < N/2 (Eq. (31)).
    @inbounds for i in 1:nr
        ws.spectrum[i] = conj(ws.spectrum[i]) * plan.Ml_t[i, l + 1]
    end
    ws.spectrum[nr + 1] = zero(Complex{T})
    # Steps 4 and 5: inverse FFT and divide by (y/ymin)^(3/2).
    # irfft counts n = 0 once and n ≥ 1 twice, so nr·irfft is the real part of the
    # n < N/2 sum of Eq. (31) with the trapezoidal half weight on n = 0.
    mul!(ws.signal, plan.irfft_plan, ws.spectrum)
    c *= nr
    @inbounds for i in 1:nr
        g[i] = c * ws.signal[nr + i] / plan.premult[i]
    end
    return g
end

# Small-k branch (α = 0) on the input grid x, scaled by c.
function _sbt_small_k!(g, l, f, plan::SBTPlan{T}, ws::SBTWorkspace{T}, x, c) where {T}
    nr = plan.nr
    # Eq. (34) with α = 0: the convolution s_m = Σ_n a_{m+n} b_n of Eq. (35),
    # with b_n = x_n³ f_n zero-padded to 2nr, evaluated with FFTs (Eqs. (36)–(38)).
    @inbounds for i in 1:nr
        ws.signal[i] = x[i]^3 * f[i]
    end
    ws.signal[(nr + 1):end] .= zero(T)
    mul!(ws.spectrum, plan.rfft_plan, ws.signal)
    @inbounds for i in 1:(nr + 1)
        ws.spectrum[i] = conj(ws.spectrum[i]) * plan.Âl[i, l + 1]
    end
    mul!(ws.signal, plan.irfft_plan, ws.spectrum)
    c *= plan.Δρ
    @inbounds for i in 1:nr
        g[i] = c * ws.signal[i]
    end
    return g
end

# Half-width of the window in _find_switch_index.
const SWITCH_HALFWIDTH = 4

# Last index at which to use the small-k result g_small over the large-k result
# g_large. Sec. 4 switches where the branches' absolute difference is smallest; a
# single point can be an accidental crossing of the two, so the largest difference
# over a window is minimized instead. d is scratch space of length ≥ length(g_large).
function _find_switch_index(g_large, g_small, d)
    n, h = length(g_large), SWITCH_HALFWIDTH
    @inbounds @simd for i in 1:n
        δ = abs(g_large[i] - g_small[i])
        d[i] = ifelse(isnan(δ), oftype(δ, Inf), δ)
    end
    # Windows of the first h points, truncated at the left edge.
    switch, best = 0, oftype(first(d), Inf)
    m = zero(best)
    @inbounds for i in 1:min(h, n)
        for j in (i == 1 ? 1 : i + h):min(i + h, n)
            m = max(m, d[j])
        end
        if m < best
            switch, best = i, m
        end
    end
    # Sliding maximum by doubling: afterwards d[i] = max(d[i:min(i + 2h, n)]), the
    # window of point i + h. Each pass is a vectorized max of two shifted copies.
    width = 1
    while width < 2h + 1
        s = min(width, 2h + 1 - width)
        @inbounds @simd for i in 1:(n - s)
            d[i] = max(d[i], d[i + s])
        end
        width += s
    end
    if n > h
        window_max = view(d, 1:(n - h))
        m = minimum(window_max)
        if m < best
            switch, best = h + findfirst(==(m), window_max), m
        end
    end
    switch == 0 && error("the small- and large-k branches have no finite overlap")
    return switch
end

_get_scale(::Type{T}, normalize, inverse) where {T} =
    normalize ? sqrt(2 / T(π)) : inverse ? 2 / T(π) : one(T)

# Transform f on the grid x into g on the conjugate grid y, scaled by `scale`.
function _sbt!(
        g, l, f, plan::SBTPlan{T}, ws::SBTWorkspace{T}, x, y, np, scale
    ) where {T}
    _check_args(g, l, f, plan, ws, np)
    c_large = (first(x) / first(y))^(T(3) / 2) * scale
    _sbt_large_k!(g, l, f, plan, ws, np, c_large)
    _sbt_small_k!(ws.small_k, l, f, plan, ws, x, scale)
    switch = _find_switch_index(g, ws.small_k, ws.signal)
    copyto!(g, 1, ws.small_k, 1, switch)
    return g
end

"""
    sbt(l, f, plan::SBTPlan; np = 0, normalize = false, workspace = SBTWorkspace(plan))

Compute the spherical Bessel transform of order `l` of `f`, given on `plan.r`,
returning ``g`` on `plan.k`:

```math
g(k) = \\int_0^\\infty r^2 j_l(kr) f(r) \\, dr
```

`f` should be smooth and decay at large ``r``, and must have length `plan.nr`;
`0 ≤ l ≤ plan.lmax`. [`isbt`](@ref) is the inverse.

- `np`: `f(r) ∝ r^(l + np)` as ``r → 0``, used to extrapolate `f` below
  `r[1]`; `l + np ≥ -1`.
- `normalize`: scale by ``\\sqrt{2/π}``, the symmetric convention in which
  `sbt` and `isbt` share the same prefactor.
- `workspace`: scratch space, allocated if not given. Concurrent tasks may share
  `plan`, but each needs its own [`SBTWorkspace`](@ref).
"""
function sbt(l::Integer, f::AbstractVector{<:Real}, plan::SBTPlan{T}; kwargs...) where {T}
    return sbt!(zeros(T, plan.nr), l, f, plan; kwargs...)
end

"""
    sbt!(g, l, f, plan::SBTPlan; np = 0, normalize = false, workspace = SBTWorkspace(plan))

In-place version of [`sbt`](@ref), writing into `g`. `g`, `f` and `workspace`
must not alias each other.
"""
function sbt!(
        g::AbstractVector{<:Real},
        l::Integer,
        f::AbstractVector{<:Real},
        plan::SBTPlan{T};
        np::Integer = 0,
        normalize::Bool = false,
        workspace::SBTWorkspace{T} = SBTWorkspace(plan)
    ) where {T}
    scale = _get_scale(T, normalize, false)
    return _sbt!(g, l, f, plan, workspace, plan.r, plan.k, np, scale)
end

"""
    sbt(l, f, r; kmax, np = 0, normalize = false)

Return the spherical Bessel transform of order `l` of `f`, given on the
logarithmic grid `r`, on the grid `sbtfreq(r; kmax)`. Builds a plan on each
call; reuse an [`SBTPlan`](@ref) for repeated transforms. `np` and `normalize`
are as for `sbt(l, f, plan)`.
"""
function sbt(
        l::Integer,
        f::AbstractVector{<:Real},
        r::AbstractVector{<:Real};
        kmax::Real,
        np::Integer = 0,
        normalize::Bool = false
    )
    l >= 0 || throw(ArgumentError("l must be non-negative, got $l"))
    return sbt(l, f, SBTPlan(r; kmax, lmax = l); np, normalize)
end

"""
    isbt(l, g, plan::SBTPlan; np = 0, normalize = false, workspace = SBTWorkspace(plan))

Compute the inverse spherical Bessel transform of order `l` of `g`, given on
`plan.k`, returning ``f`` on `plan.r`:

```math
f(r) = \\frac{2}{π} \\int_0^\\infty k^2 j_l(kr) g(k) \\, dk
```

so that `isbt(l, sbt(l, f, plan), plan) ≈ f`. If `normalize`, the prefactor is
``\\sqrt{2/π}`` instead of ``2/π``, matching `sbt(...; normalize = true)`.
The requirements and the other keywords are as for [`sbt`](@ref), with ``k`` in
place of ``r``.
"""
function isbt(l::Integer, g::AbstractVector{<:Real}, plan::SBTPlan{T}; kwargs...) where {T}
    return isbt!(zeros(T, plan.nr), l, g, plan; kwargs...)
end

"""
    isbt!(f, l, g, plan::SBTPlan; np = 0, normalize = false, workspace = SBTWorkspace(plan))

In-place version of [`isbt`](@ref), writing into `f`. `f`, `g` and `workspace`
must not alias each other.
"""
function isbt!(
        f::AbstractVector{<:Real},
        l::Integer,
        g::AbstractVector{<:Real},
        plan::SBTPlan{T};
        np::Integer = 0,
        normalize::Bool = false,
        workspace::SBTWorkspace{T} = SBTWorkspace(plan)
    ) where {T}
    scale = _get_scale(T, normalize, true)
    return _sbt!(f, l, g, plan, workspace, plan.k, plan.r, np, scale)
end

"""
    isbt(l, g, k; rmax, np = 0, normalize = false)

Return the inverse spherical Bessel transform of order `l` of `g`, given on the
logarithmic grid `k`, on the grid `sbtfreq(k; kmax = rmax)`. Builds a plan on
each call; reuse an [`SBTPlan`](@ref) for repeated transforms. `np` and
`normalize` are as for `isbt(l, g, plan)`.
"""
function isbt(
        l::Integer,
        g::AbstractVector{<:Real},
        k::AbstractVector{<:Real};
        rmax::Real,
        np::Integer = 0,
        normalize::Bool = false
    )
    l >= 0 || throw(ArgumentError("l must be non-negative, got $l"))
    # The grids are interchangeable (k_i = kmax r_i / rmax), so a plan built on k
    # with kmax = rmax has plan.r == k and plan.k == r: transform forward on it.
    plan = SBTPlan(k; kmax = rmax, lmax = l)
    T = eltype(plan.r)
    scale = _get_scale(T, normalize, true)
    f = zeros(T, plan.nr)
    return _sbt!(f, l, g, plan, SBTWorkspace(plan), plan.r, plan.k, np, scale)
end

end # module SphericalBesselTransforms
