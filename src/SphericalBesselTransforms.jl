"""
Spherical Bessel transforms on logarithmic grids with Talman's NumSBT algorithm:
J. D. Talman, "NumSBT: A subroutine for calculating spherical Bessel transforms
numerically", Comput. Phys. Commun. 180, 332 (2009).
"""
module SphericalBesselTransforms

using LinearAlgebra: LinearAlgebra, mul!, ldiv!
using Bessels: sphericalbesselj
using SpecialFunctions: loggamma
using FFTW: plan_rfft, plan_irfft, rfft
using PrecompileTools: @compile_workload

export SBTPlan
export SBTWorkspace
export sbt
export isbt
export sbtfreq

# Precisions supported by FFTW
const FFTWFloat = Union{Float32, Float64}

# === Grids ===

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

# === Plans ===

"""
    SBTPlan

Precomputed spherical Bessel transform of order ``l`` on a logarithmic grid,
applied as a linear operator:

```julia
p = SBTPlan(r, l; kmax)
g = p * f                               # g(k) = ∫ r² j_l(kr) f(r) dr on p.k
f = p \\ g                               # f(r) = (2/π) ∫ k² j_l(kr) g(k) dk on p.r
mul!(g, p, f; np = 0, workspace)        # in place
ldiv!(f, p, g; np = 0, workspace)
```

`inv(p)` is the inverse transform, from `p.k` to `p.r`; it shares the kernels
of `p`. The public fields are
 - `l`: the order,
 - `r`: the radial grid,
 - `k`: the conjugate grid (see [`sbtfreq`](@ref)),
 - `nr`: the number of points of each grid,
 - `normalize`: whether both directions carry ``\\sqrt{2/π}``, the symmetric
   convention, in place of 1 and ``2/π``.

The input should be smooth and decay at large argument, and must have length
`nr`. The keywords of `mul!` and `ldiv!` are
 - `np`: the input behaves as ``x^{l + np}`` as ``x → 0``, which is used to
   extrapolate it below the first grid point; `np` need not be an integer,
   `l + np ≥ -1`, and `*` and `\\` use `np = 0`.
 - `workspace`: an [`SBTWorkspace`](@ref), allocated if not given. Concurrent
   tasks may share a plan, but each needs its own workspace. The input, output
   and workspace must not alias each other.
"""
struct SBTPlan{T <: FFTWFloat, D, P, IP}
    l::Int
    nr::Int
    r::Vector{T}
    k::Vector{T}
    normalize::Bool
    Δρ::T  # log(r[i+1] / r[i]), the same on both grids
    premult::Vector{T}  # (x/xmin)^(3/2) on either grid; α = 3/2 of Eqs. (10)–(14)
    M_t::Vector{Complex{T}}  # nr
    Â::Vector{Complex{T}}  # nr + 1
    a::Vector{T}  # nr; a_n of Eq. (35) for n < nr
    rfft_plan::P  # 2nr → nr + 1
    irfft_plan::IP  # nr + 1 → 2nr
end

_flip(D::Symbol) = D === :forward ? :inverse : :forward

"""
    SBTPlan(r, l; kmax, normalize = false)
    SBTPlan{T}(r, l; kmax, normalize = false)

Construct an `SBTPlan` of order `l` from the logarithmic grid `r` to the
conjugate grid `sbtfreq(r; kmax)`. `r` is copied.

The plan works in precision `T`, `float(eltype(r))` by default; `Float32` and
`Float64` are supported.
"""
function SBTPlan(r::AbstractVector{<:Real}, l::Integer; kwargs...)
    return SBTPlan{float(eltype(r))}(r, l; kwargs...)
end

function SBTPlan{T}(
        r::AbstractVector{<:Real}, l::Integer; kmax::Real, normalize::Bool = false
    ) where {T <: FFTWFloat}
    _check_log_grid(r)
    return _sbtplan(T, r, l, kmax, normalize)
end

"""
    SBTPlan(rmin, rmax, nr, l; kmax, normalize = false)
    SBTPlan{T}(rmin, rmax, nr, l; kmax, normalize = false)

Construct an `SBTPlan` on the logarithmic grid of `nr` points from `rmin` to `rmax`.
"""
function SBTPlan(rmin::Real, rmax::Real, nr::Integer, l::Integer; kwargs...)
    T = float(promote_type(typeof(rmin), typeof(rmax)))
    return SBTPlan{T}(rmin, rmax, nr, l; kwargs...)
end

function SBTPlan{T}(
        rmin::Real, rmax::Real, nr::Integer, l::Integer;
        kmax::Real, normalize::Bool = false
    ) where {T <: FFTWFloat}
    0 < rmin < rmax || throw(ArgumentError("need 0 < rmin < rmax, got $rmin and $rmax"))
    nr >= 2 || throw(ArgumentError("nr must be at least 2, got $nr"))
    r = _logrange(Float64(rmin), Float64(rmax), nr)
    return _sbtplan(T, r, l, kmax, normalize)
end

# Build a forward plan on the validated logarithmic grid r.
function _sbtplan(::Type{T}, r, l, kmax, normalize) where {T}
    l >= 0 || throw(ArgumentError("l must be non-negative, got $l"))
    kmax > 0 || throw(ArgumentError("kmax must be positive, got $kmax"))
    nr = length(r)

    # The kernels are computed in Float64 whatever T: the phase κρmin t of the
    # large-k kernel reaches thousands of radians.
    rmin, rmax = Float64(first(r)), Float64(last(r))
    Δρ = log(rmax / rmin) / (nr - 1)
    κρmin = log(Float64(kmax) * rmin^2 / rmax)
    M_t, Â, a = _construct_kernels(l, nr, Δρ, κρmin)

    r = Vector{T}(r)
    k = _kgrid(r, T(kmax))
    premult = exp.(3 / 2 * Δρ .* (0:(nr - 1)))

    rfft_plan = plan_rfft(zeros(T, 2nr))
    irfft_plan = plan_irfft(zeros(Complex{T}, nr + 1), 2nr)

    return SBTPlan{T, :forward, typeof(rfft_plan), typeof(irfft_plan)}(
        Int(l), nr, r, k, normalize, T(Δρ), T.(premult),
        Complex{T}.(M_t), Complex{T}.(Â), T.(a),
        rfft_plan, irfft_plan
    )
end

function Base.inv(p::SBTPlan{T, D, P, IP}) where {T, D, P, IP}
    return SBTPlan{T, _flip(D), P, IP}(
        p.l, p.nr, p.r, p.k, p.normalize, p.Δρ, p.premult, p.M_t, p.Â, p.a,
        p.rfft_plan, p.irfft_plan
    )
end

Base.size(p::SBTPlan) = (p.nr, p.nr)

function Base.show(io::IO, p::SBTPlan{T, D}) where {T, D}
    return print(
        io, "SBTPlan{$T}(:$D, l = $(p.l), nr = $(p.nr), ",
        "r = $(first(p.r))…$(last(p.r)), k = $(first(p.k))…$(last(p.k)))"
    )
end

_grids(p::SBTPlan{T, :forward}) where {T} = (p.r, p.k)
_grids(p::SBTPlan{T, :inverse}) where {T} = (p.k, p.r)
_scale(p::SBTPlan{T, :forward}) where {T} = p.normalize ? sqrt(2 / T(π)) : one(T)
_scale(p::SBTPlan{T, :inverse}) where {T} = p.normalize ? sqrt(2 / T(π)) : 2 / T(π)

# === Kernels ===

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

function _construct_kernels(l, nr, Δρ, κρmin)
    Δt = 2π / (2nr * Δρ)  # Δρ Δt = 2π/N with N = 2nr, after Eq. (30)
    t = (0:(nr - 1)) .* Δt  # t_n of Eq. (31)

    # l = 0, Eqs. (19)–(20)
    Φ₁ = imag.(loggamma.(1 / 2 .- im .* t))
    Φ₂ = -atan.(tanh.(π .* t ./ 2))
    # The 2/N of Eq. (32) and the phase exp(i(κmin + ρmin)t) are folded into the
    # kernel. The kernel depends on the grids only through κmin + ρmin, so it serves
    # both directions (end of Sec. 3).
    M_t = sqrt(π / 2) .* exp.(im .* (Φ₁ .+ Φ₂ .+ κρmin .* t)) ./ nr

    # l = 1, Eq. (21)
    if isodd(l)
        φ = -Φ₂ .- atan.(2 .* t)
        M_t .*= exp.(2im .* φ)
    end

    # l ≥ 2, Eq. (24): M_l = exp(-2iφ_{l-1}) M_{l-2}
    for l′ in (isodd(l) ? 3 : 2):2:l
        φ = atan.(2 .* t ./ (2l′ - 1))
        M_t .*= exp.(-2im .* φ)
    end

    # a_n of Eq. (35) and its transform â_k of Eq. (37).
    # With Julia's sign convention (opposite to Eq. (30)), â*_k is rfft(a)_k.
    xs = exp.(κρmin .+ (0:(2nr - 1)) .* Δρ)
    a = _sphericalbesselj.(l, xs)
    Â = rfft(a)
    all(isfinite, M_t) && all(isfinite, Â) ||
        error("non-finite SBT kernels (l = $l, nr = $nr)")
    return (; M_t, Â, a = a[1:nr])
end

# === Workspaces ===

"""
    SBTWorkspace(plan)

Scratch buffers for `mul!` and `ldiv!` with `plan`, or with any plan of the same
precision and `nr`. Each concurrent task needs its own.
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

# === Transforms ===

function LinearAlgebra.mul!(
        g::AbstractVector{<:Real},
        plan::SBTPlan{T},
        f::AbstractVector{<:Real};
        np::Real = 0,
        workspace::SBTWorkspace{T} = SBTWorkspace(plan)
    ) where {T}
    x, y = _grids(plan)
    return _sbt!(g, f, plan, workspace, x, y, np, _scale(plan))
end

function LinearAlgebra.ldiv!(
        f::AbstractVector{<:Real}, plan::SBTPlan, g::AbstractVector{<:Real}; kwargs...
    )
    return mul!(f, inv(plan), g; kwargs...)
end

function Base.:*(plan::SBTPlan{T}, f::AbstractVector{<:Real}) where {T}
    return mul!(zeros(T, plan.nr), plan, f)
end

Base.:\(plan::SBTPlan, g::AbstractVector{<:Real}) = inv(plan) * g

function _sbt!(g, f, plan::SBTPlan{T}, ws::SBTWorkspace{T}, x, y, np, scale) where {T}
    _check_args(g, f, plan, ws, np)
    np = T(np)
    c_large = (first(x) / first(y))^(T(3) / 2) * scale
    _sbt_large_k!(g, f, plan, ws, np, c_large)
    _sbt_small_k!(ws.small_k, f, plan, ws, x, np, scale)
    switch = _find_switch_index(g, ws.small_k, ws.signal)
    copyto!(g, 1, ws.small_k, 1, switch)
    return g
end

function _check_args(g, f, plan::SBTPlan, ws::SBTWorkspace, np)
    # Below the first grid point f·(x/xmin)^(3/2) ∝ x^(l + np + 3/2) must decay.
    if !(plan.l + np >= -1)  # also rejects NaN
        throw(ArgumentError("need l + np ≥ -1, got l = $(plan.l) and np = $np"))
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

function _sbt_large_k!(g, f, plan::SBTPlan{T}, ws::SBTWorkspace{T}, np, c) where {T}
    nr, l = plan.nr, plan.l
    # The steps listed after Eq. (32), on the input grid extended below xmin.
    # Step 1: multiply f by (x/xmin)^(3/2).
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
        ws.spectrum[i] = conj(ws.spectrum[i]) * plan.M_t[i]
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

function _sbt_small_k!(g, f, plan::SBTPlan{T}, ws::SBTWorkspace{T}, x, np, c) where {T}
    nr = plan.nr
    # Eq. (34) with α = 0: the convolution s_m = Σ_n a_{m+n} b_n of Eq. (35),
    # with b_n = x_n³ f_n zero-padded to 2nr, evaluated with FFTs (Eqs. (36)–(38)).
    @inbounds for i in 1:nr
        ws.signal[i] = x[i]^3 * f[i]
    end
    ws.signal[(nr + 1):end] .= zero(T)
    mul!(ws.spectrum, plan.rfft_plan, ws.signal)
    @inbounds for i in 1:(nr + 1)
        ws.spectrum[i] = conj(ws.spectrum[i]) * plan.Â[i]
    end
    mul!(ws.signal, plan.irfft_plan, ws.spectrum)

    w = exp(-(plan.l + np + 3) * plan.Δρ)
    b₀ = x[1]^3 * f[1]
    t = _small_k_tail_start(plan, np)
    c *= plan.Δρ
    cb₀ = c * b₀
    @inbounds for i in 1:nr
        g[i] = muladd(cb₀, t, c * ws.signal[i])
        t = muladd(w, t, w * plan.a[i])
    end
    return g
end

# Most power-series terms summed in _small_k_tail_start.
const SMALL_K_TAIL_MAXTERMS = 100

# t_0 = Σ_{j ≥ 1} w^j a_{-j}, with a_{-j} = j_l(x₀ exp(-jΔρ)) and x₀ = kmin rmin, summed
# term by term over the power series j_l(x) = Σ_s c_s x^(l + 2s).
# x₀ is tiny for any sensible grid, so the series converges in a few terms.
function _small_k_tail_start(plan::SBTPlan{T}, np) where {T}
    l, Δρ = plan.l, plan.Δρ
    x₀ = first(plan.r) * first(plan.k)
    term = one(T)  # c_s x₀^(l + 2s), starting from x₀^l / (2l + 1)!!
    for j in 1:l
        term *= x₀ / (2j + 1)
    end
    t = zero(T)
    for s in 0:(SMALL_K_TAIL_MAXTERMS - 1)
        if s > 0
            term *= -x₀^2 / (2s * (2l + 2s + 1))
        end
        # Σ_{j ≥ 1} exp(-(2l + np + 3 + 2s) j Δρ)
        δ = term / expm1((2l + np + 3 + 2s) * Δρ)
        t += δ
        abs(δ) <= eps(T) * abs(t) && break
    end
    return t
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
            switch, best = h + findfirst(==(m), window_max)::Int, m
        end
    end
    switch == 0 && error("the small- and large-k branches have no finite overlap")
    return switch
end

# === One-off transforms ===

"""
    sbt(l, f, r; kmax, np = 0, normalize = false)

Return the spherical Bessel transform of order `l` of `f`, given on the
logarithmic grid `r`, on the grid `sbtfreq(r; kmax)`:

```math
g(k) = \\int_0^\\infty r^2 j_l(kr) f(r) \\, dr
```

Builds a plan on each call; reuse an [`SBTPlan`](@ref) for repeated
transforms. `np` and `normalize` are as for `SBTPlan`.
"""
function sbt(
        l::Integer,
        f::AbstractVector{<:Real},
        r::AbstractVector{<:Real};
        kmax::Real,
        np::Real = 0,
        normalize::Bool = false
    )
    plan = SBTPlan(r, l; kmax, normalize)
    return mul!(zeros(eltype(plan.r), plan.nr), plan, f; np)
end

"""
    isbt(l, g, k; rmax, np = 0, normalize = false)

Return the inverse spherical Bessel transform of order `l` of `g`, given on the
logarithmic grid `k`, on the grid `sbtfreq(k; kmax = rmax)`:

```math
f(r) = \\frac{2}{π} \\int_0^\\infty k^2 j_l(kr) g(k) \\, dk
```

Builds a plan on each call; reuse an [`SBTPlan`](@ref) for repeated
transforms. `np` and `normalize` are as for `SBTPlan`.
"""
function isbt(
        l::Integer,
        g::AbstractVector{<:Real},
        k::AbstractVector{<:Real};
        rmax::Real,
        np::Real = 0,
        normalize::Bool = false
    )
    plan = SBTPlan(k, l; kmax = rmax, normalize)
    T = eltype(plan.r)
    f = zeros(T, plan.nr)
    x, y = _grids(plan)
    return _sbt!(f, g, plan, SBTWorkspace(plan), x, y, np, _scale(inv(plan)))
end

# === Precompilation ===

# Compile the common call paths into the package image, so the first transform in a session
# doesn't spend about a second compiling. The FFTW plans made here are thrown away, so no
# pointers end up in the cache.
@compile_workload begin
    for T in (Float32, Float64)
        plan = SBTPlan{T}(1.0e-4, 10.0, 64, 1; kmax = 10.0)
        f = exp.(-plan.r)
        g = plan * f
        plan \ g
        workspace = SBTWorkspace(plan)
        mul!(g, plan, f; workspace)
        ldiv!(f, plan, g; workspace)
        sbt(1, f, plan.r; kmax = T(10))
        isbt(1, g, plan.k; rmax = T(10))
    end
end

end # module SphericalBesselTransforms
