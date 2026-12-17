# SphericalBesselTransforms.jl
Implementation of the spherical Bessel transform (SBT) on logarithmic radial grids as described in [1]. Largely adapted from the python implementation [pySBT](https://github.com/QijingZheng/pySBT).

[1] J. D. Talman, NumSBT: A subroutine for calculating spherical Bessel transforms numerically, Computer Physics Communications 180, 332 (2009).

## Quick start

```julia
# install the package
pkg> add https://github.com/azadoks/SphericalBesselTransforms.jl.git

# load the module
julia> using SphericalBesselTransforms

# set up a _logarithmic_ grid
julia> r = collect(logrange(1e-5, 20, 1000));

# evaluate a function on the grid
julia> f = 0.5 * 2.0^3 * exp.(-2.0 * r);

# Bessel order / angular momentum
julia> l = 0;

# transform, and the k grid it lives on
julia> g = sbt(l, f, r; kmax = 500);
julia> k = sbtfreq(r; kmax = 500);

# transform back (r = sbtfreq(k; kmax = 20))
julia> f2 = isbt(l, g, k; rmax = 20);
```

## Planning an SBT

```julia
# set up
julia> using SphericalBesselTransforms
julia> lmax=5; kmax=500.0;
julia> r = collect(logrange(1e-5, 20, 1000));
julia> f = [0.5 * beta^3 * exp(-beta * ri) for ri in r, beta in (2, 3, 4)];

# create the SBT plan, from the grid or from its parameters
julia> plan = SBTPlan(r; ℓmax = lmax, kmax)
julia> plan = SBTPlan(1e-5, 20, 1000; ℓmax = lmax, kmax)

# perform many transforms
julia> g = [sbt(0, f[:,i], plan) for i in axes(f, 2)]

# access the domain of g
julia> k = plan.k
```
