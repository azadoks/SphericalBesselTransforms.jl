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
julia> r = exp.(range(log(1e-5), log(20), 1000));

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
julia> using SphericalBesselTransforms, LinearAlgebra
julia> l = 0; kmax = 500.0;
julia> r = exp.(range(log(1e-5), log(20), 1000));
julia> f = [0.5 * beta^3 * exp(-beta * ri) for ri in r, beta in (2, 3, 4)];

# create a plan for order l, from the grid or from its parameters
julia> plan = SBTPlan(r, l; kmax)
julia> plan = SBTPlan(1e-5, 20, 1000, l; kmax)

# perform many transforms; the plan acts like a matrix
julia> g = [plan * f[:, i] for i in axes(f, 2)]

# and transform back
julia> f2 = plan \ g[1]

# in place, without allocating
julia> ws = SBTWorkspace(plan); g1 = similar(r);
julia> mul!(g1, plan, f[:, 1]; workspace = ws)

# access the domain of g
julia> k = plan.k
```
