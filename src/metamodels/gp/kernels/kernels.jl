"""
Abstract Kernel Interface. Every concrete kernel must implement:
  - default_θ(k, X, y)   → data-driven NamedTuple of constrained params
  - build_kernel(k, θ)   → KernelFunctions.jl kernel object
  - kernel_name(k)       → human-readable string
"""

abstract type AbstractGPKernel end

# Interface guards
function default_θ(k::AbstractGPKernel, ::Matrix, ::Vector)
    error("default_θ not implemented for kernel $(typeof(k)). ")
end

function default_θ0(k::AbstractGPKernel, ::Matrix, ::Vector)
    error("default_θ0 not implemented for kernel $(typeof(k)). ")
end


function build_kernel(k::AbstractGPKernel, ::NamedTuple)
    error("build_kernel not implemented for kernel $(typeof(k)). ")
end

kernel_name(k::AbstractGPKernel) = string(typeof(k))  # fallback


# Shared utilities used by all kernels

"""
    median_pairwise_distance(X::Matrix) -> Float64
    min_pairwise_distance(X::Matrix) -> Float64
    max_pairwise_distance(X::Matrix) -> Float64


Computes the median, min and max Euclidean distance between all pairs of rows in X.
Used as a data-driven initialisation for the lengthscale hyperparameter.
"""
function median_pairwise_distance(X::Matrix)
    n = size(X, 1)
    n < 2 && return 1.0  # fallback for tiny datasets
    dists = [norm(X[i, :] - X[j, :]) for i in 1:n for j in i+1:n]
    m = median(dists)
    return m > 0 ? m : 1.0  # guard against degenerate cases
end

function min_pairwise_distance(X::Matrix)
    n = size(X,1); n < 2 && return 1.0
    m = minimum(norm(X[i,:]-X[j,:]) for i in 1:n for j in i+1:n)
    m > 0 ? m : 1.0
end
function max_pairwise_distance(X::Matrix)
    n = size(X,1); n < 2 && return 1.0
    maximum(norm(X[i,:]-X[j,:]) for i in 1:n for j in i+1:n)
end

"""
    lengthscale_bounds(X::Matrix) -> (l_min, l_max)

Bounds for the lengthscale hyperparameter:
  - `l_min` = smallest distance between two training points. A shorter lengthscale
    makes neighbouring points uncorrelated, and the GP falls back to its prior mean
    between them (the degenerate "white noise" fit).
  - `l_max` = largest distance between two training points, but at least `2 l_min`
    so the interval never collapses (e.g. with only two points).
"""
function lengthscale_bounds(X::Matrix)
    l_min = min_pairwise_distance(X)
    l_max = max(max_pairwise_distance(X), 2 * l_min)
    return l_min, l_max
end

"""
    _ard_init(X::Matrix, y::Vector) -> (l, l_min, l_max, σ²)

Shared starting values for `default_ard_θ` and `default_ard_θ0`. The starting
lengthscale is kept strictly inside its bounds, because `ParameterHandling.bounded`
rejects a value that sits on a bound.
"""
function _ard_init(X::Matrix, y::Vector)
    d = size(X, 2)
    l_min, l_max = lengthscale_bounds(X)

    l = [median_pairwise_distance(X[:, j:j]) for j in 1:d]   # one l per input
    l = clamp.(l, 1.01 * l_min, 0.99 * l_max)

    σ² = max(var(y), 1e-6)   # safeguard against σ² = 0 (constant output)
    return l, l_min, l_max, σ²
end

"""
    default_ard_θ(X::Matrix, y::Vector) -> NamedTuple

Returns the standard Automatic Relevance Determination (ARD) hyperparameter initialisation shared by
stationary kernels (Materns & SqExponential):
  - lengthscale: one per input dimension, initialised to median pairwise distance,
    bounded by [`lengthscale_bounds`](@ref)
  - variance:    initialised to var(y)
  - noise:       initialised to 1e-7 (deterministic simulator). `ParameterHandling.positive`
    needs a value above √eps ≈ 1.5e-8.
"""
function default_ard_θ(X::Matrix, y::Vector)
    l, l_min, l_max, σ² = _ard_init(X, y)

    return (
        lengthscale = ParameterHandling.bounded(l, l_min, l_max),
        variance    = ParameterHandling.bounded(σ², 1e-9, 100*σ²),
        noise       = ParameterHandling.positive(1e-7),
    )
end

function default_ard_θ0(X::Matrix, y::Vector)
    l, _, _, σ² = _ard_init(X, y)

    return (
        lengthscale = l,
        variance    = σ²,
        noise       = 1e-7,
    )
end


export 
    build_kernel,
    GPSquaredExponential, GPMatern52, GPMatern32, GPMatern12, GPCompositeKernel,
    kernel_name, default_θ, default_ard_θ,  default_θ0, default_ard_θ0, build_kernel,
    median_pairwise_distance, min_pairwise_distance, max_pairwise_distance,
    lengthscale_bounds