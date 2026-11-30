"""
    GaussianProcess <: UQModel

A Gaussian Process (GP) surrogate model for uncertainty quantification.

Stores training data, kernel/mean hyperparameters, and the trained posterior
distribution. Must be fitted before predictions can be made.

# Fields
- `X::Matrix{Float64}`: Training inputs of shape `(n_samples, n_dims)`, **scaled**
- `y::Vector{Float64}`: Training output of length `n_samples`, **scaled**
- `mean_type::AbstractGPMean`: Prior mean specification (e.g. `GPZeroMean()`)
- `kernel_type::AbstractGPKernel`: Kernel specification (e.g. `GPMatern52()`)
- `θ0::NamedTuple`: Initial hyperparameter values, without constraint wrappers
- `θ::NamedTuple`: Current kernel hyperparameters
- `θ_param::NamedTuple`: Initial hyperparameters *with* their constraints
  (`bounded`/`positive`). It defines the unconstrained space `flat_θ` lives in and
  is never overwritten, so `fit!` can build restart points from it.
- `flat_θ::Vector{Float64}`: Flattened (unconstrained) form of `θ`, as used by Optim.jl
- `posterior`: Trained GP posterior (in scaled units), or `nothing` if not yet fitted
- `y_symbol::Symbol`: Name of the output column in the original `DataFrame`
- `x_names::Vector{Symbol}`: Names of the input columns, used for column-safe prediction
- `scaler::ScalingPipeline`: Input/output scaling fitted on the raw training data
- `unflatten`: Inverse of `value_flatten` - reconstructs a `NamedTuple` from a flat vector
- `mean_prefit`, `kernel_prefit`: Mean/kernel objects built at the initial `θ`
- `kernel_postfit`: Kernel object built at the optimised `θ` (in scaled units)
- `learn_noise::Bool`: If `true`, observation noise σ² is included as a learnable
  hyperparameter; if `false`, a fixed adaptive jitter is used instead

# Notes
here the subscript "_prefit/_postfit" refers to building the mean and or kernel
either with the initial θ / the optimal θ.
"""
mutable struct GaussianProcess <: UQModel
    X::Matrix{Float64}
    y::Vector{Float64}

    mean_type:: AbstractGPMean
    kernel_type:: AbstractGPKernel
    θ0::NamedTuple
    θ::NamedTuple
    θ_param::NamedTuple
    flat_θ::Vector{Float64}

    posterior::Union{AbstractGPs.PosteriorGP, Nothing}

    y_symbol::Symbol
    x_names::Vector{Symbol}
    scaler::ScalingPipeline
    unflatten
    mean_prefit
    kernel_prefit
    kernel_postfit
    learn_noise::Bool
end

"""
    GaussianProcess(data, y_symbol; mean_type, kernel_type, θ, learn_noise,
                    input_scaler, output_scaler)

Construct a `GaussianProcess` surrogate from a `DataFrame`.

Extracts inputs `X` and output `y` from `data`, scales them, initialises
hyperparameters, and prepares the model for training via `fit!`.

# Arguments
- `data::DataFrame`: Training dataset containing both inputs and the output column
- `y_symbol::Symbol`: Name of the output column in `data`

# Keyword Arguments
- `mean_type::AbstractGPMean`: Prior mean specification. Defaults to `GPZeroMean()`
- `kernel_type::AbstractGPKernel`: Kernel specification. Defaults to `GPMatern52()`
- `θ::Union{NamedTuple, Nothing}`: Initial hyperparameters. If `nothing`
sensible defaults are inferred from `X` and `y`. Defaults to `nothing`

- `learn_noise::Bool`: Whether to learn observation noise as a hyperparameter.
Set to `true` for noisy simulators, `false` for deterministic ones. Defaults to `false`

- `input_scaler::Type{<:AbstractScaler}`: Scaler applied to the inputs before fitting
(and to every `Xnew` in `predict`). Defaults to `IdentityScaler` (no scaling).
Note: CABO evaluates `gp.kernel_postfit` on raw inputs, so keep the default there.

- `output_scaler::Type{<:AbstractScaler}`: Scaler applied to the output before fitting;
predictions are converted back to raw units. Defaults to `ZScoreScaler`.

# Returns
- `GaussianProcess`: An unfitted model ready to be trained with `fit!(gp)`

# Examples
```julia
gp = GaussianProcess(train_df, :y)
gp = GaussianProcess(train_df, :y; mean_type=GPZeroMean())
gp = GaussianProcess(train_df, :y; kernel_type=GPSquaredExponential(), learn_noise=true)
gp = GaussianProcess(train_df, :y; input_scaler=MinMaxScaler)
```

# Notes
- All columns in `data` except `y_symbol` are treated as inputs
- A user's supplied θ is in scaled units
"""
function GaussianProcess(
    data::DataFrame,
    y_symbol::Symbol;
    mean_type::AbstractGPMean          = GPZeroMean(),
    kernel_type::AbstractGPKernel      = GPMatern52(),
    θ::Union{NamedTuple, Nothing}      = nothing,
    learn_noise::Bool                  = false,
    input_scaler::Type{<:AbstractScaler}  = IdentityScaler,
    output_scaler::Type{<:AbstractScaler} = ZScoreScaler,
)

    x_names = propertynames(data[:, Not(y_symbol)])

    X_raw   = Matrix{Float64}(data[:, x_names])
    y_raw   = Vector{Float64}(data[:, y_symbol])
 
    scaler = fit_pipeline(X_raw, y_raw, input_scaler, output_scaler)
    X = scale_input(scaler, X_raw)
    y = scale_output(scaler, y_raw)
    

    # Infer starting values from data if not provided (avoids flat/degenerate regions)
    θ0 = isnothing(θ) ? default_θ0(kernel_type, X, y) : θ
    θ  = isnothing(θ) ? default_θ(kernel_type, X, y) : θ

    # Optim.jl needs a flat Vector{Float64}; unflatten reconstructs the NamedTuple after optimisation
    flat_θ, unflatten = value_flatten(θ)

    mean_prefit = build_mean(mean_type, X, y)
    kernel_prefit = build_kernel(kernel_type, unflatten(flat_θ))

    return GaussianProcess(
        X,
        y,
        mean_type,
        kernel_type,
        θ0,
        θ,
        θ,          # θ_param: kept with its constraints for building restart points
        flat_θ,
        nothing,
        y_symbol,
        x_names,
        scaler,
        unflatten,
        mean_prefit,
        kernel_prefit,
        nothing,
        learn_noise
    )
end


# ============================================================
# Training
# ============================================================

# ------------------------------------------------------------
# Restart points (all in the unconstrained space of gp.unflatten)
# ------------------------------------------------------------

# Copy of the parameter NamedTuple `θ` (possibly nested, e.g. composite kernels)
# where every bounded `lengthscale` sits at fraction t ∈ (0, 1) of the log-range
# between its own bounds. `found[]` is set to true if any lengthscale was replaced.
function _with_lengthscale_at(θ::NamedTuple, t::Real, found::Ref{Bool})
    vals = map(keys(θ), values(θ)) do k, v
        if k === :lengthscale && v isa ParameterHandling.BoundedArray
            found[] = true
            lb, ub = v.lower_bound, v.upper_bound
            l = exp(log(lb) + t * (log(ub) - log(lb)))
            ParameterHandling.bounded(fill(l, size(v.unconstrained_value)), lb, ub)
        elseif v isa NamedTuple
            _with_lengthscale_at(v, t, found)
        else
            v
        end
    end
    return NamedTuple{keys(θ)}(vals)
end

# n start points with the lengthscale(s) spread evenly on a log scale between
# their bounds; the other hyperparameters keep their initial values. Returns an
# empty vector if θ_param has no bounded lengthscale (e.g. a user-supplied θ).
function _lengthscale_grid_starts(θ_param::NamedTuple, n::Int)
    n < 1 && return Vector{Float64}[]
    ts = range(0, 1; length=n + 2)[2:end-1]   # open interval: bounded() rejects the bounds
    found = Ref(false)
    starts = [first(value_flatten(_with_lengthscale_at(θ_param, t, found))) for t in ts]
    return found[] ? starts : Vector{Float64}[]
end

# n random perturbations of `flat`, with a growing spread
_perturbed_starts(flat::Vector{Float64}, n::Int) =
    [flat .+ 0.5 * i .* randn(length(flat)) for i in 1:n]


# shared by fit! and refit!: minimise the NLML from every start point,
# keep the best result
function _train!(gp::GaussianProcess, starts::Vector{Vector{Float64}})
    mean = build_mean(gp.mean_type, gp.X, gp.y)
    Xrows = RowVecs(gp.X)
    noise(θ) = gp.learn_noise ? θ.noise : 1e-8

    nlml(flat_θ) = begin
        θ = gp.unflatten(flat_θ)
        kernel = build_kernel(gp.kernel_type, θ)
        -logpdf(GP(mean, kernel)(Xrows, noise(θ)), gp.y)
    end
    grad!(g, θ) = (g .=  last(
        DifferentiationInterface.value_and_gradient(
            nlml, AutoMooncake(; config=nothing), θ
        )
    ))

    results = map(enumerate(starts)) do (i, start)
        try
            Optim.optimize(nlml, grad!, start, LBFGS(), Optim.Options(show_trace=false); inplace=true)
        catch
            @warn "Optimization failed at restart $i..."
            nothing
        end
    end

    valid = filter(!isnothing, results)
    isempty(valid) && error("All optimisation restarts failed.")
    best  = argmin(r -> r.minimum, valid)

    θ_opt = gp.unflatten(best.minimizer)
    gp.flat_θ         = best.minimizer
    gp.θ              = θ_opt
    gp.kernel_postfit = build_kernel(gp.kernel_type, θ_opt)
    gp.posterior      = posterior(GP(mean, gp.kernel_postfit)(Xrows, noise(θ_opt)), gp.y)
    return gp
end

"""
    fit!(gp::GaussianProcess)

Train the GP by minimizing the negative log marginal likelihood (NLML) over the kernel
hyperparameters, then store the optimised posterior in `gp.posterior`.

Optimisation is performed with L-BFGS using exact gradients via `Mooncake.jl`
automatic differentiation, from `n_restarts` start points (see Notes).

# Arguments
- `gp::GaussianProcess`: An unfitted (or previously fitted) GP model. Modified in-place.

# Returns
- `gp::GaussianProcess`: The same object, now with `gp.θ` and `gp.posterior` updated

# Examples
```julia
gp = GaussianProcess(train_df, :y)
fit!(gp)
```

# Notes
- **Noise handling:**
  - If `gp.learn_noise = true`: noise variance σ² is included in `θ` and optimised
  - If `gp.learn_noise = false`: noise is set to `1e-8` during hyperparameter
    optimisation (keeps the marginal-likelihood surface well-conditioned)
- Runs `n_restarts` optimisations (default 10) and keeps the lowest-NLML result:
  one from the current `θ`, the others with the lengthscale(s) spread evenly on a
  log scale between their bounds. The NLML often has a second minimum at a tiny
  lengthscale; spreading the starts makes sure the smooth minimum is tried too.
  If `θ` has no bounded lengthscale (e.g. a user-supplied `θ`), random
  perturbations of the current `θ` are used instead.
- Use [`refit!`](@ref) instead for subsequent adaptive-sampling updates - it
  warm-starts from the current optimum with far fewer restarts, since the
  hyperparameters shouldn't need to move far after adding one point.
- Convergence is not guaranteed - check `gp.θ` for reasonable hyperparameter values
  if predictions look off
"""
function fit!(gp::GaussianProcess; n_restarts::Int = 10)
    grid = _lengthscale_grid_starts(gp.θ_param, n_restarts - 1)
    others = isempty(grid) ? _perturbed_starts(gp.flat_θ, n_restarts - 1) : grid
    return _train!(gp, [[gp.flat_θ]; others])
end


"""
    refit!(gp::GaussianProcess, X_new, y_new)

Append new training points and re-optimise hyperparameters, WARM-STARTING
from `gp.θ` (the previous optimum) instead of restarting from scratch.

It runs only 3 restarts (the current optimum and 2 random perturbations of it), since
the hyperparameters shouldn't need to move far after adding one point.

`X_new` and `y_new` are in raw units; they are scaled with the scaler fitted at
construction. The lengthscale bounds also stay those computed at construction.

# Arguments
- `gp::GaussianProcess`: A previously fitted model. Modified in-place.
- `X_new::AbstractMatrix{Float64}`: New training input rows to append
- `y_new::AbstractVector{Float64}`: Corresponding new output values

# Returns
- `gp::GaussianProcess`: The same object, with `gp.X`, `gp.y`, `gp.θ`, and
  `gp.posterior` all updated

"""
function refit!(gp::GaussianProcess, X_new::AbstractMatrix{Float64}, y_new::AbstractVector{Float64})
    gp.X = vcat(gp.X, scale_input(gp.scaler, X_new))    # reuse the stored scaler, never fit a new one
    gp.y = vcat(gp.y, scale_output(gp.scaler, y_new))
    return _train!(gp, [[gp.flat_θ]; _perturbed_starts(gp.flat_θ, 2)])
end

"""
    predict(gp::GaussianProcess, Xnew::AbstractMatrix{Float64}; mode=:mean_and_var, n_samples=1)

Return posterior predictions at new input locations. This is the single source
of truth for GP prediction - [`evaluate!`](@ref) is a thin DataFrame-writing
wrapper around this function; both share identical logic for every mode.

# Arguments
- `gp::GaussianProcess`: A fitted GP model (i.e. `fit!` has been called)
- `Xnew::AbstractMatrix{Float64}`: New input points, one row per point, same
  column order as `gp.x_names`. Accepts plain `Matrix` or a `@view`/`SubArray`.

# Keyword Arguments
- `mode::Symbol`: One of:
    - `:mean` - returns `μ::Vector{Float64}` only. Never forms the full posterior
    covariance (cheapest mode).

    - `:var` - returns `σ²::Vector{Float64}`, the marginal **variance** at each
    point (matches `evaluate!`'s `_var` column and `AbstractGPs`'
    `mean_and_var` convention).

    - `:mean_and_var` (default) - returns `(μ, var)`, mean and variance. 
    
    - `:sample` - draws `n_samples` jointly-correlated realizations from the
    posterior at `Xnew` and returns them as an `(n_points x n_samples)` matrix.
    Unlike the other modes, this genuinely needs the full joint covariance
    (samples must be correlated across points), so it cannot use a
    marginal-only fast path.

    - `n_samples::Int`: Number of posterior samples to draw. Only used when
    `mode = :sample`. Defaults to `1`.

# Returns
Depends on `mode` -- see above.

# Examples
```julia
fit!(gp)
μ, σ         = predict(gp, X_new)                               # :mean_and_var (default)
μ            = predict(gp, X_new; mode=:mean)
σ2           = predict(gp, X_new; mode=:var)
G            = predict(gp, X_new; mode=:sample, n_samples=20)
```

"""
function predict(
    gp::GaussianProcess,
    Xnew::AbstractMatrix{Float64};
    mode::Symbol = :mean_and_var,
    n_samples::Int = 1,
)
    gp.posterior === nothing && error("GP has not been trained yet. Call fit!(gp) first.")
    s = gp.scaler
    Xrows = RowVecs(scale_input(s, Xnew))   # the posterior lives in scaled units

    if mode === :mean
        # mean-only path: never forms the n×n posterior covariance
        mean_scaled = mean(gp.posterior(Xrows))
        return inverse_mean(s, mean_scaled)

    elseif mode === :var
        _, v = mean_and_var(gp.posterior, Xrows)   # marginal VARIANCE
        return inverse_variance(s, v)

    elseif mode === :mean_and_var
        μ, v = mean_and_var(gp.posterior, Xrows)
        return inverse_mean(s, μ), inverse_variance(s, v)   # (mean, VARIANCE)

    elseif mode === :sample
        fp = gp.posterior(Xrows, 1e-8)                    # full joint covariance
        return unscale(s.output_scaler, rand(fp, n_samples))                  # n_points × n_samples

    else
        throw(ArgumentError("Unknown mode: $mode. Choose :mean, :var, :mean_and_var, or :sample."))
    end
end

"""
    evaluate!(gp, data; mode=:mean, n_samples=1)

Compute GP predictions and write the results as new columns into `data` in-place.

A thin wrapper around `predict`, all computation happens there; this
function only extracts the input matrix, calls `predict`, and writes the
result into the appropriate column(s) of `data`. Keeping the two in sync this
way means there is exactly one implementation of the actual GP query logic.

The output column names are derived from `gp.y_symbol`:
- `:mean`         -> adds `y_mean`  (writes to `gp.y_symbol` directly, per original convention)
- `:var`          -> adds `y_var`
- `:mean_and_var` -> adds both `y_mean` and `y_var`
- `:sample`       -> adds `y_sample_1`, `y_sample_2`, ... for `n_samples` draws

# Arguments
- `gp::GaussianProcess`: A fitted GP model
- `data::DataFrame`: Dataset to predict on. Modified in-place. Must contain the input columns

# Keyword Arguments
- `mode::Symbol`: What to compute. One of `:mean`, `:var`, `:mean_and_var`, `:sample`.
- `n_samples::Int`: Number of posterior samples to draw. Only used when `mode = :sample`.

# Returns
- `nothing` - results are written directly into `data`

# Examples
```julia
gp = GaussianProcess(train_df, :y)
fit!(gp)

evaluate!(gp, df)                                  # adds :y (mean)
evaluate!(gp, df; mode=:mean_and_var)              # adds :y_mean and :y_var
evaluate!(gp, df; mode=:sample, n_samples=50)      # adds :y_sample_1 ... :y_sample_50
```

# Notes
- Prefer `evaluate!` over `predict` when you want to keep predictions attached
  to the original dataset for downstream analysis or export

- `:mean_and_var` internally requests `predict(...; mode=:mean_and_var)` 

"""
function evaluate!(
    gp        ::GaussianProcess,
    data      ::Union{DataFrame, DataFrameRow};
    mode      ::Symbol = :mean,
    n_samples ::Int    = 1,
)
    gp.posterior === nothing && error("Call fit!(gp) before evaluate!.")

    Xmat = Matrix(data[:, gp.x_names])

    col_mean = gp.y_symbol
    col_var  = Symbol(string(gp.y_symbol, "_var"))

    if mode === :mean
        data[!, gp.y_symbol] = predict(gp, Xmat; mode=:mean)

    elseif mode === :var
        data[!, col_var] = predict(gp, Xmat; mode=:var)

    elseif mode === :mean_and_var
        μ, var = predict(gp, Xmat; mode=:mean_and_var)
        data[!, col_mean] = μ
        data[!, col_var]  = var

    elseif mode === :sample
        samples = predict(gp, Xmat; mode=:sample, n_samples=n_samples)
        for i in 1:n_samples
            col = Symbol(string(gp.y_symbol, "_sample_", i))
            data[!, col] = samples[:, i]
        end

    else
        throw(ArgumentError("Unknown mode: $mode. Choose :mean, :var, :mean_and_var, or :sample."))
    end

    return nothing
end

export GaussianProcess, fit!, refit!, predict, evaluate!