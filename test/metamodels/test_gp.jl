using SurrogateModelling, UncertaintyQuantification
using AbstractGPs, ParameterHandling
using DataFrames, Random, Statistics
using Test

Random.seed!(42)

# testing the one dimensional construction of GP

println("testing GP surrogate: 1D construction...")
@testset "1D Construction" begin
    # deterministic design: no RNG needed for the data
    n_train = 8
    x = collect(range(0, 1; length=n_train))
    data = DataFrame(x = x, y = (6 .* x .- 2).^2 .* sin.(12 .* x .- 4))   # Forrester

    gp = GaussianProcess(data, :y)

    @test size(gp.X) == (n_train, 1)
    @test gp.y ≈ scale_output(gp.scaler, data.y)
    @test gp.x_names == [:x]              # every column except :y is an input
    @test gp.y_symbol == :y
    @test gp.kernel_type isa GPMatern52   # the documented default
    @test gp.posterior === nothing        # not fitted yet
    @test length(gp.θ0.lengthscale) == 1  # ARD: one lengthscale per input
    @test_throws ErrorException predict(gp, gp.X)   # predicting before fit! must fail
end

# testing the higher dimension construction of GP
println("testing GP surrogate: 2D construction...")
@testset "2D Construction" begin
    # aleatory design using UQ.jl
    n_train =10
    
    x1 = RandomVariable(Uniform(-1, 1), :x1)
    x2 = RandomVariable(Uniform(-1, 1), :x2)

    model = Model( # himmelblau
        df -> (df.x1 .^ 2 .+ df.x2 .- 11) .^ 2 .+ (df.x1 .+ df.x2 .^ 2 .- 7) .^ 2,
        :y
    )

    data_train = sample([x1, x2], MonteCarlo(n_train))
    evaluate!(model, data_train)

    gp = GaussianProcess(data_train, :y)

    @test size(gp.X) == (n_train, 2)
    @test gp.y ≈ scale_output(gp.scaler, data_train.y)
    @test gp.x_names == [:x1, :x2]        # every column except :y is an input
    @test gp.y_symbol == :y
    @test gp.kernel_type isa GPMatern52   # the documented default
    @test gp.posterior === nothing        # not fitted yet
    @test length(gp.θ0.lengthscale) == 2  # ARD: one lengthscale per input
    @test_throws ErrorException predict(gp, gp.X)   # predicting before fit! must fail
end

println("testing GP surrogate: fitting...")
@testset "Fitting" begin
    n_train = 10
    n_test = 1001
    
    x1 = RandomVariable(Uniform(-1, 1), :x1)
    x2 = RandomVariable(Uniform(-1, 1), :x2)

    model = Model( # himmelblau
        df -> (df.x1 .^ 2 .+ df.x2 .- 11) .^ 2 .+ (df.x1 .+ df.x2 .^ 2 .- 7) .^ 2,
        :y
    )

    data_train = sample([x1, x2], MonteCarlo(n_train))
    data_test = sample([x1, x2], MonteCarlo(n_test))

    # adds the output vector :y to the dataframes
    evaluate!(model, data_train)
    evaluate!(model, data_test)

    gp = GaussianProcess(data_train, :y)
    
    θ_pre = ParameterHandling.value(gp.θ)   # unwrap the bounded/positive constraint 

    # fitting the hyperparameters to data
    fit!(gp)

    θ_post = gp.θ

    @testset "pre-fit parameters" begin
        # θ0 holds the same values as θ, without the constraint wrappers.
        @test gp.θ0.lengthscale ≈ θ_pre.lengthscale
        @test gp.θ0.variance ≈ θ_pre.variance
    end

    @testset "optimiser improved the fit" begin
        nlml(gp, θ) = -logpdf(GP(build_kernel(gp.kernel_type, θ))(RowVecs(gp.X), 1e-8), gp.y)

        @test gp.posterior !== nothing
        @test θ_post.lengthscale != θ_pre.lengthscale   # the parameters moved...
        @test nlml(gp, θ_post) < nlml(gp, θ_pre)          # ...and in the right direction
    end

    @testset "hyperparameters stay within their bounds" begin
        l_min, l_max = lengthscale_bounds(gp.X)   # same bounds as default_ard_θ
        @test all(l_min .≤ θ_post.lengthscale .≤ l_max)
        @test 1e-9 ≤ θ_post.variance ≤ 100 * var(gp.y)
    end    

    @testset "interpolates the training data" begin
        X_train = Matrix(data_train[:, gp.x_names])
        μ_train, σ2_train = predict(gp, X_train)
        @test maximum(abs.(μ_train .- data_train.y)) ≤ 1e-6 * std(data_train.y)
        @test maximum(σ2_train) / var(data_train.y) ≈ 1e-8 atol = 1e-10
    end
end

println("testing GP surrogate: predict...")
@testset "Predict" begin
    n_train = 10
    n_test = 1001
    
    x1 = RandomVariable(Uniform(-1, 1), :x1)
    x2 = RandomVariable(Uniform(-1, 1), :x2)

    model = Model( # himmelblau
        df -> (df.x1 .^ 2 .+ df.x2 .- 11) .^ 2 .+ (df.x1 .+ df.x2 .^ 2 .- 7) .^ 2,
        :y
    )

    data_train = sample([x1, x2], MonteCarlo(n_train))

    # adds the output vector :y to the dataframes
    evaluate!(model, data_train)

    gp = GaussianProcess(data_train, :y)
    fit!(gp)

    X_new = [0.1 0.2; -0.7 0.4; 0.9 -0.9]
    m = size(X_new, 1)

    μ, σ² = predict(gp, X_new)

    n_samples = 5
    gp_samples = predict(gp, X_new; mode=:sample, n_samples=n_samples)
    
    @test predict(gp, X_new; mode = :mean) ≈ μ
    @test predict(gp, X_new; mode = :var)  ≈ σ²   # :var gives a variance, the
    @test size(gp_samples) == (m, n_samples)          # m rows (points) × 5 columns (samples)
end

println("testing GP surrogate: small designs...")
@testset "Small designs" begin
    forrester(x) = (6x - 2)^2 * sin(12x - 4)

    # n = 3 evenly spaced: the median distance equals the minimum distance, so
    # the starting lengthscale must be pulled strictly inside its bounds
    # n = 2: the minimum and maximum distance are equal
    for x in ([1/6, 1/2, 5/6], [0.2, 0.8])
        gp = GaussianProcess(DataFrame(x = x, y = forrester.(x)), :y)
        l_min, l_max = lengthscale_bounds(gp.X)
        @test l_min < l_max
        @test l_min < only(gp.θ0.lengthscale) < l_max
        fit!(gp)
        @test predict(gp, reshape(x, :, 1); mode=:mean) ≈ forrester.(x) atol=1e-6
    end
end

println("testing GP surrogate: scalers...")
@testset "Scalers" begin
    # inputs far from [0, 1], output with a large offset and scale
    x1 = collect(range(100, 200; length=12))
    x2 = shuffle(collect(range(-5, 5; length=12)))
    y  = 1e3 .+ 50 .* sin.(x1 ./ 20) .+ 10 .* x2
    data = DataFrame(x1 = x1, x2 = x2, y = y)
    X_raw = Matrix(data[:, [:x1, :x2]])

    gp = GaussianProcess(data, :y; input_scaler=MinMaxScaler, output_scaler=ZScoreScaler)
    @test gp.scaler.input_scaler isa MinMaxScaler
    @test all(0 .≤ gp.X .≤ 1)                   # inputs stored in scaled units
    @test mean(gp.y) ≈ 0 atol=1e-12             # output stored in scaled units
    @test std(gp.y) ≈ 1

    fit!(gp)
    # predict takes RAW inputs and returns RAW outputs
    μ, σ² = predict(gp, X_raw)
    @test μ ≈ y rtol=1e-6
    @test all(σ² .≥ 0)

    # no scaling at all must also work
    gp_id = GaussianProcess(data, :y; output_scaler=IdentityScaler)
    @test gp_id.y == y
end