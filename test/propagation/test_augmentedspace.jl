using SurrogateModelling
using UncertaintyQuantification
using Random, Statistics
using Test

Random.seed!(42)

precise_rv = RandomVariable(Normal(0, 1), :x1)      # precise    -> aleatory
interval_rv = IntervalVariable(-1.5, 1.5, :x2)      # interval   -> epistemic
hybrid_rv = RandomVariable(ProbabilityBox{Normal}(  # parametric -> aleatory + epistemic
    Dict(:μ=>Interval(0,1), :σ=>Interval(0.1,1))),
    :x3
)

# all v_L (or v_U) of a spec list, in v-column order -- keeps the tests
# independent of the default v bounds
v_lower(specs) = reduce(vcat, [epistemic_params(s).v_L for s in specs])
v_upper(specs) = reduce(vcat, [epistemic_params(s).v_U for s in specs])

# true when f() throws -- lets @test_broken track "should throw but doesn't yet"
throws(f) = try f(); false catch; true end

@testset "testing θ ↔ v" begin
    for (θ_L, θ_U) in [(-1.5, 1.5), (0.0, 1.0), (2.3, 7.9)],
        (v_L, v_U) in [(-4.0, 4.0), (-2.2, 2.2)]

        lb, ub = compute_relaxed_bounds(θ_L, θ_U; v_L=v_L, v_U=v_U)

        # the interval ends land exactly on the v ends
        @test θ_to_v(θ_L, lb, ub) ≈ v_L
        @test θ_to_v(θ_U, lb, ub) ≈ v_U

        # going θ → v → θ gives back the same θ
        θ = θ_L .+ (θ_U - θ_L) .* rand(20)
        @test v_to_θ.(θ_to_v.(θ, lb, ub), lb, ub) ≈ θ
    end
end

@testset "InputSpec dispatch" begin
    @test InputSpec(precise_rv)  isa PreciseSpec
    @test InputSpec(interval_rv) isa IntervalSpec
    @test InputSpec(hybrid_rv)   isa HybridSpec

    s = InputSpec(interval_rv)
    @test (s.θ_L, s.θ_U, s.name) == (-1.5, 1.5, :x2)

    h = InputSpec(hybrid_rv)
    @test h.param_names == [:μ, :σ]          # distribution field order (T3)
    @test h.θ_L == [0.0, 0.1]
    @test h.θ_U == [1.0, 1.0]
    @test (n_u_dims(h), n_v_dims(h)) == (1, 2)

    # realize builds the right distribution from a θ vector
    d = make_dist(h, [0.5, 0.3])
    @test d isa Normal
    @test (mean(d), std(d)) == (0.5, 0.3)
end

@testset "spec_names" begin
    x_names, w_names, u_names, v_names = spec_names(InputSpec.([interval_rv, precise_rv]))
    @test x_names == [:x2, :x1]
    @test u_names == [:u]
    @test v_names == [:v]
    @test w_names == [:u, :v]

    x_names, w_names, u_names, v_names = spec_names(InputSpec.([precise_rv, precise_rv, interval_rv]))
    @test x_names == [:x1, :x1, :x2]
    @test u_names == [:u1, :u2]
    @test v_names == [:v]
    @test w_names == [:u1, :u2, :v]

    x_names, w_names, u_names, v_names = spec_names(InputSpec.([precise_rv, interval_rv, hybrid_rv]))
    @test x_names == [:x1, :x2, :x3]
    @test u_names == [:u1, :u3]
    @test v_names == [:v2, :v3_1, :v3_2]
    @test w_names == [:u1, :u3, :v2, :v3_1, :v3_2]
end

@testset "build_augmented_design" begin
    specs = InputSpec.([precise_rv, interval_rv, hybrid_rv])
    x_names, w_names, u_names, v_names = spec_names(specs)
    n = 200

    aug_df, phys_df = build_augmented_design(nothing, specs, n)

    @testset "shape and columns" begin
        @test propertynames(aug_df)  == w_names
        @test propertynames(phys_df) == x_names
        @test size(aug_df, 1) == n
        @test size(phys_df, 1) == n
        @test all(isfinite, Matrix(aug_df))
        @test all(isfinite, Matrix(phys_df))
    end

    @testset "ranges" begin
        # the interval input is θ itself and must stay inside [θ_L, θ_U]
        @test all(-1.5 .<= phys_df.x2 .<= 1.5)

        # every v column stays inside its [v_L, v_U]
        V = Matrix(aug_df[:, v_names])
        @test all(v_lower(specs)' .<= V .<= v_upper(specs)')

        # every epistemic parameter maps back inside its interval
        θ = reduce(vcat, [augmented_to_epistemic(V[i, :], specs)' for i in 1:n])
        @test all(-1.5 .<= θ[:, 1] .<= 1.5)       # x2
        @test all( 0.0 .<= θ[:, 2] .<= 1.0)       # x3: μ
        @test all( 0.1 .<= θ[:, 3] .<= 1.0)       # x3: σ
    end

    @testset "with a physical model" begin
        model = Model(df -> df.x1 .+ df.x2 .+ df.x3, :y)
        aug_y, phys_y = build_augmented_design(model, specs, 50)
        @test aug_y.y == phys_y.y
        @test phys_y.y ≈ phys_y.x1 .+ phys_y.x2 .+ phys_y.x3
    end
end

@testset "augmented_to_physical inverts the design" begin
    specs = InputSpec.([precise_rv, interval_rv, hybrid_rv])
    x_names, w_names, _, _ = spec_names(specs)
    aug_df, phys_df = build_augmented_design(nothing, specs, 200)

    for i in 1:size(aug_df, 1)
        w = Vector(aug_df[i, w_names])
        @test augmented_to_physical(w, specs) ≈ Vector(phys_df[i, x_names]) atol=1e-8
    end
end

@testset "augmented_to_epistemic at the corners" begin
    specs = InputSpec.([interval_rv, hybrid_rv])    # θ order: x2, μ, σ
    @test augmented_to_epistemic(v_lower(specs), specs) ≈ [-1.5, 0.0, 0.1]
    @test augmented_to_epistemic(v_upper(specs), specs) ≈ [ 1.5, 1.0, 1.0]
end

@testset "u is standard normal and independent of v" begin
    specs = InputSpec.([hybrid_rv])
    _, _, u_names, v_names = spec_names(specs)
    aug_df, _ = build_augmented_design(nothing, specs, 5000)

    u = aug_df[!, only(u_names)]
    @test mean(u) ≈ 0.0 atol=0.05
    @test std(u)  ≈ 1.0 atol=0.05
    for v in v_names
        @test abs(cor(u, aug_df[!, v])) < 0.05
    end
end

@testset "build_bounds" begin
    specs = InputSpec.([precise_rv, interval_rv, hybrid_rv])
    _, _, u_names, v_names = spec_names(specs)
    bounds_u, bounds_v = build_bounds(specs)

    @test length(bounds_u.lb) == length(u_names)
    @test length(bounds_v.lb) == length(v_names)
    @test bounds_u.lb == fill(-4.0, length(u_names))
    @test bounds_u.ub == fill( 4.0, length(u_names))
    @test bounds_v.lb == v_lower(specs)
    @test bounds_v.ub == v_upper(specs)
end

# Known bugs from the review: these are Broken until fixed. When a fix lands,
# Julia reports "Unexpected Pass" -- then switch @test_broken to @test.
@testset "known bugs" begin
    # T1: a truncated p-box must give a truncated distribution
    truncated_rv = RandomVariable(
        ProbabilityBox{Normal}(Dict(:μ=>Interval(0, 1), :σ=>1.0), 0.0, Inf), :xt
    )
    @test_broken make_dist(InputSpec(truncated_rv), [0.5]) isa Truncated

    # T2: a degenerate interval (θ_L == θ_U) must throw instead of giving NaN
    @test_broken throws(() -> compute_relaxed_bounds(1.0, 1.0))

    # T5: the same rng must give the same design
    specs = InputSpec.([precise_rv, interval_rv])
    @test_broken build_augmented_design(nothing, specs, 10; rng=MersenneTwister(1))[1] ==
                 build_augmented_design(nothing, specs, 10; rng=MersenneTwister(1))[1]
end
