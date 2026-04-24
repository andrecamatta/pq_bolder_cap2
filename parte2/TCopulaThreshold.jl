"""
Threshold model com cópula t via normal-variance mixture.
    ΔXᵢ = √(ν/W) · (α·Z + √(1-α²)·εᵢ),   W ~ χ²(ν)
    default ⟺ ΔXᵢ ≤ F⁻¹_{tν}(p)
"""

using Distributions, Random, Statistics

function simulate_t_threshold(; I=100, p=0.01, γ=0.40,
                              α=0.30, ν=10, N=1_000_000, seed=42)
    rng = MersenneTwister(seed)
    K = quantile(TDist(ν), p)
    W_dist = Chisq(ν)
    L = zeros(Float64, N)
    @inbounds for n in 1:N
        Z = randn(rng)
        W = rand(rng, W_dist)
        scale = sqrt(ν / W)
        defaults = 0
        for i in 1:I
            ε = randn(rng)
            X = scale * (α*Z + sqrt(1 - α^2)*ε)
            if X ≤ K
                defaults += 1
            end
        end
        L[n] = γ * defaults
    end
    return L
end

if abspath(PROGRAM_FILE) == @__FILE__
    for ν in [4, 10, 20]
        L = simulate_t_threshold(; α=0.30, ν)
        q99 = quantile(L, 0.99); q999 = quantile(L, 0.999); q9997 = quantile(L, 0.9997)
        println("=== t-copula, ν=$ν, α=0.30 ===")
        println("  E[L]=", round(mean(L), digits=3),
                "  std=", round(std(L), digits=3),
                "  VaR99%=", round(q99, digits=2),
                "  VaR99.9%=", round(q999, digits=2),
                "  VaR99.97%=", round(q9997, digits=2))
    end
end
