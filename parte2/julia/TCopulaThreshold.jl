using Distributions, Random

# Threshold model com cópula t via normal-variance mixture.
# ΔXᵢ = √(ν/W) · (α·Z + √(1-α²)·εᵢ),  W ~ χ²(ν);
# default se ΔXᵢ ≤ F⁻¹_{tν}(p).
function simulate_t_threshold(; I=100, p=0.01, γ=0.40,
                              α=0.30, ν=10, N=1_000_000, seed=42)
    rng = MersenneTwister(seed)
    K = quantile(TDist(ν), p)
    W_dist = Chisq(ν)
    L = zeros(Float64, N)
    for n in 1:N
        Z = randn(rng)
        W = rand(rng, W_dist)
        scale = sqrt(ν / W)
        defaults = 0
        for i in 1:I
            ε = randn(rng)
            X = scale * (α*Z + sqrt(1 - α^2)*ε)
            X ≤ K && (defaults += 1)
        end
        L[n] = γ * defaults
    end
    return L
end
