"""
Modelo threshold gaussiano de um fator (Vasicek, 2002).
    ΔXᵢ = α·Z + √(1-α²)·εᵢ,   Z, εᵢ ~ N(0,1) iid
    default ⟺ ΔXᵢ ≤ Φ⁻¹(p)
"""

using Distributions, Random, Statistics

function simulate_threshold(; I=100, p=0.01, c=1.0, γ=0.40,
                            α=0.30, N=1_000_000, seed=42)
    rng = MersenneTwister(seed)
    K = quantile(Normal(), p)
    L = zeros(Float64, N)
    @inbounds for n in 1:N
        Z = randn(rng)
        defaults = 0
        for i in 1:I
            ε = randn(rng)
            X = α*Z + sqrt(1 - α^2)*ε
            if X ≤ K
                defaults += 1
            end
        end
        L[n] = γ * c * defaults
    end
    return L
end

if abspath(PROGRAM_FILE) == @__FILE__
    L = simulate_threshold(α=0.30)
    q99 = quantile(L, 0.99)
    println("=== Threshold gaussiano 1-fator, α=0.30 ===")
    println("I=100, p=1%, γ=40%, N=1M")
    println("  E[L]       = ", round(mean(L), digits=4))
    println("  std[L]     = ", round(std(L), digits=4))
    println("  VaR 99%    = ", round(q99, digits=3))
    println("  VaR 99,9%  = ", round(quantile(L, 0.999), digits=3))
    println("  VaR 99,97% = ", round(quantile(L, 0.9997), digits=3))
    println("  ES 99%     = ", round(mean(L[L .>= q99]), digits=3))
end
