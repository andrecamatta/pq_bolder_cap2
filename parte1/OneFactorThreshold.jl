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

# Vasicek (2002): forma fechada do quantil da fração de defaults no limite I → ∞.
# Quantil-q da perda condicional E[L|Z]: γ · Φ((Φ⁻¹(p) + α·Φ⁻¹(q)) / √(1-α²))
vasicek_loss_quantile(; p, α, γ=1.0, q=0.99) =
    γ * cdf(Normal(), (quantile(Normal(), p) + α*quantile(Normal(), q)) / sqrt(1 - α^2))

# Paradoxo da diversificação: VaR99% / E[L] em função de I (threshold + limite Vasicek)
function diversification_table(; p=0.01, α=0.30, γ=0.40, N=100_000)
    println("Paradoxo da diversificação (threshold, α=$α):")
    println("  I       E[L]     std/mean   VaR99%/E[L]")
    for I in [50, 100, 500, 2000]
        L = simulate_threshold(; I, p, α, γ, N, seed=I)
        println("  ", lpad(I, 6), "  ", round(mean(L), digits=3),
                "    ", round(std(L)/mean(L), digits=3),
                "       ", round(quantile(L, 0.99)/mean(L), digits=2))
    end
    var_inf = vasicek_loss_quantile(; p, α, γ, q=0.99)
    println("  I→∞   (Vasicek closed-form)   VaR99%/E[L] = ",
            round(var_inf / (γ*p), digits=2))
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
    println()
    diversification_table()
end
