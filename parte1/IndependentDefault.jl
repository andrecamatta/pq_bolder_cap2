"""
Modelo independent-default: defaults Bernoulli iid.
Cada obrigor entra em default com probabilidade p, independente dos demais.
"""

using Distributions, Random, Statistics

function simulate_independent(; I=100, p=0.01, c=1.0, γ=0.40, N=1_000_000, seed=42)
    rng = MersenneTwister(seed)
    L = zeros(Float64, N)
    @inbounds for n in 1:N
        defaults = 0
        for i in 1:I
            if rand(rng) < p
                defaults += 1
            end
        end
        L[n] = γ * c * defaults
    end
    return L
end

# Paradoxo da diversificação: VaR99% / E[L] em função de I
function diversification_table(; p=0.01, γ=0.40, N=100_000)
    println("Paradoxo da diversificação (independent-default):")
    println("  I       E[L]     std/mean   VaR99%/E[L]")
    for I in [50, 100, 500, 2000, 10_000]
        L = simulate_independent(; I, p, γ, N, seed=I)
        println("  ", lpad(I, 6), "  ", round(mean(L), digits=3),
                "    ", round(std(L)/mean(L), digits=3),
                "       ", round(quantile(L, 0.99)/mean(L), digits=2))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    L = simulate_independent()
    q99 = quantile(L, 0.99)
    println("=== Modelo independent-default ===")
    println("I=100, p=1%, γ=40%, N=1M")
    println("  E[L]       = ", round(mean(L), digits=4))
    println("  std[L]     = ", round(std(L), digits=4))
    println("  VaR 99%    = ", round(q99, digits=3))
    println("  VaR 99,9%  = ", round(quantile(L, 0.999), digits=3))
    println("  ES 99%     = ", round(mean(L[L .>= q99]), digits=3))
    println()
    diversification_table()
end
