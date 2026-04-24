using Distributions, Random, Statistics

# Modelo threshold gaussiano de 1 fator (Vasicek 2002)
# ΔXᵢ = α·Z + √(1-α²)·εᵢ;  default se ΔXᵢ ≤ Φ⁻¹(p)
function simulate_threshold(; I=100, p=0.01, c=1.0, γ=0.40,
                            α=0.30, N=1_000_000, seed=42)
    rng = MersenneTwister(seed)
    K = quantile(Normal(), p)
    L = zeros(Float64, N)
    for n in 1:N
        Z = randn(rng)
        defaults = 0
        for i in 1:I
            ε = randn(rng)
            X = α*Z + sqrt(1 - α^2)*ε
            X ≤ K && (defaults += 1)
        end
        L[n] = γ * c * defaults
    end
    return L
end

if abspath(PROGRAM_FILE) == @__FILE__
    L_thr = simulate_threshold(α=0.30)
    println("E[L] = ", mean(L_thr))
    println("std[L] = ", std(L_thr))
    println("VaR 99% = ", quantile(L_thr, 0.99))
    println("VaR 99,9% = ", quantile(L_thr, 0.999))
    println("ES 99% = ", mean(L_thr[L_thr .>= quantile(L_thr, 0.99)]))
end
