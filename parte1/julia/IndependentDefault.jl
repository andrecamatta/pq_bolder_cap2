using Distributions, Random, Statistics

# Modelo independent-default: defaults Bernoulli iid
function simulate_independent(; I=100, p=0.01, c=1.0, γ=0.40,
                              N=1_000_000, seed=42)
    rng = MersenneTwister(seed)
    L = zeros(Float64, N)
    for n in 1:N
        defaults = 0
        for i in 1:I
            rand(rng) < p && (defaults += 1)
        end
        L[n] = γ * c * defaults
    end
    return L
end

if abspath(PROGRAM_FILE) == @__FILE__
    L_ind = simulate_independent()
    println("E[L] = ", mean(L_ind))
    println("std[L] = ", std(L_ind))
    println("VaR 99% = ", quantile(L_ind, 0.99))
    println("VaR 99,9% = ", quantile(L_ind, 0.999))
    println("ES 99% = ", mean(L_ind[L_ind .>= quantile(L_ind, 0.99)]))
end
