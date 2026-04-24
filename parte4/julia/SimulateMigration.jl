using Distributions, Random

# Uma iteração de migração para carteira de I obrigores com
# rating inicial rm[i], systemic weight α, thresholds K (q × q).
# Retorna o novo rating por obrigor.
function simulate_step(rm::Vector{Int}, K::Matrix{Float64};
                      α=0.30, rng=Random.default_rng())
    I, q = length(rm), size(K, 1)
    Z = randn(rng)
    new_rating = Vector{Int}(undef, I)
    for i in 1:I
        ε = randn(rng)
        ΔX = α * Z + sqrt(1 - α^2) * ε
        # novo rating = primeiro j tal que ΔX ≤ K[rm[i], j]
        j = q
        while j ≥ 1 && ΔX > K[rm[i], j]
            j -= 1
        end
        new_rating[i] = max(j, 1)
    end
    return new_rating
end

# LGD estocástico Beta, parâmetros por método dos momentos
function beta_params_from_moments(μ, v)
    @assert 0 < μ < 1
    @assert 0 < v < μ * (1 - μ)
    α = μ * (μ * (1 - μ) / v - 1)
    β = α * (1 - μ) / μ
    return (α=α, β=β)
end
