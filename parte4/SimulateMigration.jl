"""
Simulação de credit migration sobre carteira com ratings heterogêneos.
Combina:
- threshold model 1-fator gaussiano (ΔXᵢ = α·Z + √(1-α²)·εᵢ)
- migração multi-estado via thresholds K da matriz S&P
- perda por default: LGD Beta estocástica
- perda por migração: D_m · ΔS · c
"""

using Distributions, Random, Statistics
include(joinpath(@__DIR__, "MigrationThresholds.jl"))

# Spreads típicos USD corporate 5y (bps → decimal)
const SP_SPREAD = Dict(
    "AAA" => 40, "AA" => 55, "A" => 78, "BBB" => 111,
    "BB" => 184, "B" => 321, "CCC" => 885, "D" => 0
)

"""
    beta_params(μ, v)

Parâmetros (α, β) da distribuição Beta por método dos momentos.
Requer v < μ(1-μ).
"""
function beta_params(μ, v)
    @assert 0 < μ < 1
    @assert 0 < v < μ*(1-μ)
    α = μ * (μ*(1-μ)/v - 1)
    β = α * (1-μ) / μ
    return (α=α, β=β)
end

"""
    simulate_portfolio_migration(; I, initial_ratings, N, ...)

Simula N iterações da carteira e devolve L_default, L_migration, L_total.

Parâmetros canônicos da série:
- I=100, ratings heterogêneos (10 A + 30 BBB + 40 BB + 20 B)
- α_sistêmico = 0.30
- LGD ~ Beta com μ=0.60, σ=0.25
- D_m = 4.75 anos (duration modificada)
- c = 1.0 (exposição unitária)
"""
function simulate_portfolio_migration(;
    initial_ratings::Vector{Int},
    α_sys::Float64 = 0.30,
    D_m::Float64 = 4.75,
    c::Float64 = 1.0,
    lgd_μ::Float64 = 0.60, lgd_σ::Float64 = 0.25,
    N::Int = 500_000,
    seed::Int = 20260423)

    rng = MersenneTwister(seed)
    res = build_thresholds(SP_P)
    K, q = res.K, size(res.K, 1)
    I = length(initial_ratings)
    spread = [SP_SPREAD[s]/10_000 for s in SP_STATES]

    K_init = K[initial_ratings, :]   # (I, q)
    bp = beta_params(lgd_μ, lgd_σ^2)
    beta_dist = Beta(bp.α, bp.β)
    Z_std = Normal()

    L_def = zeros(N)
    L_mig = zeros(N)

    @inbounds for n in 1:N
        Z = randn(rng)
        ld = 0.0
        lm = 0.0
        for i in 1:I
            ε = randn(rng)
            ΔX = α_sys * Z + sqrt(1 - α_sys^2) * ε
            # novo rating: percorrer thresholds da linha inicial
            j = q
            while j ≥ 2 && ΔX > K_init[i, j]
                j -= 1
            end
            new_state = j
            if new_state == q
                # default: LGD estocástica
                γ_i = rand(rng, beta_dist)
                ld += c * γ_i
            else
                # migração (inclui caso new_state == initial_ratings[i], ΔS = 0)
                ΔS = spread[new_state] - spread[initial_ratings[i]]
                lm += D_m * ΔS * c
            end
        end
        L_def[n] = ld
        L_mig[n] = lm
    end

    return (L_def=L_def, L_mig=L_mig, L_total=L_def .+ L_mig)
end

if abspath(PROGRAM_FILE) == @__FILE__
    # Carteira canônica da série: 10 A + 30 BBB + 40 BB + 20 B
    idx(s) = findfirst(==(s), SP_STATES)
    ratings = vcat(fill(idx("A"), 10), fill(idx("BBB"), 30),
                   fill(idx("BB"), 40), fill(idx("B"), 20))

    res = simulate_portfolio_migration(initial_ratings=ratings, N=500_000)
    println("=== Credit migration, carteira I=100 (10A+30BBB+40BB+20B) ===")
    for (lab, L) in [("Default-only", res.L_def),
                     ("Migration-only", res.L_mig),
                     ("Total (D+M)", res.L_total)]
        q99 = quantile(L, 0.99); q999 = quantile(L, 0.999); q9997 = quantile(L, 0.9997)
        es99 = mean(L[L .>= q99])
        println(rpad(lab, 20), "  E[L]=", round(mean(L), digits=3),
                "  std=", round(std(L), digits=3),
                "  VaR99%=", round(q99, digits=2),
                "  VaR99.9%=", round(q999, digits=2),
                "  VaR99.97%=", round(q9997, digits=2),
                "  ES99%=", round(es99, digits=2))
    end
end
