"""
Estimadores de contribuição marginal de Euler para VaR e ES.
    VaR-contribution: E[Xᵢ | L = VaR_α(L)], via ε-vizinhança (Hallerbach, 2002)
    ES-contribution:  E[Xᵢ | L ≥ VaR_α(L)]
Plus: VaR-matched ES de Bluhm, Overbeck e Wagner (2010).
"""

using Statistics

"""
    varc_contrib(X_mat, L, α; ε_frac=0.05)

X_mat[n, i] é a perda do obrigor i na iteração n.
L[n] é a perda agregada da carteira na iteração n.
α é a massa na cauda direita (α=0.01 equivale a VaR 99%).
Devolve vetor de contribuições (uma por obrigor), o VaR, e o tamanho da
amostra efetiva (nº de cenários dentro da ε-vizinhança).
"""
function varc_contrib(X_mat::Matrix{Float64}, L::Vector{Float64}, α::Float64;
                     ε_frac::Float64 = 0.05)
    v = quantile(L, 1 - α)
    mask = abs.(L .- v) .≤ ε_frac * v
    n_hit = sum(mask)
    n_hit == 0 && return (fill(NaN, size(X_mat, 2)), v, 0)
    return (vec(mean(X_mat[mask, :], dims=1)), v, n_hit)
end

"""
    esc_contrib(X_mat, L, α)

Contribuições de Euler para ES_α. Devolve vetor, ES e tamanho amostral.
"""
function esc_contrib(X_mat::Matrix{Float64}, L::Vector{Float64}, α::Float64)
    v = quantile(L, 1 - α)
    mask = L .≥ v
    n_hit = sum(mask)
    return (vec(mean(X_mat[mask, :], dims=1)), mean(L[mask]), n_hit)
end

"""
    find_matched_alpha(L, v_target, α_VaR)

Encontra α* tal que ES_{α*}(L) ≈ v_target (onde v_target = VaR_α(L)).
Busca binária monotônica em (α_VaR, 0.5).
"""
function find_matched_alpha(L::Vector{Float64}, v_target::Float64, α_VaR::Float64)
    lo, hi = α_VaR, 0.5
    for _ in 1:60
        mid = (lo + hi) / 2
        tail = L[L .≥ quantile(L, 1 - mid)]
        es_mid = isempty(tail) ? 0.0 : mean(tail)
        if es_mid > v_target
            lo = mid
        else
            hi = mid
        end
    end
    return (lo + hi) / 2
end

if abspath(PROGRAM_FILE) == @__FILE__
    # Demo: usa a carteira da Parte 4
    include(joinpath(@__DIR__, "..", "parte4", "SimulateMigration.jl"))
    idx(s) = findfirst(==(s), SP_STATES)
    ratings = vcat(fill(idx("A"), 10), fill(idx("BBB"), 30),
                   fill(idx("BB"), 40), fill(idx("B"), 20))

    # Rodar simulação; construir X_mat (perda por obrigor) e L (agregado)
    N = 100_000
    rng = MersenneTwister(1001)
    K = build_thresholds(SP_P).K
    I = length(ratings)
    α_sys = 0.30
    γ = 0.40
    X_mat = zeros(N, I); L = zeros(N)
    for n in 1:N
        Z = randn(rng)
        for i in 1:I
            ε = randn(rng)
            ΔX = α_sys * Z + sqrt(1 - α_sys^2) * ε
            j = size(K, 1)
            while j ≥ 2 && ΔX > K[ratings[i], j]; j -= 1; end
            X_mat[n, i] = (j == size(K, 1)) ? γ : 0.0
        end
        L[n] = sum(X_mat[n, :])
    end

    # Contribuições a 99%
    vc, v, nv = varc_contrib(X_mat, L, 0.01)
    ec, es, ne = esc_contrib(X_mat, L, 0.01)
    println("VaR 99%      = ", round(v, digits=3), " (n=", nv, " cenários na ε-vizinhança)")
    println("ES 99%       = ", round(es, digits=3), " (n=", ne, " cenários acima do VaR)")
    println("Soma contribs VaR = ", round(sum(vc), digits=3))
    println("Soma contribs ES  = ", round(sum(ec), digits=3))

    # VaR-matched ES
    α_star = find_matched_alpha(L, v, 0.01)
    println("VaR-matched α*   = ", round(α_star, digits=5),
            " (nível ", round(100*(1 - α_star), digits=2), "%)")
end
