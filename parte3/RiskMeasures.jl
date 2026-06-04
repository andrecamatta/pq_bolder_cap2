"""
Estimadores não-paramétricos de VaR e ES + contra-exemplo de Artzner et al. (1999).

Convenção: L > 0 é perda; α é a massa na cauda (ex.: 0.01 para VaR 99%).
"""

using Statistics, StatsBase, Random, Distributions

"""
    var_es(L, α)

Estima VaR_α e ES_α a partir da amostra de perdas L.
- VaR_α = inf{x : P(L ≤ x) ≥ 1-α}
- ES_α ≈ média de L condicional a L ≥ VaR_α
"""
function var_es(L::AbstractVector{<:Real}, α::Real)
    v = quantile(L, 1 - α)
    tail = L[L .≥ v]
    e = mean(tail)
    return (var=v, es=e)
end

"""
    var_es_bootstrap(L, α; B=1000, rng=Random.default_rng())

Bandas de confiança bootstrap para VaR e ES.
"""
function var_es_bootstrap(L::AbstractVector{<:Real}, α; B=1_000,
                         rng=Random.default_rng())
    vs = zeros(B); es = zeros(B)
    n = length(L)
    for b in 1:B
        Lb = sample(rng, L, n; replace=true)
        r = var_es(Lb, α)
        vs[b] = r.var; es[b] = r.es
    end
    return (var=mean(vs), var_ci=quantile(vs, [0.025, 0.975]),
            es=mean(es),  es_ci =quantile(es, [0.025, 0.975]))
end

"""
    artzner_counterexample(; p=0.04, lgd=0.70, N=10_000_000, seed=42)

Contra-exemplo clássico de violação de subaditividade do VaR:
dois bônus zero-cupom iid com PD=4% e LGD=70%, nível α=95%.
VaR individual = 0; VaR da carteira = 0,70. Soma das contribuições = 0.
"""
function artzner_counterexample(; p=0.04, lgd=0.70, N=10_000_000, seed=42)
    rng = MersenneTwister(seed)
    D1 = rand(rng, N) .< p
    D2 = rand(rng, N) .< p
    L1 = lgd .* D1
    L2 = lgd .* D2
    Lp = L1 .+ L2

    α = 0.05
    v1 = quantile(L1, 1 - α)
    v2 = quantile(L2, 1 - α)
    vp = quantile(Lp, 1 - α)

    println("Contra-exemplo Artzner et al. (1999)")
    println("  2 bônus iid, PD=$p, LGD=$lgd, α=$α, N=$N")
    println("  VaR 95% emissor 1 = ", round(v1, digits=3))
    println("  VaR 95% emissor 2 = ", round(v2, digits=3))
    println("  Soma              = ", round(v1 + v2, digits=3))
    println("  VaR 95% carteira  = ", round(vp, digits=3))
    println("  Subaditividade violada? ", vp > v1 + v2)
    return (v1=v1, v2=v2, vp=vp)
end

if abspath(PROGRAM_FILE) == @__FILE__
    artzner_counterexample()
end
