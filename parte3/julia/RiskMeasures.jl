using Statistics, StatsBase

# VaR e ES não-paramétricos a partir de amostra de perdas.
# Convenção: L > 0 é perda; α é a massa na cauda (ex.: 0.01 para 99%).
function var_es(L::AbstractVector, α)
    v = quantile(L, 1 - α)
    tail = L[L .≥ v]
    e = mean(tail)
    return (var=v, es=e)
end

# Estimadores com bandas de bootstrap
function var_es_bootstrap(L::AbstractVector, α; B=1_000, rng=Random.default_rng())
    vs, es = Float64[], Float64[]
    n = length(L)
    for _ in 1:B
        Lb = sample(rng, L, n; replace=true)
        r = var_es(Lb, α)
        push!(vs, r.var); push!(es, r.es)
    end
    return (var=mean(vs), var_ci=quantile(vs, [0.025, 0.975]),
            es=mean(es),  es_ci =quantile(es, [0.025, 0.975]))
end

# Contra-exemplo de Artzner et al. (1999): dois bônus iid,
# PD=4%, LGD=70%, nível 95%. Demonstra violação de subaditividade do VaR.
function artzner_counterexample(; p=0.04, lgd=0.70, N=10_000_000, seed=42)
    rng = MersenneTwister(seed)
    D1 = rand(rng, N) .< p
    D2 = rand(rng, N) .< p
    L1 = lgd .* D1
    L2 = lgd .* D2
    Lp = L1 .+ L2

    α = 0.05
    println("VaR 95%:")
    println("  obrigor 1 = ", quantile(L1, 1 - α))
    println("  obrigor 2 = ", quantile(L2, 1 - α))
    println("  carteira = ", quantile(Lp, 1 - α))
    println("  soma individual = ", quantile(L1, 1 - α) + quantile(L2, 1 - α))
end
