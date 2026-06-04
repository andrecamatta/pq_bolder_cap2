#=
VaR e ES empíricos a partir de retornos reais de mercado, em Julia.
Carteira: ETF de ações amplo (SPY) + ETF de renda fixa agregada (AGG).
Dados: Yahoo Finance via YFinance.jl; janela máxima comum (AGG inicia em 2003).
Estimadores: var_es (VaR não-paramétrico + ES de Acerbi-Tasche), idêntico a RiskMeasures.jl.

Dependência extra desta parte: YFinance.
    using Pkg; Pkg.add("YFinance")
=#
using YFinance, Statistics, Dates, Printf, Distributions

# --- Estimador (idêntico a parte3/RiskMeasures.jl) ---
function var_es(L::AbstractVector{<:Real}, α::Real)
    v = quantile(L, 1 - α)
    tail = L[L .≥ v]
    return (var = v, es = mean(tail))
end

# --- Download de preços ajustados ---
function adjclose(sym)
    d = get_prices(sym; startdt = "2003-01-01", enddt = "2026-06-04", interval = "1d")
    return Date.(d["timestamp"]), Float64.(d["adjclose"])
end

ts_spy, px_spy = adjclose("SPY")
ts_agg, px_agg = adjclose("AGG")

# --- Alinhar pelas datas comuns ---
dspy = Dict(zip(ts_spy, px_spy))
dagg = Dict(zip(ts_agg, px_agg))
common = sort(collect(intersect(keys(dspy), keys(dagg))))
pspy = [dspy[d] for d in common]
pagg = [dagg[d] for d in common]

# --- Retornos simples e carteira 60/40 ---
w_eq, w_fi = 0.60, 0.40
rspy = diff(pspy) ./ pspy[1:end-1]
ragg = diff(pagg) ./ pagg[1:end-1]
rport = w_eq .* rspy .+ w_fi .* ragg

# Perdas em %: L = -retorno*100 (perda positiva = cauda direita)
L = Dict("SPY" => -rspy .* 100, "AGG" => -ragg .* 100, "Carteira 60/40" => -rport .* 100)
dates = common[2:end]

@printf("Janela: %s a %s  (%d pregões)\n", dates[1], dates[end], length(dates))
@printf("Carteira: %d%% SPY + %d%% AGG\n\n", round(Int, w_eq*100), round(Int, w_fi*100))

levels = [0.05, 0.025, 0.01, 0.001]
@printf("%-16s%9s%9s%9s%9s\n", "Ativo", "nível", "VaR%", "ES%", "ES/VaR")
for name in ["SPY", "AGG", "Carteira 60/40"]
    x = L[name]
    for a in levels
        r = var_es(x, a)
        @printf("%-16s%8.2f%%%9.3f%9.3f%9.3f\n", name, (1-a)*100, r.var, r.es, r.es/r.var)
    end
    println()
end

println("=== Subaditividade do ES (carteira 60/40) ===")
for a in [0.05, 0.025, 0.01]
    es_p = var_es(L["Carteira 60/40"], a).es
    es_w = w_eq * var_es(L["SPY"], a).es + w_fi * var_es(L["AGG"], a).es
    @printf("nível %.1f%%: ES_carteira=%.3f  soma_ponderada=%.3f  benefício=%.1f%%\n",
            (1-a)*100, es_p, es_w, (1 - es_p/es_w)*100)
end

println("\n=== Cauda empírica vs gaussiana (SPY, nível 97,5%) ===")
x = L["SPY"]
μ, σ = mean(x), std(x)
es_emp = var_es(x, 0.025).es
es_gauss = μ + σ * pdf(Normal(), quantile(Normal(), 0.975)) / 0.025
@printf("ES 97,5%% empírico = %.3f%%   gaussiano = %.3f%%   subestimação = %.1f%%\n",
        es_emp, es_gauss, (es_emp/es_gauss - 1)*100)
