#=
VaR e ES de uma carteira de crédito realista, em Julia.

Carteira estilizada calibrada a parâmetros de mercado:
- 100 tomadores corporativos heterogêneos, PDs por rating (médias S&P de 1 ano);
- exposições concentradas (lognormal), poucos nomes grandes e muitos pequenos;
- LGD estocástica Beta (média 45%);
- correlação de ativos no padrão Basileia IRB, ρ(PD), um fator sistêmico;
- dependência por cópula gaussiana vs. t de Student (tail dependence), ν=10.

Estimadores: var_es (VaR não-paramétrico + ES de Acerbi-Tasche), idêntico a RiskMeasures.jl.
=#
using Random, Distributions, Statistics, Printf

function var_es(L::AbstractVector{<:Real}, α::Real)
    v = quantile(L, 1 - α)
    return (var = v, es = mean(L[L .≥ v]))
end

# Correlação de ativos Basileia IRB (corporate), função da PD.
basel_rho(pd) = 0.12 * (1 - exp(-50pd)) / (1 - exp(-50)) +
                0.24 * (1 - (1 - exp(-50pd)) / (1 - exp(-50)))

Random.seed!(42)
N      = 100
Nsim   = 1_000_000
ν      = 10

# Rating -> PD média de 1 ano (S&P, aproximada) e composição da carteira (IG-tilted)
ratings = ["AAA","AA","A","BBB","BB","B","CCC"]
pd_map  = Dict("AAA"=>0.0001,"AA"=>0.0002,"A"=>0.0006,"BBB"=>0.0017,
               "BB"=>0.0065,"B"=>0.0320,"CCC"=>0.2600)
count_map = Dict("AAA"=>1,"AA"=>5,"A"=>19,"BBB"=>40,"BB"=>20,"B"=>12,"CCC"=>3)

rating_vec = reduce(vcat, [fill(r, count_map[r]) for r in ratings])
PD = [pd_map[r] for r in rating_vec]
ρ  = basel_rho.(PD)

# Exposições concentradas (lognormal), normalizadas
w   = rand(LogNormal(0.0, 1.0), N)
tot = sum(w)

# LGD estocástica Beta com média 0,45
lgd_a, lgd_b = 1.35, 1.65   # média 0,45, desvio ~0,25

# Fatores comuns
M    = randn(Nsim)                 # fator sistêmico
Wch  = rand(Chisq(ν), Nsim)        # mistura qui-quadrado (cópula t)
mult = sqrt.(ν ./ Wch)

c_g = quantile.(Normal(), PD)      # limiares marginais gaussianos
c_t = quantile.(TDist(ν), PD)      # limiares marginais t

Lg = zeros(Nsim); Lt = zeros(Nsim)
for i in 1:N
    εi   = randn(Nsim)
    Xi   = sqrt(ρ[i]) .* M .+ sqrt(1 - ρ[i]) .* εi
    lgdi = rand(Beta(lgd_a, lgd_b), Nsim)
    Lg .+= w[i] .* lgdi .* (Xi .≤ c_g[i])
    Lt .+= w[i] .* lgdi .* (mult .* Xi .≤ c_t[i])
end
Lg .= Lg ./ tot .* 100             # perda em % da exposição total
Lt .= Lt ./ tot .* 100

# Concentração (índice de Herfindahl das exposições) e perda esperada
hhi = sum((w ./ tot).^2)
EL  = sum(w .* PD) / tot * 0.45 * 100
@printf("Carteira: %d tomadores, HHI=%.4f (≈ %.0f nomes efetivos), perda esperada=%.3f%%\n\n",
        N, hhi, 1/hhi, EL)

levels = [0.05, 0.025, 0.01, 0.001]
@printf("%-10s%9s%9s%9s%9s%9s%9s\n", "Nível", "VaR_G", "ES_G", "VaR_t", "ES_t", "ESt/VaRt", "ESt/ESg")
for a in levels
    g = var_es(Lg, a); t = var_es(Lt, a)
    @printf("%-10s%9.3f%9.3f%9.3f%9.3f%9.3f%9.3f\n",
            string(round((1-a)*100, digits=2))*"%", g.var, g.es, t.var, t.es, t.es/t.var, t.es/g.es)
end

println("\n=== Subaditividade do ES (cópula t, nível 99%) ===")
# Quebra a carteira em dois sub-livros e compara ES da soma vs soma dos ES
half = N ÷ 2
La = zeros(Nsim); Lb = zeros(Nsim)
Random.seed!(7)
for i in 1:N
    εi   = randn(Nsim)
    Xi   = sqrt(ρ[i]) .* M .+ sqrt(1 - ρ[i]) .* εi
    lgdi = rand(Beta(lgd_a, lgd_b), Nsim)
    d    = (mult .* Xi .≤ c_t[i])
    if i ≤ half
        La .+= w[i] .* lgdi .* d
    else
        Lb .+= w[i] .* lgdi .* d
    end
end
La .= La ./ tot .* 100; Lb .= Lb ./ tot .* 100
es_a = var_es(La, 0.01).es; es_b = var_es(Lb, 0.01).es
es_ab = var_es(La .+ Lb, 0.01).es
@printf("ES(A+B)=%.3f  ES(A)+ES(B)=%.3f  benefício=%.1f%%\n", es_ab, es_a+es_b, (1 - es_ab/(es_a+es_b))*100)

# Exportar amostras para figuras
open(joinpath(@__DIR__, "credit_losses.csv"), "w") do io
    println(io, "Lg,Lt")
    for k in 1:200_000
        @printf(io, "%.6f,%.6f\n", Lg[k], Lt[k])
    end
end
println("\nSaved credit_losses.csv")
