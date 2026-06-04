# pq_bolder_cap2

Código Julia da série **Pílulas de Quant** baseada no capítulo 2 de
David Jamieson Bolder, *Modelling Economic Capital: Practical Credit-Risk Methodologies,
Applications, and Implementation Details* (Springer, 2022).

Cada pasta `parteN/` contém os scripts Julia do artigo correspondente. Todos são
auto-contidos e podem ser executados diretamente (`julia parte1/IndependentDefault.jl`).

## Partes

| Parte | Artigo | Tema |
|-------|--------|------|
| 1 | De Bernoulli a Merton | Modelo de default independente, mixture vs threshold, decomposição sistêmico + idiossincrático |
| 2 | A cópula que quebrou Wall Street | Tail dependence, cópula t via *normal-variance mixture* |
| 3 | VaR ou Expected Shortfall? | Axiomas de coerência, contra-exemplo de subaditividade, calibração FRTB, VaR/ES empírico de ETFs reais (SPY + AGG) |
| 4 | Credit migration | Matriz de transição S&P, thresholds multi-estado, spread duration, LGD Beta |
| 5 | Euler e risk attribution | Teorema de Euler, contribuições via expectativa condicional, VaR-matched ES |

Os artigos estão publicados em [pilulasdequant.substack.com](https://pilulasdequant.substack.com).

## Requisitos

- Julia 1.10 ou superior (testado em 1.12.4).
- Pacotes: `Distributions`, `StatsBase`. `Random`, `Statistics` e `LinearAlgebra` são stdlib.
- `parte3/etf_var_es.jl` baixa dados de mercado e requer `YFinance`.

Para instalar os pacotes:

```julia
using Pkg
Pkg.add(["Distributions", "StatsBase", "YFinance"])
```

## Como rodar

Cada arquivo tem um bloco `if abspath(PROGRAM_FILE) == @__FILE__` que imprime os
resultados principais. Basta executar:

```bash
julia parte1/IndependentDefault.jl
julia parte1/OneFactorThreshold.jl
julia parte2/TCopulaThreshold.jl
julia parte2/JointDefaultExperiment.jl
julia parte3/RiskMeasures.jl
julia parte3/etf_var_es.jl
julia parte4/MigrationThresholds.jl
julia parte4/SimulateMigration.jl
julia parte5/RiskContributions.jl
```

Os scripts em `parte4/SimulateMigration.jl` dependem do `MigrationThresholds.jl` da
mesma pasta (via `include`), que define a matriz de transição S&P canônica.

Seeds fixos em todas as simulações garantem reprodutibilidade entre execuções.

## Parâmetros canônicos da série

Mantidos entre os artigos para comparabilidade direta:

- I = 100 obrigores
- PD = 1% (partes 1, 2, 3) ou distribuição heterogênea por rating (parte 4)
- LGD = 40% determinístico (partes 1, 2, 3) ou Beta(α=1,70, β=1,14) com média 60% (parte 4)
- α<sub>sistêmico</sub> = 0,30, portanto ρ<sub>ativos</sub> = α² = 0,09
- N = 500 mil a 1 milhão de iterações de Monte Carlo
- Seed = 42 ou 20260423 (dependendo do experimento)

## Licença

MIT. Veja `LICENSE`.

## Contato

Dúvidas ou correções via issues no GitHub ou em pilulasdequant.substack.com.
