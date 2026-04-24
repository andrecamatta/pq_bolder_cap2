# pq_bolder_cap2

Código complementar aos artigos da série **Pílulas de Quant** baseada no capítulo 2 de
David Jamieson Bolder, *Modelling Economic Capital: Practical Credit-Risk Methodologies,
Applications, and Implementation Details* (Springer, 2022).

Cada pasta `parteN/` contém o material de um artigo. Dentro de cada uma:

- `parteN/julia/` — implementação Julia dos blocos mostrados no artigo (didática, auto-contida)
- `parteN/python/` — scripts Python usados para gerar os números reais de referência
  (simulações vetorizadas sobre 500 mil a 1 milhão de iterações, leitura rápida com `numpy`/`scipy`)

## Partes

| Parte | Artigo | Tema |
|-------|--------|------|
| 1 | De Bernoulli a Merton | Modelo de default independente, mixture vs threshold, decomposição sistêmico + idiossincrático |
| 2 | A cópula que quebrou Wall Street | Tail dependence, cópula t via *normal-variance mixture* |
| 3 | VaR ou Expected Shortfall? | Axiomas de coerência, contra-exemplo de subaditividade, calibração FRTB |
| 4 | Credit migration | Matriz de transição S&P, thresholds multi-estado, spread duration, LGD Beta |
| 5 | Euler e risk attribution | Teorema de Euler, contribuições via expectativa condicional, VaR-matched ES |

Os artigos estão publicados em [pilulasdequant.substack.com](https://pilulasdequant.substack.com).

## Como reproduzir os números

Python (dependências mínimas: `numpy`, `scipy`, `matplotlib`):

```bash
cd parte1/python
python sim_parte1.py
```

Julia (Julia 1.10+, pacotes `Distributions`, `Random`, `Statistics`, `StatsBase`, `LinearAlgebra`):

```bash
cd parte1/julia
julia --project=. -e 'using Pkg; Pkg.instantiate(); include("run.jl")'
```

Seeds fixos em todos os scripts garantem reprodutibilidade entre execuções.

## Parâmetros canônicos da série

A carteira de referência usada nas Partes 2, 3 e 4 tem os seguintes parâmetros, mantidos
entre os artigos para comparabilidade direta:

- I = 100 obrigores
- PD = 1% (Partes 1, 2, 3) ou distribuição heterogênea por rating (Parte 4)
- LGD = 40% determinístico (Partes 1, 2, 3) ou Beta(α=1,70, β=1,14) com média 60% (Parte 4)
- α<sub>sistêmico</sub> = 0,30 (ρ<sub>asset</sub> = α² = 0,09)
- N = 500 mil a 1 milhão de iterações de Monte Carlo
- Seed = 20260423

## Licença

MIT. Veja `LICENSE`.

## Contato

Dúvidas ou correções: issues no próprio GitHub ou pilulasdequant.substack.com.
