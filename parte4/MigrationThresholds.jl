"""
Matriz cumulativa G e thresholds K = Φ⁻¹(G) para credit migration.
Usa a matriz de transição S&P 1981-1996 canônica do CreditMetrics Technical Document (1997).
"""

using Distributions, Random, Statistics

const SP_STATES = ["AAA", "AA", "A", "BBB", "BB", "B", "CCC", "D"]

const SP_P = [
    0.8846  0.0805  0.0072  0.0006  0.0011  0.0000  0.0000  0.0000;
    0.0063  0.8827  0.0747  0.0056  0.0005  0.0013  0.0002  0.0000;
    0.0008  0.0232  0.8764  0.0502  0.0065  0.0022  0.0001  0.0005;
    0.0003  0.0029  0.0554  0.8249  0.0468  0.0102  0.0011  0.0017;
    0.0002  0.0011  0.0058  0.0701  0.7383  0.0764  0.0089  0.0098;
    0.0000  0.0009  0.0021  0.0039  0.0598  0.7276  0.0342  0.0492;
    0.0017  0.0000  0.0034  0.0102  0.0220  0.0964  0.5313  0.1929;
    0.0000  0.0000  0.0000  0.0000  0.0000  0.0000  0.0000  1.0000
]

"""
    build_thresholds(P; ε=1e-6)

Dada P matriz de transição q×q (linhas somam 1; estados ordenados do melhor
para o pior), devolve:
- G[i,j] = Σ_{w=j}^q P[i,w], matriz cumulativa da direita para esquerda.
- K[i,j] = Φ⁻¹(G[i,j]), thresholds gaussianos.
"""
function build_thresholds(P::AbstractMatrix; ε=1e-6)
    # Normalizar caso P não some 1 exatamente
    P = P ./ sum(P, dims=2)
    q = size(P, 1)
    G = zeros(Float64, q, q)
    for i in 1:q, j in 1:q
        G[i, j] = sum(P[i, j:q])
    end
    G = clamp.(G, ε, 1 - ε)
    K = quantile.(Normal(), G)
    return (G=G, K=K)
end

if abspath(PROGRAM_FILE) == @__FILE__
    res = build_thresholds(SP_P)
    println("=== Matriz de thresholds K = Φ⁻¹(G), estados S&P ===")
    print(rpad("", 6))
    for s in SP_STATES
        print(rpad("K($s)", 9))
    end
    println()
    for i in 1:size(res.K, 1)
        print(rpad(SP_STATES[i], 6))
        for j in 1:size(res.K, 2)
            k = res.K[i, j]
            str = abs(k) > 4.5 ? (k > 0 ? "  +∞   " : "  −∞   ") : string(round(k, digits=2))
            print(rpad(str, 9))
        end
        println()
    end
end
