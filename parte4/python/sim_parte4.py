"""
Simulacao de apoio P4: credit migration — versao vetorizada.
"""
import os
import numpy as np
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(20260423)

STATES = ['AAA', 'AA', 'A', 'BBB', 'BB', 'B', 'CCC', 'D']
q = len(STATES)

P_pct = np.array([
    [88.46,  8.05,  0.72,  0.06,  0.11,  0.00,  0.00,  0.00],
    [ 0.63, 88.27,  7.47,  0.56,  0.05,  0.13,  0.02,  0.00],
    [ 0.08,  2.32, 87.64,  5.02,  0.65,  0.22,  0.01,  0.05],
    [ 0.03,  0.29,  5.54, 82.49,  4.68,  1.02,  0.11,  0.17],
    [ 0.02,  0.11,  0.58,  7.01, 73.83,  7.64,  0.89,  0.98],
    [ 0.00,  0.09,  0.21,  0.39,  5.98, 72.76,  3.42,  4.92],
    [ 0.17,  0.00,  0.34,  1.02,  2.20,  9.64, 53.13, 19.29],
    [ 0.00,  0.00,  0.00,  0.00,  0.00,  0.00,  0.00,100.00],
])
P = P_pct / 100.0
P = P / P.sum(axis=1, keepdims=True)

# G cumulativo: G[i, j] = sum_{w=j}^{q-1} P[i, w]  (soma dos estados piores ou iguais a j)
G = np.cumsum(P[:, ::-1], axis=1)[:, ::-1]

K = norm.ppf(np.clip(G, 1e-6, 1 - 1e-6))

print("=== Matriz P (primeiras 4 linhas, %) ===")
for i, s in enumerate(STATES):
    row = " ".join(f"{p*100:6.2f}" for p in P[i])
    print(f"  {s:4s}: {row}")

print("\n=== Matriz cumulativa G (%) ===")
for i, s in enumerate(STATES):
    row = " ".join(f"{g*100:7.3f}" for g in G[i])
    print(f"  {s:4s}: {row}")

print("\n=== Matriz de thresholds K = Phi^-1(G) ===")
for i, s in enumerate(STATES):
    row = " ".join(f"{k:7.3f}" for k in K[i])
    print(f"  {s:4s}: {row}")

# Verificacao
for i in range(q):
    vals = K[i][np.isfinite(K[i])]
    assert all(vals[j] >= vals[j+1] for j in range(len(vals)-1)), f"Row {i}"
print("\n[OK] Thresholds monotonicos")

# ===== Simulacao vetorizada =====
SPREAD_BPS = {'AAA':40, 'AA':55, 'A':78, 'BBB':111, 'BB':184, 'B':321, 'CCC':885, 'D':0}
SPREAD = np.array([SPREAD_BPS[s]/10000.0 for s in STATES])

N = 500_000
alpha_sys = 0.30
I = 100

initial_ratings = np.concatenate([
    np.full(10, STATES.index('A')),
    np.full(30, STATES.index('BBB')),
    np.full(40, STATES.index('BB')),
    np.full(20, STATES.index('B')),
])
assert len(initial_ratings) == I

c = np.ones(I)
D_m = np.full(I, 4.75)

lgd_mean = 0.60
lgd_var = 0.25**2
a_lgd = lgd_mean * (lgd_mean*(1-lgd_mean)/lgd_var - 1)
b_lgd = a_lgd * (1 - lgd_mean) / lgd_mean
print(f"\nLGD Beta: media={lgd_mean}, desvio=0.25 -> alpha={a_lgd:.3f}, beta={b_lgd:.3f}")

# Precalcular thresholds por obrigor: K_init[i] = K[initial_ratings[i]]
K_init = K[initial_ratings]  # shape (I, q)

# Sortear Z e eps em blocos para nao estourar RAM
BATCH = 50_000
n_batches = N // BATCH
L_def_list, L_mig_list = [], []

print(f"\n=== Simulando {N:,} iteracoes, I={I}, alpha={alpha_sys} ===")
for b in range(n_batches):
    Z = rng.standard_normal(BATCH)
    eps = rng.standard_normal((BATCH, I))
    X = alpha_sys * Z[:, None] + np.sqrt(1 - alpha_sys**2) * eps  # (BATCH, I)

    # Novo estado: new_state[n, i] = sum_j (X[n, i] <= K_init[i, j]) - 1 ...
    # Mais simples: count dos thresholds K_init[i, 1:] que X[n,i] <= K[j]
    # Cada threshold K_init[i, j] para j=1..q-1. Incluir K[q-1] = default threshold.
    # new_state indexado em 0..q-1. Ajuste:
    # K_init[:, 0] = +inf (por construcao). Entao:
    # Se X > K_init[i, 1] -> AAA (new_state=0)
    # Se K_init[i, 2] < X <= K_init[i, 1] -> AA (new_state=1)
    # ...
    # Se X <= K_init[i, q-1] -> D (new_state=q-1)
    # Formula: new_state = q - 1 - sum_j (X > K_init[i, j]) para j=1..q-1
    # Ou: new_state[n, i] = q-1 - sum(X[n,i] > K_init[i, 1:q])
    thresholds = K_init[:, 1:]  # (I, q-1)
    # X shape (BATCH, I), comparar contra thresholds[None, :, :]: (1, I, q-1) vs (BATCH, I, 1)
    comparisons = X[:, :, None] > thresholds[None, :, :]  # (BATCH, I, q-1) bool
    new_state = q - 1 - comparisons.sum(axis=2)  # (BATCH, I) int

    is_default = (new_state == q-1)  # (BATCH, I)

    # LGD so para defaults
    n_def = is_default.sum()
    lgd_sim = rng.beta(a_lgd, b_lgd, size=n_def) if n_def > 0 else np.array([])

    # Perdas
    L_def_batch = np.zeros(BATCH)
    L_mig_batch = np.zeros(BATCH)
    # Para cada BATCH, somar
    # default loss por batch
    lgd_full = np.zeros_like(is_default, dtype=float)
    lgd_full[is_default] = lgd_sim
    L_def_batch = (c[None, :] * lgd_full * is_default.astype(float)).sum(axis=1)

    # migration loss: dS = spread[new] - spread[old] apenas para nao-defaults
    dS = SPREAD[new_state] - SPREAD[initial_ratings][None, :]
    # Zerar os defaults (ja contabilizados em L_def)
    dS_nondef = np.where(is_default, 0.0, dS)
    L_mig_batch = (D_m[None, :] * dS_nondef * c[None, :]).sum(axis=1)

    L_def_list.append(L_def_batch)
    L_mig_list.append(L_mig_batch)
    if (b+1) % 2 == 0:
        print(f"  batch {b+1}/{n_batches} concluido")

L_def = np.concatenate(L_def_list)
L_mig = np.concatenate(L_mig_list)
L_total = L_def + L_mig

print("\n=== Resultados (unidades de exposicao unitaria, carteira total=100) ===")
for label, L in [('Default-only', L_def), ('Migration-only', L_mig), ('Total (D+M)', L_total)]:
    m = L.mean(); s = L.std()
    q95 = np.quantile(L, 0.95)
    q99 = np.quantile(L, 0.99); q999 = np.quantile(L, 0.999); q9997 = np.quantile(L, 0.9997)
    es99 = L[L >= q99].mean() if (L >= q99).any() else 0.0
    print(f"  {label:20s} mean={m:+.4f}  std={s:.4f}  q95={q95:.3f}  q99={q99:.3f}  q99.9={q999:.3f}  q99.97={q9997:.3f}  ES99={es99:.3f}")

# Decomposicao na cauda
q9997_tot = np.quantile(L_total, 0.9997)
tail_mask = L_total >= q9997_tot
if tail_mask.sum() > 0:
    print(f"\n=== Decomposicao na cauda 99.97% ({tail_mask.sum()} obs) ===")
    print(f"  L_default medio:   {L_def[tail_mask].mean():.3f}")
    print(f"  L_migration medio: {L_mig[tail_mask].mean():.3f}")
    print(f"  L_total medio:     {L_total[tail_mask].mean():.3f}")

# Razao Migration/Default na carteira (contribuicao media por componente)
print(f"\n=== Composicao do VaR total por componente ===")
for alpha in [0.99, 0.999, 0.9997]:
    qT = np.quantile(L_total, alpha)
    qD = np.quantile(L_def, alpha)
    qM = np.quantile(L_mig, alpha)
    pct_mig = qM / qT * 100 if qT > 0 else 0
    print(f"  alpha={alpha:.4f}: VaR_total={qT:.3f} = (def-only {qD:.3f}) + (mig-only {qM:.3f});  mig share ~{pct_mig:.1f}% do VaR total")

# Salvar
np.savez(os.path.join(HERE, 'data_parte4.npz'),
         P=P, G=G, K=K,
         L_def=L_def[:200_000], L_mig=L_mig[:200_000],
         initial_ratings=initial_ratings, STATES=np.array(STATES))
print("\nSaved data_parte4.npz")
