"""
Simulacao de apoio para Parte 1 da serie Bolder cap. 2.
Gera os numeros que entrarao no artigo (Julia sera mostrado no texto final).
Objetivo: comparar independent-default model vs one-factor Gaussian threshold
para a mesma carteira.
"""

import numpy as np
from scipy.stats import norm

rng = np.random.default_rng(42)

I = 100                 # nr de obrigores
p = 0.01                # PD uniforme
c = 1.0                 # EAD unitario
gamma = 0.40            # LGD deterministico
N = 1_000_000           # nr de simulacoes
K = norm.ppf(p)         # threshold

def summarise(label, L):
    mean = L.mean()
    std  = L.std()
    q99  = np.quantile(L, 0.99)
    q999 = np.quantile(L, 0.999)
    q9997 = np.quantile(L, 0.9997)
    es99 = L[L >= q99].mean() if (L >= q99).any() else 0.0
    print(f"{label:25s}  mean={mean:.4f}  std={std:.4f}  "
          f"VaR99%={q99:.3f}  VaR99.9%={q999:.3f}  VaR99.97%={q9997:.3f}  "
          f"ES99%={es99:.3f}  max={L.max():.1f}")
    return dict(label=label, mean=mean, std=std, q99=q99, q999=q999, q9997=q9997, es99=es99, max=L.max())

# --- Modelo 1: independent-default (Bernoulli iid) ---
D_ind = rng.binomial(1, p, size=(N, I))
L_ind = gamma * c * D_ind.sum(axis=1)
r1 = summarise("Independent-default", L_ind)

# --- Modelo 2: one-factor Gaussian threshold, alpha = 0.3 ---
# Delta X_i = alpha * Z + sqrt(1-alpha^2) * eps_i,  default se X_i <= K
for alpha in [0.20, 0.30, 0.50]:
    Z = rng.standard_normal(size=N)
    eps = rng.standard_normal(size=(N, I))
    X = alpha * Z[:, None] + np.sqrt(1 - alpha**2) * eps
    D = (X <= K).astype(int)
    L = gamma * c * D.sum(axis=1)
    r = summarise(f"Threshold alpha={alpha}", L)

# --- Comparacao final focada em alpha=0.30 ---
print("\n--- Comparacao focada (alpha=0.30) ---")
alpha = 0.30
Z = rng.standard_normal(size=N)
eps = rng.standard_normal(size=(N, I))
X = alpha * Z[:, None] + np.sqrt(1 - alpha**2) * eps
D = (X <= K).astype(int)
L_thr = gamma * c * D.sum(axis=1)

print(f"\nModelo independent-default vs Threshold (alpha=0.30, rho=alpha^2=0.09)")
print(f"Medidas                     IndDef      Threshold   razao")
print(f"E[L]                        {L_ind.mean():.4f}      {L_thr.mean():.4f}      {L_thr.mean()/L_ind.mean():.2f}x")
print(f"Std[L]                      {L_ind.std():.4f}      {L_thr.std():.4f}      {L_thr.std()/L_ind.std():.2f}x")
print(f"VaR99%                      {np.quantile(L_ind, 0.99):.3f}      {np.quantile(L_thr, 0.99):.3f}      {np.quantile(L_thr, 0.99)/np.quantile(L_ind, 0.99):.2f}x")
print(f"VaR99.9%                    {np.quantile(L_ind, 0.999):.3f}      {np.quantile(L_thr, 0.999):.3f}      {np.quantile(L_thr, 0.999)/np.quantile(L_ind, 0.999):.2f}x")
print(f"VaR99.97%                   {np.quantile(L_ind, 0.9997):.3f}      {np.quantile(L_thr, 0.9997):.3f}      {np.quantile(L_thr, 0.9997)/np.quantile(L_ind, 0.9997):.2f}x")
print(f"ES99%                       {L_ind[L_ind >= np.quantile(L_ind, 0.99)].mean():.3f}      {L_thr[L_thr >= np.quantile(L_thr, 0.99)].mean():.3f}")
print(f"Pr[L > 5]                   {(L_ind>5).mean():.5f}     {(L_thr>5).mean():.5f}")
print(f"Pr[L > 10]                  {(L_ind>10).mean():.5f}     {(L_thr>10).mean():.5f}")
print(f"Max defaults observados     {(L_ind/gamma).max():.0f}          {(L_thr/gamma).max():.0f}")

# --- Diversificacao paradox: aumenta I ---
print("\n--- Paradoxo da diversificacao (independent-default, VaR99% / E[L]) ---")
for I_ in [50, 100, 500, 2000, 10_000]:
    D = rng.binomial(1, p, size=(N // 10, I_))
    L_ = gamma * c * D.sum(axis=1)
    print(f"I={I_:6d}   E[L]={L_.mean():.3f}  std/mean={L_.std()/L_.mean():.3f}  VaR99%/E[L]={np.quantile(L_, 0.99)/L_.mean():.2f}")

print("\n--- Paradoxo: threshold (alpha=0.30) nao desaparece com I ---")
for I_ in [50, 100, 500, 2000]:
    Z_ = rng.standard_normal(size=N // 10)
    eps_ = rng.standard_normal(size=(N // 10, I_))
    X_ = alpha * Z_[:, None] + np.sqrt(1 - alpha**2) * eps_
    D_ = (X_ <= K).astype(int)
    L_ = gamma * c * D_.sum(axis=1)
    print(f"I={I_:6d}   E[L]={L_.mean():.3f}  std/mean={L_.std()/L_.mean():.3f}  VaR99%/E[L]={np.quantile(L_, 0.99)/L_.mean():.2f}")
