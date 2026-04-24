"""
Simulacao de apoio para Parte 3 (VaR vs ES).

Experimento 1: Contra-exemplo de subaditividade do VaR — dois bonds
independentes com PD=4%, recovery=30%, nivel 95%.
VaR individual = 0; VaR da carteira = 35%; violacao da subaditividade.

Experimento 2: Mesmo experimento com nivel 97.5% e ES — mostra que ES e
coerente (subaditivo).

Experimento 3: Cauda t vs Gauss — sensibilidade do ES em relacao a escolha
de copula (reutiliza parametros da Parte 2).
"""
import os
import numpy as np
from scipy.stats import norm, t
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(20260423)

def VaR(L, alpha):
    """VaR com convencao de cauda a direita: inf{x : P(L<=x) >= 1-alpha}."""
    return np.quantile(L, 1 - alpha)

def ES(L, alpha):
    """ES de Acerbi-Tasche; media das perdas acima do VaR."""
    v = VaR(L, alpha)
    return L[L >= v].mean()

# =========================================================
# Experimento 1: contra-exemplo de subaditividade do VaR
# =========================================================
print("=== Experimento 1: contra-exemplo de subaditividade do VaR ===\n")
N = 10_000_000
pd = 0.04
lgd = 0.70
n1 = 1.0  # notional obrigor 1
n2 = 1.0  # notional obrigor 2

D1 = rng.binomial(1, pd, size=N)
D2 = rng.binomial(1, pd, size=N)

L1 = lgd * n1 * D1                       # perda obrigor 1 (unidades de notional)
L2 = lgd * n2 * D2                       # perda obrigor 2
L_port = L1 + L2                          # carteira agregada

for alpha in [0.05, 0.025, 0.01]:
    v1 = VaR(L1, alpha)
    v2 = VaR(L2, alpha)
    vp = VaR(L_port, alpha)
    print(f"alpha={alpha:.3f}  VaR(L1)={v1:.3f}  VaR(L2)={v2:.3f}  "
          f"VaR(L1)+VaR(L2)={v1+v2:.3f}  VaR(L1+L2)={vp:.3f}  "
          f"{'VIOLA subaditividade!' if vp > v1+v2 else 'OK'}")

print("\nMesmo experimento com ES:")
for alpha in [0.05, 0.025, 0.01]:
    e1 = ES(L1, alpha)
    e2 = ES(L2, alpha)
    ep = ES(L_port, alpha)
    print(f"alpha={alpha:.3f}  ES(L1)={e1:.3f}  ES(L2)={e2:.3f}  "
          f"ES(L1)+ES(L2)={e1+e2:.3f}  ES(L1+L2)={ep:.3f}  "
          f"{'VIOLA subaditividade!' if ep > e1+e2 else 'coerente (ES(L1+L2) <= soma)'}")

# Distribuicao da carteira L_port em tabela
print(f"\nP(L_port = 0) = {(L_port==0).mean():.4f}")
print(f"P(L_port = 0.35 = um default) = {(np.abs(L_port - 0.35) < 1e-6).mean():.4f}")
print(f"P(L_port = 0.70 = dois defaults) = {(np.abs(L_port - 0.70) < 1e-6).mean():.4f}")
print(f"Entao VaR_95%(L_port) = 0.35 porque P(L_port >= 0.35) = {(L_port >= 0.35).mean():.4f} > 0.05")

# =========================================================
# Experimento 2: VaR vs ES sob carteira da Parte 2 (Gauss vs t)
# (Reutiliza parametros: I=100, PD=1%, LGD=40%, alpha=0.30, nu=10)
# =========================================================
print("\n=== Experimento 2: VaR vs ES em carteira de credito (I=100) ===\n")
I, p_pd, gamma, alpha_sys, nu = 100, 0.01, 0.40, 0.30, 10
N2 = 1_000_000
K_g = norm.ppf(p_pd)
K_t = t.ppf(p_pd, df=nu)

Z   = rng.standard_normal(N2)
eps = rng.standard_normal((N2, I))

# Gauss
X_g = alpha_sys * Z[:, None] + np.sqrt(1 - alpha_sys**2) * eps
L_g = gamma * (X_g <= K_g).astype(int).sum(axis=1)

# t(10)
W = rng.chisquare(df=nu, size=N2)
X_t = np.sqrt(nu/W)[:, None] * X_g
L_t = gamma * (X_t <= K_t).astype(int).sum(axis=1)

print(f"{'Metrica':<20} {'Gauss':>10} {'t(10)':>10}  ratio")
for alpha in [0.05, 0.025, 0.01, 0.001, 0.0003]:
    vg = VaR(L_g, alpha)
    eg = ES(L_g, alpha)
    vt = VaR(L_t, alpha)
    et = ES(L_t, alpha)
    print(f"alpha={alpha:.4f}: VaR g={vg:.2f}  t={vt:.2f} ({vt/max(vg,0.01):.2f}x)  |  ES g={eg:.2f}  t={et:.2f} ({et/max(eg,0.01):.2f}x)")

# Razao ES/VaR em cada modelo, mostra que ES sempre > VaR
print("\nRazao ES/VaR (sempre > 1, coerencia do ES):")
for alpha in [0.05, 0.025, 0.01, 0.001]:
    print(f"alpha={alpha:.4f}  Gauss: ES/VaR={ES(L_g,alpha)/VaR(L_g,alpha):.3f}  "
          f"t(10): ES/VaR={ES(L_t,alpha)/VaR(L_t,alpha):.3f}")

# =========================================================
# Experimento 3: calibracao ES 97.5% ~ VaR 99% em Normal
# =========================================================
print("\n=== Experimento 3: calibracao FRTB (ES 97.5% vs VaR 99% em N(0,1)) ===")
# Para L ~ N(0,1), VaR_a(L) = -Phi^-1(alpha); ES_a(L) = phi(Phi^-1(1-alpha))/alpha
a99 = 0.01
a975 = 0.025
var99 = norm.ppf(1-a99)
es975 = norm.pdf(norm.ppf(a975)) / a975
print(f"VaR 99%  (N(0,1)) = {var99:.4f}  (2.326)")
print(f"ES 97.5% (N(0,1)) = {es975:.4f}  (2.338)")
print(f"Diferenca = {abs(var99-es975):.4f} ~ 0.5%")

# Para t(10) a diferenca e bem maior
from scipy.stats import t as tdist
# VaR_99 de t(nu): quantile inferior (perda positiva)
nu_ = 10
var99_t = tdist.ppf(1-a99, df=nu_)
# ES pode ser computado analiticamente:
# ES_alpha(t_nu) = (nu + q^2)/(nu-1) * f_t(q)/alpha
# onde q = t_inv(alpha) (quantile da cauda inferior) — ajustar sinais
q_low = tdist.ppf(a975, df=nu_)
f_q = tdist.pdf(q_low, df=nu_)
es975_t = (nu_ + q_low**2) / ((nu_ - 1) * a975) * f_q
print(f"VaR 99%  (t(10)) = {var99_t:.4f}")
print(f"ES 97.5% (t(10)) = {es975_t:.4f}")
print(f"ES 97.5% > VaR 99% em t(10): {(es975_t > var99_t)} (fator {es975_t/var99_t:.2f}x)")

# Salvar dados para figuras
np.savez(os.path.join(HERE, 'data_parte3.npz'),
         L_port=L_port[:100_000],
         L_g_sample=L_g[:200_000],
         L_t_sample=L_t[:200_000])
print("\nSaved data_parte3.npz")
