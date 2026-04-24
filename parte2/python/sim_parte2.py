"""
Simulacao de apoio para Parte 2: Gaussian vs t-copula.
Reproduz a Figura 2.2 de Bolder (2022): joint defaults sob ambas as copulas
usando os MESMOS draws aleatorios (Z, eps_i). A diferenca e so o escalonamento
por sqrt(nu/W), W ~ chi^2(nu), que inflaciona o choque conjunto e introduz
tail dependence.
"""
import os
import numpy as np
from scipy.stats import norm, t, chi2

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(20260423)

p = 0.01                   # PD de referencia
alpha = 0.30               # peso sistemico (asset corr rho = 0.09)
nu = 10                    # graus de liberdade t
N = 1_000_000

# ---------- Experimento 1: 2 obrigores, joint defaults ----------
print("=== Experimento 1: 2 obrigores, mesmos draws, Gauss vs t(nu=10) ===")
Z   = rng.standard_normal(N)                          # fator sistemico comum
eps = rng.standard_normal((N, 2))                     # choques idiossincraticos
W   = rng.chisquare(df=nu, size=N)                    # mixing chi^2

# Gaussian: X_i = alpha*Z + sqrt(1-alpha^2)*eps_i;  default se X_i <= Phi^-1(p)
X_g = alpha * Z[:, None] + np.sqrt(1 - alpha**2) * eps
K_g = norm.ppf(p)
D_g = (X_g <= K_g).astype(int)

# t-copula: X_i = sqrt(nu/W) * (Gaussian X);  default se <= F_t_nu^-1(p)
X_t = np.sqrt(nu / W)[:, None] * X_g
K_t = t.ppf(p, df=nu)
D_t = (X_t <= K_t).astype(int)

joint_g  = (D_g[:, 0] & D_g[:, 1]).sum()
single_g = D_g.sum()
joint_t  = (D_t[:, 0] & D_t[:, 1]).sum()
single_t = D_t.sum()

print(f"Gaussian:  marg defaults = {single_g:>6d}  ({single_g/(2*N)*100:.3f}%)  "
      f"joint = {joint_g}  (rate={joint_g/N:.6f})")
print(f"t(nu=10):  marg defaults = {single_t:>6d}  ({single_t/(2*N)*100:.3f}%)  "
      f"joint = {joint_t}  (rate={joint_t/N:.6f})")
print(f"Aumento em joint defaults (t / Gauss) = {joint_t/max(joint_g,1):.2f}x")

# Coeficiente teorico de tail dependence
rho_asset = alpha**2
lam_t = 2 * t.cdf(-np.sqrt((nu+1)*(1-rho_asset)/(1+rho_asset)), df=nu+1)
print(f"\nlambda_U teorico (t, nu={nu}, rho={rho_asset:.2f}) = {lam_t:.4f}")
print(f"lambda_U teorico (Gauss, rho={rho_asset:.2f})         = 0.0000")

# ---------- Experimento 2: carteira I=100, impacto em VaR ----------
print("\n=== Experimento 2: carteira I=100, impacto em VaR 99% / 99.9% / 99.97% ===")
I, gamma_ = 100, 0.40

Z   = rng.standard_normal(N)
eps = rng.standard_normal((N, I))
W   = rng.chisquare(df=nu, size=N)

X_g = alpha * Z[:, None] + np.sqrt(1 - alpha**2) * eps
L_g = gamma_ * (X_g <= K_g).astype(int).sum(axis=1)

X_t = np.sqrt(nu / W)[:, None] * X_g
L_t = gamma_ * (X_t <= K_t).astype(int).sum(axis=1)

def stats(lab, L):
    m = L.mean(); s = L.std()
    q99  = np.quantile(L, 0.99)
    q999 = np.quantile(L, 0.999)
    q9997 = np.quantile(L, 0.9997)
    es99 = L[L >= q99].mean()
    print(f"{lab:22s} E[L]={m:.3f}  std={s:.3f}  VaR99%={q99:.2f}  VaR99.9%={q999:.2f}  VaR99.97%={q9997:.2f}  ES99%={es99:.2f}  max={L.max():.1f}")
    return dict(lab=lab, m=m, s=s, q99=q99, q999=q999, q9997=q9997, es99=es99, max=L.max())

s_g = stats("Gaussian",     L_g)
s_t = stats("t-copula nu=10", L_t)

print(f"\nRazao t/Gauss:   VaR99% {s_t['q99']/s_g['q99']:.2f}x   "
      f"VaR99.9% {s_t['q999']/s_g['q999']:.2f}x   VaR99.97% {s_t['q9997']/s_g['q9997']:.2f}x   "
      f"ES99% {s_t['es99']/s_g['es99']:.2f}x")

# ---------- Experimento 3: sensibilidade ao nu ----------
print("\n=== Experimento 3: sensibilidade ao nu (mesma carteira I=100) ===")
for nu_ in [4, 6, 10, 20, 50]:
    K_ = t.ppf(p, df=nu_)
    Wv = rng.chisquare(df=nu_, size=N)
    Xv = np.sqrt(nu_ / Wv)[:, None] * X_g
    Lv = gamma_ * (Xv <= K_).astype(int).sum(axis=1)
    rho_a = alpha**2
    lam = 2 * t.cdf(-np.sqrt((nu_+1)*(1-rho_a)/(1+rho_a)), df=nu_+1)
    print(f"nu={nu_:3d}  lambda_U={lam*100:.2f}%  VaR99%={np.quantile(Lv,0.99):.2f}  "
          f"VaR99.9%={np.quantile(Lv,0.999):.2f}  VaR99.97%={np.quantile(Lv,0.9997):.2f}  max={Lv.max():.1f}")

# ---------- Exportar pontos para figura estilo Fig 2.2 ----------
print("\n=== Exportando dados para Fig 2.2 (experimento 1) ===")
# salvar apenas os pares (x1, x2) onde AMBOS sao default em cada modelo
pairs_g = X_g[D_g.sum(axis=1) == 2]   # ambos default sob Gauss
pairs_t = X_t[D_t.sum(axis=1) == 2]   # ambos default sob t
print(f"N pares joint-default Gauss: {len(pairs_g)}")
print(f"N pares joint-default t:     {len(pairs_t)}")

# Tambem: transformar para U via F_marginal para plot no quadrado unitario
U_g = norm.cdf(pairs_g)
U_t = t.cdf(pairs_t, df=nu)

np.savez(os.path.join(HERE, 'joint_defaults_data.npz'),
         pairs_g=pairs_g, pairs_t=pairs_t,
         U_g=U_g, U_t=U_t,
         joint_g=joint_g, joint_t=joint_t,
         single_g=single_g, single_t=single_t,
         L_g_sample=L_g[:100_000], L_t_sample=L_t[:100_000])
print("Saved joint_defaults_data.npz")
