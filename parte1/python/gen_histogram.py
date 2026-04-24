"""Gera histograma comparando perda sob os dois modelos."""
import os
import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))

rng = np.random.default_rng(42)
I, p, c, gamma, N = 100, 0.01, 1.0, 0.40, 1_000_000
K = norm.ppf(p)
alpha = 0.30

D_ind = rng.binomial(1, p, size=(N, I))
L_ind = gamma * c * D_ind.sum(axis=1)

Z = rng.standard_normal(size=N)
eps = rng.standard_normal(size=(N, I))
X = alpha * Z[:, None] + np.sqrt(1 - alpha**2) * eps
D_thr = (X <= K).astype(int)
L_thr = gamma * c * D_thr.sum(axis=1)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=160)
bins = np.arange(0, max(L_ind.max(), L_thr.max()) + 0.5, 0.40)

# linear scale
axes[0].hist(L_ind, bins=bins, alpha=0.55, label="Independent-default", color="#2b4bb5", edgecolor='white', linewidth=0.3)
axes[0].hist(L_thr, bins=bins, alpha=0.55, label=f"Threshold (α=0,30)", color="#ff6f5c", edgecolor='white', linewidth=0.3)
axes[0].set_xlabel("Perda L (unidades de exposição)")
axes[0].set_ylabel("Frequência")
axes[0].set_title("Distribuição de perdas — escala linear")
axes[0].set_xlim(0, 8)
axes[0].legend(frameon=False)
axes[0].spines['top'].set_visible(False); axes[0].spines['right'].set_visible(False)

# log-y scale to show tails
axes[1].hist(L_ind, bins=bins, alpha=0.55, label="Independent-default", color="#2b4bb5", edgecolor='white', linewidth=0.3)
axes[1].hist(L_thr, bins=bins, alpha=0.55, label=f"Threshold (α=0,30)", color="#ff6f5c", edgecolor='white', linewidth=0.3)
axes[1].set_yscale("log")
axes[1].set_xlabel("Perda L (unidades de exposição)")
axes[1].set_ylabel("Frequência (log)")
axes[1].set_title("Mesmas distribuições — escala log nas caudas")
axes[1].set_xlim(0, 10)
axes[1].legend(frameon=False)
axes[1].spines['top'].set_visible(False); axes[1].spines['right'].set_visible(False)

# mark quantiles on log plot
q99_ind  = np.quantile(L_ind, 0.99)
q999_thr = np.quantile(L_thr, 0.999)
axes[1].axvline(q99_ind,  color="#2b4bb5", linestyle="--", linewidth=1, alpha=0.8)
axes[1].axvline(q999_thr, color="#ff6f5c", linestyle="--", linewidth=1, alpha=0.8)
axes[1].text(q99_ind+0.08, 5e3, "VaR 99%\nindep.", color="#2b4bb5", fontsize=8, va='top')
axes[1].text(q999_thr+0.08, 5e3, "VaR 99.9%\nthreshold", color="#ff6f5c", fontsize=8, va='top')

fig.tight_layout()
fig.savefig(os.path.join(HERE, 'histograma_perdas.png'),
            dpi=160, bbox_inches='tight', facecolor='white')
print("Saved histograma_perdas.png")
