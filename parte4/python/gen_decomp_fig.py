"""Gera figura decomposicao cauda P4."""
import os
import numpy as np
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
d = np.load(os.path.join(HERE, 'data_parte4.npz'))
L_def = d['L_def']; L_mig = d['L_mig']
L_tot = L_def + L_mig

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=160)

# Painel esquerdo: histogramas sobrepostos (log y)
ax = axes[0]
bins = np.arange(0, 15, 0.25)
ax.hist(L_def, bins=bins, alpha=0.6, color='#1e3a8a', label='Default-only', edgecolor='white', linewidth=0.3)
ax.hist(L_mig, bins=bins, alpha=0.6, color='#f59e0b', label='Migration-only', edgecolor='white', linewidth=0.3)
ax.hist(L_tot, bins=bins, alpha=0.45, color='#d63031', label='Total (D + M)', edgecolor='white', linewidth=0.3)
ax.set_yscale('log')
ax.set_xlabel('Perda L (unidades de exposição)')
ax.set_ylabel('Frequência (log)')
ax.set_title('Distribuições de perda, escala log')
ax.set_xlim(0, 14)
ax.legend(frameon=False, loc='upper right', fontsize=10)
for s in ('top','right'): ax.spines[s].set_visible(False)

# Linhas de VaR
q999_tot = np.quantile(L_tot, 0.999)
q999_def = np.quantile(L_def, 0.999)
ax.axvline(q999_tot, color='#d63031', ls='--', lw=1, alpha=0.8)
ax.axvline(q999_def, color='#1e3a8a', ls='--', lw=1, alpha=0.8)
ax.text(q999_def+0.15, 3e3, f'VaR 99,9%\nD-only\n{q999_def:.2f}', color='#1e3a8a', fontsize=8, va='top')
ax.text(q999_tot+0.15, 3e3, f'VaR 99,9%\ntotal\n{q999_tot:.2f}', color='#d63031', fontsize=8, va='top')

# Painel direito: barras empilhadas da decomposição da cauda
ax = axes[1]
levels = [0.95, 0.99, 0.999, 0.9997]
labels = ['95%', '99%', '99,9%', '99,97%']
q_def = [np.quantile(L_def, a) for a in levels]
q_mig = [np.quantile(L_mig, a) for a in levels]
q_tot = [np.quantile(L_tot, a) for a in levels]

x = np.arange(len(levels))
width = 0.6
# barras empilhadas (def + mig)
ax.bar(x - 0.2, q_def, width=0.3, color='#1e3a8a', label='VaR default-only', edgecolor='white', linewidth=0.5)
ax.bar(x + 0.2, q_mig, width=0.3, color='#f59e0b', label='VaR migration-only', edgecolor='white', linewidth=0.5)
# linha com VaR total
ax.plot(x, q_tot, 'o-', color='#d63031', lw=2, markersize=8, label='VaR total', markeredgecolor='white', markeredgewidth=1)

# valores em cima
for xi, (qd, qm, qt) in enumerate(zip(q_def, q_mig, q_tot)):
    ax.text(xi - 0.2, qd + 0.15, f'{qd:.1f}', ha='center', fontsize=9, color='#1e3a8a')
    ax.text(xi + 0.2, qm + 0.15, f'{qm:.1f}', ha='center', fontsize=9, color='#f59e0b')
    ax.text(xi, qt + 0.4, f'{qt:.1f}', ha='center', fontsize=9, color='#d63031', fontweight='bold')

ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_xlabel('Nível de confiança α')
ax.set_ylabel('VaR_α')
ax.set_title('VaR por componente')
ax.legend(frameon=False, loc='upper left', fontsize=9)
for s in ('top','right'): ax.spines[s].set_visible(False)
ax.set_ylim(0, max(q_tot) * 1.2)

fig.tight_layout()
fig.savefig(os.path.join(HERE, 'decomp_cauda.png'), dpi=160, bbox_inches='tight', facecolor='white')
print("Saved decomp_cauda.png")
