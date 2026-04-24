"""
Gera figura estilo Fig 2.2 de Bolder (2022):
3 paineis mostrando pares (x1, x2) de joint defaults sob Gauss vs t,
e histograma acumulado de perdas.
"""
import os
import numpy as np
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
data = np.load(os.path.join(HERE, 'joint_defaults_data.npz'))

pairs_g = data['pairs_g']
pairs_t = data['pairs_t']
L_g = data['L_g_sample']
L_t = data['L_t_sample']
joint_g = int(data['joint_g'])
joint_t = int(data['joint_t'])

fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), dpi=160)

# --- Painel 1: Joint defaults sob Gauss ---
ax = axes[0]
ax.scatter(pairs_g[:, 0], pairs_g[:, 1], s=12, alpha=0.45, color='#2b4bb5',
           edgecolor='none')
ax.set_xlabel(r'$\Delta X_1$ (obrigor 1)')
ax.set_ylabel(r'$\Delta X_2$ (obrigor 2)')
ax.set_title(f"Cópula Gaussiana\n{joint_g} defaults conjuntos (em 10⁶)")
ax.set_xlim(-6, 0); ax.set_ylim(-6, 0)
ax.axhline(0, color='#999', lw=0.5); ax.axvline(0, color='#999', lw=0.5)
ax.grid(True, alpha=0.2, linestyle=':')
for s in ('top','right'): ax.spines[s].set_visible(False)

# --- Painel 2: Joint defaults sob t(10) ---
ax = axes[1]
ax.scatter(pairs_t[:, 0], pairs_t[:, 1], s=12, alpha=0.45, color='#ff6719',
           edgecolor='none')
ax.set_xlabel(r'$\Delta X_1$ (obrigor 1)')
ax.set_ylabel(r'$\Delta X_2$ (obrigor 2)')
ax.set_title(f"Cópula t (ν=10)\n{joint_t} defaults conjuntos (em 10⁶)")
ax.set_xlim(-14, 0); ax.set_ylim(-14, 0)
ax.axhline(0, color='#999', lw=0.5); ax.axvline(0, color='#999', lw=0.5)
ax.grid(True, alpha=0.2, linestyle=':')
for s in ('top','right'): ax.spines[s].set_visible(False)

# --- Painel 3: Distribuicao de perdas da carteira (log-y) ---
ax = axes[2]
bins = np.arange(0, 22, 0.40)
ax.hist(L_g, bins=bins, alpha=0.6, color='#2b4bb5', label='Gaussiana',
        edgecolor='white', linewidth=0.3)
ax.hist(L_t, bins=bins, alpha=0.6, color='#ff6719', label='t (ν=10)',
        edgecolor='white', linewidth=0.3)
ax.set_yscale('log')
ax.set_xlabel('Perda L (unidades de exposição)')
ax.set_ylabel('Frequência (log)')
ax.set_title('Carteira I=100: cauda da perda agregada')
ax.set_xlim(0, 20)
ax.legend(frameon=False, loc='upper right')
for s in ('top','right'): ax.spines[s].set_visible(False)

# marcar VaR 99.9%
q999_g = np.quantile(L_g, 0.999)
q999_t = np.quantile(L_t, 0.999)
ax.axvline(q999_g, color='#2b4bb5', ls='--', lw=1, alpha=0.8)
ax.axvline(q999_t, color='#ff6719', ls='--', lw=1, alpha=0.8)
ax.text(q999_g+0.15, 3e3, f'VaR 99,9%\nGauss\n{q999_g:.1f}',
        color='#2b4bb5', fontsize=8, va='top')
ax.text(q999_t+0.15, 3e3, f'VaR 99,9%\nt(10)\n{q999_t:.1f}',
        color='#ff6719', fontsize=8, va='top')

fig.tight_layout()
fig.savefig(os.path.join(HERE, 'joint_defaults.png'),
            dpi=160, bbox_inches='tight', facecolor='white')
print("Saved joint_defaults.png")
