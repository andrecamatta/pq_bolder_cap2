"""Gera duas figuras para a Parte 3: (1) densidade estilo Fig 2.1 do Bolder
com VaR e ES marcados; (2) comparacao VaR/ES em carteira sob Gauss vs t."""
import os
import numpy as np
from scipy.stats import norm, skewnorm, t as tdist
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))

# ===== Figura 1: densidade com VaR e ES marcados =====
fig, ax = plt.subplots(figsize=(9, 4.2), dpi=160)

# Densidade assimetrica (sknewnorm) para parecer com distribuicao de perda de credito
a_skew = 4.0
loc, scale = 0.0, 1.2
x = np.linspace(-2, 7, 800)
pdf_vals = skewnorm.pdf(x, a_skew, loc=loc, scale=scale)
ax.plot(x, pdf_vals, color='#0a0e27', lw=1.5)
ax.fill_between(x, pdf_vals, 0, color='#e8eaf6', alpha=0.6)

# VaR 99% e ES 99%
alpha = 0.01
var99 = skewnorm.ppf(1 - alpha, a_skew, loc=loc, scale=scale)
# ES via integracao numerica
from scipy.integrate import quad
num, _ = quad(lambda l: l * skewnorm.pdf(l, a_skew, loc=loc, scale=scale), var99, 20)
es99 = num / alpha

# Cauda alem de VaR hachurada
mask = x >= var99
ax.fill_between(x[mask], pdf_vals[mask], 0, color='#ff6719', alpha=0.45, label='Cauda >= VaR')

# Marcas
ax.axvline(var99, color='#1e3a8a', linestyle='--', lw=1.2)
ax.axvline(es99, color='#d63031', linestyle='--', lw=1.2)
ax.annotate(f'VaR₀,₉₉ = {var99:.2f}', (var99, 0.05), (var99+0.05, 0.20),
            color='#1e3a8a', fontsize=11)
ax.annotate(f'ES₀,₉₉ = {es99:.2f}\n(perda média além do VaR)',
            (es99, 0.02), (es99+0.1, 0.13), color='#d63031', fontsize=11)

ax.set_xlabel('Perda L')
ax.set_ylabel(r'$f_L(\ell)$')
ax.set_title('Duas medidas de cauda sobre a mesma densidade')
ax.set_xlim(-2, 7); ax.set_ylim(0, 0.5)
for s in ('top', 'right'): ax.spines[s].set_visible(False)

fig.tight_layout()
fig.savefig(os.path.join(HERE, 'densidade_var_es.png'),
            dpi=160, bbox_inches='tight', facecolor='white')
print("Saved densidade_var_es.png")

# ===== Figura 2: VaR vs ES em carteira Gauss vs t =====
data = np.load(os.path.join(HERE, 'data_parte3.npz'))
L_g = data['L_g_sample']
L_t = data['L_t_sample']

def var_es(L, alpha):
    v = np.quantile(L, 1 - alpha)
    return v, L[L >= v].mean()

levels = [0.05, 0.025, 0.01, 0.005, 0.001, 0.0003]
var_g = [var_es(L_g, a)[0] for a in levels]
es_g  = [var_es(L_g, a)[1] for a in levels]
var_t = [var_es(L_t, a)[0] for a in levels]
es_t  = [var_es(L_t, a)[1] for a in levels]

fig, ax = plt.subplots(figsize=(9, 4.5), dpi=160)
conf = [1-a for a in levels]

ax.plot(conf, var_g, 'o-', color='#1e3a8a', lw=1.5, label='VaR (Gaussiana)', markersize=6)
ax.plot(conf, es_g,  's-', color='#1e3a8a', lw=1.5, label='ES (Gaussiana)', markersize=6, fillstyle='none')
ax.plot(conf, var_t, 'o-', color='#d63031', lw=1.5, label='VaR (t, ν=10)', markersize=6)
ax.plot(conf, es_t,  's-', color='#d63031', lw=1.5, label='ES (t, ν=10)', markersize=6, fillstyle='none')

# marcar os niveis FRTB: ES 97,5% e VaR 99%
ax.axvline(0.99, color='#888', ls=':', lw=0.7)
ax.axvline(0.975, color='#888', ls=':', lw=0.7)
ax.text(0.99, 12.5, 'VaR 99%', ha='center', color='#555', fontsize=9)
ax.text(0.975, 11.2, 'ES 97,5%', ha='center', color='#555', fontsize=9)

ax.set_xlabel(r'Nível de confiança $1-\alpha$')
ax.set_ylabel('Medida de risco (perda)')
ax.set_title('VaR e ES sob Gaussiana e t(ν=10), carteira I=100')
ax.set_xlim(0.94, 1.0)
ax.set_ylim(0, 14)
ax.legend(frameon=False, loc='upper left', fontsize=10)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
ax.grid(True, alpha=0.25, linestyle=':')
fig.tight_layout()
fig.savefig(os.path.join(HERE, 'var_vs_es.png'),
            dpi=160, bbox_inches='tight', facecolor='white')
print("Saved var_vs_es.png")
