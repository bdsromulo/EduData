"""
Etapa 2 — Estatística do gap de desempenho (Pergunta 3 — Rômulo).

Lê base_gap.csv (rede=total) e produz duas análises complementares:

  A) GAP BINÁRIO como série temporal
     - "baixa renda" = 3 primeiras faixas (0-20, 20-40, 40-60)  [N1-N3]
     - "alta renda"  = 4 últimas faixas (60-80, 80-100, 100-120, 120+) [N4-N7]
     (mesma binariedade dos notebooks do grupo)
     gap_ano = media_alta - media_baixa, com IC 95%.

  B) REGRESSÃO + SLOPE por ano
     Regressão linear ponderada (WLS) de media_notas ~ indice_midpoint,
     com peso = N de cada faixa, ajustada separadamente para cada ano.
     O slope beta mede QUANTO a nota sobe por ponto do índice socioeconômico.
     beta crescendo no tempo => renda ficou mais determinante => gap estrutural ampliou.

Saídas (na pasta 04 - Pesquisa):
  - etapa2_gap_binario.csv      (gap por ano + IC)
  - etapa2_slope_por_ano.csv    (beta por ano + IC)
  - etapa2_gap_binario.png
  - etapa2_slope_por_ano.png
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PESQUISA = Path(__file__).resolve().parent.parent
BASE = PESQUISA / 'base_gap.csv'

# Midpoint do índice ABEP para cada faixa (última é aberta -> aproximação 135)
MIDPOINT = {'0-20': 10, '20-40': 30, '40-60': 50, '60-80': 70,
            '80-100': 90, '100-120': 110, '120+': 135}
FAIXAS_BAIXA = ['0-20', '20-40', '40-60']                 # N1-N3
FAIXAS_ALTA  = ['60-80', '80-100', '100-120', '120+']     # N4-N7
Z95 = 1.959963985


def stats_grupo(sub, faixas):
    """Média combinada, SE e N de um grupo de faixas (a partir de media/std/n agregados)."""
    g = sub[sub['faixa'].isin(faixas)]
    n = g['n_notas'].to_numpy(dtype='float64')
    m = g['media_notas'].to_numpy(dtype='float64')
    s = g['std_notas'].to_numpy(dtype='float64')
    N = n.sum()
    mean = (n * m).sum() / N
    # variância populacional combinada (within + between faixas)
    var = (n * (s**2 + m**2)).sum() / N - mean**2
    se = np.sqrt(var / N)
    return mean, se, int(N)


def slope_wls(sub):
    """Regressão linear ponderada media_notas ~ midpoint, peso = n_notas. Retorna beta, SE, R2."""
    g = sub.copy()
    x = g['faixa'].map(MIDPOINT).to_numpy(dtype='float64')
    y = g['media_notas'].to_numpy(dtype='float64')
    w = g['n_notas'].to_numpy(dtype='float64')
    W = w.sum()
    xb = (w * x).sum() / W
    yb = (w * y).sum() / W
    Sxx = (w * (x - xb)**2).sum()
    Sxy = (w * (x - xb) * (y - yb)).sum()
    beta = Sxy / Sxx
    alpha = yb - beta * xb
    resid = y - (alpha + beta * x)
    # graus de liberdade efetivos: n_pontos - 2 (7 faixas)
    dof = len(x) - 2
    sigma2 = (w * resid**2).sum() / dof if dof > 0 else np.nan
    se_beta = np.sqrt(sigma2 / Sxx)
    ss_tot = (w * (y - yb)**2).sum()
    r2 = 1 - (w * resid**2).sum() / ss_tot
    return beta, se_beta, r2, alpha


def main():
    df = pd.read_csv(BASE)
    tot = df[df['rede'] == 'total'].copy()
    anos = sorted(tot['ano'].unique())

    # ---------- A) GAP BINÁRIO ----------
    linhas_gap = []
    for ano in anos:
        sub = tot[tot['ano'] == ano]
        m_b, se_b, n_b = stats_grupo(sub, FAIXAS_BAIXA)
        m_a, se_a, n_a = stats_grupo(sub, FAIXAS_ALTA)
        gap = m_a - m_b
        se_gap = np.sqrt(se_a**2 + se_b**2)
        linhas_gap.append({
            'ano': ano, 'media_baixa': m_b, 'media_alta': m_a,
            'n_baixa': n_b, 'n_alta': n_a, 'gap': gap, 'se_gap': se_gap,
            'ic_low': gap - Z95 * se_gap, 'ic_high': gap + Z95 * se_gap,
        })
    gap_df = pd.DataFrame(linhas_gap)
    gap_df.to_csv(PESQUISA / 'etapa2_gap_binario.csv', index=False)

    # ---------- B) SLOPE POR ANO ----------
    linhas_slope = []
    for ano in anos:
        sub = tot[tot['ano'] == ano]
        beta, se, r2, alpha = slope_wls(sub)
        linhas_slope.append({
            'ano': ano, 'slope': beta, 'se_slope': se, 'r2': r2,
            'ic_low': beta - Z95 * se, 'ic_high': beta + Z95 * se,
        })
    slope_df = pd.DataFrame(linhas_slope)
    slope_df.to_csv(PESQUISA / 'etapa2_slope_por_ano.csv', index=False)

    # ---------- PLOT A ----------
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(gap_df['ano'], gap_df['gap'], marker='o', lw=2.5, color='#b2182b', label='Gap (alta − baixa)')
    ax.fill_between(gap_df['ano'], gap_df['ic_low'], gap_df['ic_high'],
                    alpha=0.18, color='#b2182b', label='IC 95%')
    ax.axvspan(2019.5, 2021.5, alpha=0.10, color='red', label='Pandemia')
    for _, r in gap_df.iterrows():
        ax.annotate(f"{r['gap']:.1f}", (r['ano'], r['gap']),
                    textcoords='offset points', xytext=(0, 10), ha='center', fontsize=9)
    ax.set_title('Gap de Nota entre Alta e Baixa Renda por Ano\n'
                 '(baixa = N1–N3 / alta = N4–N7, concluintes ENEM)', fontweight='bold')
    ax.set_xlabel('Ano'); ax.set_ylabel('Gap de nota (pontos)')
    ax.set_xticks(gap_df['ano']); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout()
    fig.savefig(PESQUISA / 'etapa2_gap_binario.png', dpi=130)

    # ---------- PLOT B ----------
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(slope_df['ano'], slope_df['slope'], marker='s', lw=2.5, color='#2166ac',
            label='Slope β (nota por ponto ABEP)')
    ax.fill_between(slope_df['ano'], slope_df['ic_low'], slope_df['ic_high'],
                    alpha=0.18, color='#2166ac', label='IC 95%')
    ax.axvspan(2019.5, 2021.5, alpha=0.10, color='red', label='Pandemia')
    for _, r in slope_df.iterrows():
        ax.annotate(f"{r['slope']:.3f}", (r['ano'], r['slope']),
                    textcoords='offset points', xytext=(0, 10), ha='center', fontsize=9)
    ax.set_title('Determinância da Renda sobre a Nota por Ano (Slope da Regressão)\n'
                 'β maior = renda pesa mais na nota = gap estrutural maior', fontweight='bold')
    ax.set_xlabel('Ano'); ax.set_ylabel('β  (pontos de nota por ponto do índice ABEP)')
    ax.set_xticks(slope_df['ano']); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout()
    fig.savefig(PESQUISA / 'etapa2_slope_por_ano.png', dpi=130)

    # ---------- RELATÓRIO ----------
    pd.set_option('display.width', 160, 'display.max_columns', 20)
    print('\n===== A) GAP BINÁRIO (alta − baixa) =====')
    print(gap_df.round(2).to_string(index=False))
    print('\n===== B) SLOPE POR ANO (β = nota por ponto ABEP) =====')
    print(slope_df.round(4).to_string(index=False))
    print('\nArquivos salvos em:', PESQUISA)


if __name__ == '__main__':
    main()
