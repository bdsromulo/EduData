"""
Gráfico Gap de Resíduo (Pergunta 5) — duas versões a partir do CSV salvo
(etapa3_residuos_por_grupo.csv), SEM reprocessar o modelo.

  'densa'  -> etapa3_gap_residuo_v2.png     (todos os elementos)
  'limpa'  -> etapa3_gap_residuo_limpo.png  (só o essencial)   <- padrão

Uso: python plot_gap_residuo.py [densa|limpa]
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PESQUISA = Path(__file__).resolve().parent.parent
CSV = PESQUISA / 'etapa3_residuos_por_grupo.csv'
ANOS_PRE = [2015, 2016, 2017, 2018, 2019]


def carregar():
    df = pd.read_csv(CSV)
    piv_m = df.pivot(index='ano', columns='grupo', values='mean')
    piv_se = df.pivot(index='ano', columns='grupo', values='se')
    baixa = [c for c in piv_m.columns if 'Baixa' in c][0]
    alta = [c for c in piv_m.columns if 'Alta' in c][0]
    anos = piv_m.index.to_numpy()
    gap = (piv_m[baixa] - piv_m[alta]).to_numpy()
    se_gap = np.sqrt(piv_se[baixa].to_numpy() ** 2 + piv_se[alta].to_numpy() ** 2)
    base = float(pd.Series(gap, index=anos).loc[ANOS_PRE].mean())
    return anos, gap, se_gap, base


def i2020(anos):
    return anos.tolist().index(2020)


def versao_limpa(anos, gap, base):
    plt.rcParams.update({'font.size': 12})
    fig, ax = plt.subplots(figsize=(11, 6.5))
    ax.axvspan(2019.5, 2021.5, alpha=0.08, color='red', zorder=0)

    # linha de base pré-pandemia (resolve o baseline != 0)
    ax.axhline(base, color='#444', lw=1.5, ls='--', alpha=0.9, zorder=2)
    ax.annotate('nível normal pré-pandemia', (anos[-1], base),
                textcoords='offset points', xytext=(-4, 6), ha='right',
                fontsize=10, color='#444', style='italic')

    # linha principal + valores
    ax.plot(anos, gap, marker='o', lw=2.8, color='#6a3d9a', zorder=4)
    for a, v in zip(anos, gap):
        ax.annotate(f'{v:.1f}', (a, v), textcoords='offset points',
                    xytext=(0, 9 if v >= base else -16), ha='center',
                    fontsize=10, fontweight='bold', color='#3d1f5c')

    # 1 callout: o pico
    k = i2020(anos)
    ax.annotate('Pico do dano: pobres −11,5 pts\nabaixo do esperado vs ricos',
                xy=(2020, gap[k]), xytext=(2017.5, -10.5), fontsize=9.5, ha='center',
                arrowprops=dict(arrowstyle='->', color='#d73027', lw=1.5))

    # 1 nota leve: viés de seleção
    ax.annotate('alívio aparente =\nviés de seleção (evasão dos pobres)',
                xy=(2022, gap[anos.tolist().index(2022)]),
                xytext=(2022.1, -2.6), fontsize=9, ha='center',
                color='#777', style='italic')

    ax.set_title('Diferença Pobres − Ricos entre nota real e esperada\n'
                 '(modelo treinado pré-pandemia) — mais fundo = pior para os pobres',
                 fontweight='bold', fontsize=12.5)
    ax.set_xlabel('Ano')
    ax.set_ylabel('Pobres abaixo do esperado vs ricos (pontos ENEM)')
    ax.set_xticks(anos)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    saida = PESQUISA / 'etapa3_gap_residuo_limpo.png'
    fig.savefig(saida, dpi=140)
    return saida


def versao_densa(anos, gap, se_gap, base):
    GAP_TOTAL_REF, DESVIO_REF = 73, 65
    plt.rcParams.update({'font.size': 12})
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.axvspan(2019.5, 2021.5, alpha=0.08, color='red', zorder=0)
    ax.axhline(0, color='gray', lw=1, ls=':', alpha=0.5, zorder=1)
    ax.axhline(base, color='#444', lw=1.6, ls='--', alpha=0.9, zorder=2)
    ax.annotate('nível normal pré-pandemia (média 2015–19)', (anos[0], base),
                textcoords='offset points', xytext=(4, 6), fontsize=10,
                color='#444', style='italic')
    ax.fill_between(anos, gap, base, where=(gap < base), interpolate=True,
                    color='#d73027', alpha=0.15, zorder=2, label='dano além do normal')
    ax.fill_between(anos, gap - 1.96 * se_gap, gap + 1.96 * se_gap,
                    color='#6a3d9a', alpha=0.15, zorder=3, label='IC 95%')
    ax.plot(anos, gap, marker='o', lw=2.8, color='#6a3d9a', zorder=4)
    for a, v in zip(anos, gap):
        ax.annotate(f'{v:.1f}', (a, v), textcoords='offset points',
                    xytext=(0, 9 if v >= base else -16), ha='center', fontsize=10,
                    fontweight='bold', color='#3d1f5c')
    cx = dict(boxstyle='round,pad=0.35', fc='white', ec='#999', alpha=0.95)
    k = i2020(anos)
    ax.annotate('Pico do dano:\npobres −11,5 pts abaixo\ndo esperado vs ricos',
                xy=(2020, gap[k]), xytext=(2018.4, -10.2), fontsize=9.5, ha='center',
                bbox=cx, arrowprops=dict(arrowstyle='->', color='#d73027', lw=1.6))
    ax.annotate('Alívio aparente = viés de seleção\n(evasão dos pobres −57%)',
                xy=(2021.5, gap[anos.tolist().index(2022)] + 0.1), xytext=(2021.6, -1.2),
                fontsize=9.5, ha='center', bbox=cx,
                arrowprops=dict(arrowstyle='->', color='#999', lw=1.4))
    ax.annotate('Volta ao patamar\npré-pandemia', xy=(2023, gap[anos.tolist().index(2023)]),
                xytext=(2022.7, -9.2), fontsize=9.5, ha='center', bbox=cx,
                arrowprops=dict(arrowstyle='->', color='#444', lw=1.4))
    ax.text(0.015, 0.04, f'Referência de escala:\ngap total de renda ≈ {GAP_TOTAL_REF} pts  •  '
            f'desvio individual ≈ {DESVIO_REF} pts', transform=ax.transAxes, fontsize=9,
            va='bottom', bbox=dict(boxstyle='round,pad=0.4', fc='#f3f0f7', ec='#6a3d9a', alpha=0.9))
    ax.set_title('Pandemia penalizou os pobres além do previsto pelo perfil?\n'
                 'Diferença Pobres − Ricos entre nota real e nota esperada', fontweight='bold', fontsize=13)
    ax.set_xlabel('Ano'); ax.set_ylabel('Pobres abaixo do esperado vs ricos (pontos ENEM)')
    ax.set_xticks(anos); ax.set_xlim(2014.3, 2023.6); ax.grid(alpha=0.25)
    ax.legend(loc='upper left', fontsize=9, framealpha=0.9)
    fig.tight_layout()
    saida = PESQUISA / 'etapa3_gap_residuo_v2.png'
    fig.savefig(saida, dpi=140)
    return saida


def main():
    modo = sys.argv[1] if len(sys.argv) > 1 else 'limpa'
    anos, gap, se_gap, base = carregar()
    if modo == 'densa':
        saida = versao_densa(anos, gap, se_gap, base)
    else:
        saida = versao_limpa(anos, gap, base)
    print(f'Salvo: {saida}')
    print(f'Base pré-pandemia = {base:.2f}')


if __name__ == '__main__':
    main()
