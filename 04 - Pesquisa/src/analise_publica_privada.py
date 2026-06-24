"""
Análise PÚBLICA vs PRIVADA (Pergunta complementar — Rômulo).

Pergunta: quanto do "gap de renda" é, na verdade, efeito da rede de ensino
(pública vs privada)? E a pandemia aprofundou a desigualdade pela porta da escola?

Estratégia líder: ESTATÍSTICA (Regressão Linear — aula 05a do material).
  - Decomposição: gap de renda TOTAL vs gap de renda DENTRO de cada rede.
  - Efeito-escola controlando por renda: nota ~ indice + privada, por ano.
  - Gap público-privado por ano (e se ampliou na pandemia).

Entrada: base_ml.csv  (tem rede, indice, faixa, media_notas, ano)
Saídas (em 04 - Pesquisa):
  - escola_gap_por_ano.csv
  - escola_nota_por_rede.png        (nota média por rede e ano)
  - escola_decomposicao.png         (gap de renda total vs dentro de cada rede)
  - escola_efeito_controlado.txt    (coef. de 'privada' controlando renda, por ano)
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

PESQUISA = Path(__file__).resolve().parent.parent
BASE = PESQUISA / 'base_ml.csv'
FAIXAS_BAIXA = ['0-20', '20-40', '40-60']
FAIXAS_ALTA = ['60-80', '80-100', '100-120', '120+']


def gap_renda(sub):
    """Gap de renda (média alta - média baixa) num subconjunto."""
    b = sub[sub['faixa'].isin(FAIXAS_BAIXA)]['media_notas'].mean()
    a = sub[sub['faixa'].isin(FAIXAS_ALTA)]['media_notas'].mean()
    return a - b


def main():
    df = pd.read_csv(BASE, usecols=['ano', 'rede', 'indice', 'faixa', 'media_notas'])
    df = df[df['media_notas'].notna()]
    df = df[df['rede'].isin(['publica', 'privada'])].reset_index(drop=True)
    anos = sorted(df['ano'].unique())

    linhas = []
    efeito_txt = ['Efeito-escola controlando por renda (Regressao Linear: nota ~ indice + privada)',
                  'Coeficiente de "privada" = pontos a mais da rede privada no MESMO nivel de renda.', '']
    for ano in anos:
        s = df[df['ano'] == ano]
        pub = s[s['rede'] == 'publica']
        priv = s[s['rede'] == 'privada']
        # gap publico-privado (medias simples da amostra)
        gpp = priv['media_notas'].mean() - pub['media_notas'].mean()
        # gap de renda total e dentro de cada rede
        g_total = gap_renda(s)
        g_pub = gap_renda(pub)
        g_priv = gap_renda(priv)

        # regressao linear: nota ~ indice + privada(0/1)
        X = np.column_stack([s['indice'].to_numpy(),
                             (s['rede'] == 'privada').astype(float).to_numpy()])
        y = s['media_notas'].to_numpy()
        reg = LinearRegression().fit(X, y)
        coef_indice, coef_priv = reg.coef_
        efeito_txt.append(f'  {ano}: privada = +{coef_priv:6.1f} pts  | indice = +{coef_indice:.2f} pts/ponto')

        linhas.append({'ano': ano, 'gap_pub_priv': gpp,
                       'gap_renda_total': g_total, 'gap_renda_dentro_pub': g_pub,
                       'gap_renda_dentro_priv': g_priv, 'efeito_escola_controlado': coef_priv,
                       'n_pub': len(pub), 'n_priv': len(priv)})

    res = pd.DataFrame(linhas)
    res.to_csv(PESQUISA / 'escola_gap_por_ano.csv', index=False)
    (PESQUISA / 'escola_efeito_controlado.txt').write_text('\n'.join(efeito_txt), encoding='utf-8')

    # ---- PLOT 1: nota média por rede e ano ----
    nota_rede = df.groupby(['ano', 'rede'])['media_notas'].mean().unstack()
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(nota_rede.index, nota_rede['privada'], marker='o', lw=2.5, color='#1a9850', label='Privada')
    ax.plot(nota_rede.index, nota_rede['publica'], marker='o', lw=2.5, color='#d73027', label='Pública')
    ax.axvspan(2019.5, 2021.5, alpha=0.10, color='red', label='Pandemia')
    for ano in anos:
        gpp = res.loc[res.ano == ano, 'gap_pub_priv'].values[0]
        ax.annotate(f'{gpp:.0f}', (ano, (nota_rede.loc[ano, 'privada'] + nota_rede.loc[ano, 'publica']) / 2),
                    ha='center', fontsize=8, color='gray')
    ax.set_title('Nota Média por Rede de Ensino e Ano\n(números cinza = gap público-privado)', fontweight='bold')
    ax.set_xlabel('Ano'); ax.set_ylabel('Nota média'); ax.set_xticks(anos)
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(PESQUISA / 'escola_nota_por_rede.png', dpi=130)

    # ---- PLOT 2: decomposição do gap de renda ----
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(res['ano'], res['gap_renda_total'], marker='o', lw=2.5, color='black', label='Gap renda TOTAL')
    ax.plot(res['ano'], res['gap_renda_dentro_pub'], marker='s', lw=2, color='#d73027', label='Gap renda DENTRO da pública')
    ax.plot(res['ano'], res['gap_renda_dentro_priv'], marker='^', lw=2, color='#1a9850', label='Gap renda DENTRO da privada')
    ax.axvspan(2019.5, 2021.5, alpha=0.10, color='red', label='Pandemia')
    ax.set_title('Decomposição do Gap de Renda\nquanto encolhe quando fixamos a rede de ensino', fontweight='bold')
    ax.set_xlabel('Ano'); ax.set_ylabel('Gap de nota (alta − baixa renda)'); ax.set_xticks(anos)
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(PESQUISA / 'escola_decomposicao.png', dpi=130)

    # ---- relatório ----
    pd.set_option('display.width', 170, 'display.max_columns', 20)
    print('Pública vs Privada por ano:')
    print(res.round(1).to_string(index=False))
    print('\n' + '\n'.join(efeito_txt))
    print('\nArquivos salvos em:', PESQUISA)


if __name__ == '__main__':
    main()
