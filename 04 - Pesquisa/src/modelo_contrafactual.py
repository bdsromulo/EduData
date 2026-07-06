"""
Tarefa 3 — Modelo CONTRAFACTUAL do gap (Pergunta 3 — Rômulo).

Ideia: treinar um modelo que aprende a relação 'perfil socioeconômico -> nota'
SÓ com anos pré-pandemia (2018+2019). Depois aplicá-lo a 2020-2023 para prever
a nota que cada aluno teria 'num mundo sem pandemia'. O resíduo
(nota_real - nota_prevista) mede o dano da pandemia ALÉM do que o perfil explica.

Se o resíduo médio dos alunos de BAIXA renda for mais negativo que o dos de ALTA,
a pandemia ampliou o gap REAL — e isso NÃO é viés de seleção, porque cada aluno é
comparado com a previsão feita a partir das próprias características dele.

Entrada: base_ml.csv  (gerada por gerar_base_ml.py)
Saídas (em 04 - Pesquisa):
  - etapa3_residuos_por_grupo.csv
  - etapa3_residuos.png
  - etapa3_metricas_modelo.txt
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

PESQUISA = Path(__file__).resolve().parent.parent
BASE = PESQUISA / 'base_ml.csv'
COL_QUESTOES = [f'Q{i:03d}' for i in range(1, 26)]
ANOS_TREINO = [2015, 2016, 2017, 2018, 2019]
FAIXAS_BAIXA = ['0-20', '20-40', '40-60']
FAIXAS_ALTA = ['60-80', '80-100', '100-120', '120+']
SEED = 42


def montar_features(df):
    """One-hot das 25 questões (NaN vira categoria própria)."""
    X = pd.get_dummies(df[COL_QUESTOES].astype('object').fillna('NA'),
                       columns=COL_QUESTOES, dtype='uint8')
    return X


def main():
    df = pd.read_csv(BASE)
    df = df[df['media_notas'].notna()].reset_index(drop=True)
    print(f'Base ML: {len(df):,} linhas | anos {sorted(df.ano.unique())}')

    X_all = montar_features(df)
    y_all = df['media_notas'].to_numpy()

    # ---- treino só com pré-pandemia ----
    mask_tr = df['ano'].isin(ANOS_TREINO).to_numpy()
    X_tr_full, y_tr_full = X_all[mask_tr], y_all[mask_tr]

    # split interno para validar a qualidade do modelo
    Xtr, Xval, ytr, yval = train_test_split(X_tr_full, y_tr_full,
                                            test_size=0.2, random_state=SEED)
    # Random Forest (modelo de ML conhecido; mesma família do colega #1).
    # min_samples_leaf alto regulariza e acelera bastante em base grande.
    modelo = RandomForestRegressor(
        n_estimators=120, min_samples_leaf=50, max_features='sqrt',
        n_jobs=-1, random_state=SEED)
    modelo.fit(Xtr, ytr)

    r2 = r2_score(yval, modelo.predict(Xval))
    mae = mean_absolute_error(yval, modelo.predict(Xval))
    metr = (f'Modelo contrafactual (Random Forest)\n'
            f'Treino: anos {ANOS_TREINO}  | n_treino={len(X_tr_full):,}\n'
            f'Validacao interna (20% do pre-pandemia):\n'
            f'  R2  = {r2:.4f}\n'
            f'  MAE = {mae:.2f} pontos\n')
    print('\n' + metr)
    (PESQUISA / 'etapa3_metricas_modelo.txt').write_text(metr, encoding='utf-8')

    # ---- reentreina com TODO o pré-pandemia e projeta todos os anos ----
    modelo.fit(X_tr_full, y_tr_full)
    df['nota_prevista'] = modelo.predict(X_all)
    df['residuo'] = df['media_notas'] - df['nota_prevista']

    # grupo binário
    df['grupo'] = np.where(df['faixa'].isin(FAIXAS_BAIXA), 'Baixa renda (N1-N3)',
                  np.where(df['faixa'].isin(FAIXAS_ALTA), 'Alta renda (N4-N7)', 'outro'))

    res = (df[df.grupo != 'outro']
           .groupby(['ano', 'grupo'])['residuo']
           .agg(['mean', 'std', 'count']).reset_index())
    res['se'] = res['std'] / np.sqrt(res['count'])
    res.to_csv(PESQUISA / 'etapa3_residuos_por_grupo.csv', index=False)

    # gap de resíduo (baixa - alta): negativo => pobres mais prejudicados
    piv = res.pivot(index='ano', columns='grupo', values='mean')
    gap_res = piv['Baixa renda (N1-N3)'] - piv['Alta renda (N4-N7)']

    # ---- plot ----
    fig, ax = plt.subplots(figsize=(11, 6.5))
    cores = {'Baixa renda (N1-N3)': '#d73027', 'Alta renda (N4-N7)': '#1a9850'}
    for grupo, g in res.groupby('grupo'):
        ax.plot(g['ano'], g['mean'], marker='o', lw=2.5, color=cores[grupo], label=grupo)
        ax.fill_between(g['ano'], g['mean'] - 1.96 * g['se'], g['mean'] + 1.96 * g['se'],
                        alpha=0.15, color=cores[grupo])
    ax.axhline(0, color='black', lw=1, ls='--', alpha=0.6,
               label='Esperado sem pandemia (resíduo 0)')
    ax.axvspan(2019.5, 2021.5, alpha=0.10, color='red', label='Pandemia')
    ax.set_title('Resíduo do Modelo Contrafactual por Grupo de Renda\n'
                 'Abaixo de 0 = nota pior que o esperado pelo perfil (dano da pandemia)',
                 fontweight='bold')
    ax.set_xlabel('Ano'); ax.set_ylabel('Resíduo médio (pontos)')
    ax.set_xticks(sorted(df.ano.unique())); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout()
    fig.savefig(PESQUISA / 'etapa3_residuos.png', dpi=130)

    # ---- plot OBSERVADO vs ESPERADO por grupo (responde "divergiu do esperado") ----
    obs_exp = (df[df.grupo != 'outro']
               .groupby(['ano', 'grupo'])
               .agg(observado=('media_notas', 'mean'),
                    esperado=('nota_prevista', 'mean')).reset_index())
    obs_exp.to_csv(PESQUISA / 'etapa3_obs_vs_esperado.csv', index=False)

    fig, ax = plt.subplots(figsize=(11, 6.5))
    for grupo, g in obs_exp.groupby('grupo'):
        c = cores[grupo]
        ax.plot(g['ano'], g['esperado'], lw=2, ls='--', color=c, alpha=0.7,
                marker='o', mfc='white', label=f'{grupo} — ESPERADO (sem pandemia)')
        ax.plot(g['ano'], g['observado'], lw=2.5, color=c,
                marker='o', label=f'{grupo} — OBSERVADO (real)')
    ax.axvspan(2019.5, 2021.5, alpha=0.10, color='red', label='Pandemia')
    ax.set_title('Nota Observada vs Esperada (contrafactual) por Grupo de Renda\n'
                 'Linha cheia abaixo da tracejada = caiu abaixo do esperado (dano da pandemia)',
                 fontweight='bold')
    ax.set_xlabel('Ano'); ax.set_ylabel('Nota média'); ax.set_xticks(sorted(df.ano.unique()))
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(PESQUISA / 'etapa3_obs_vs_esperado.png', dpi=130)

    # ---- plot LINHA ÚNICA: gap de resíduo (baixa - alta) ----
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(gap_res.index, gap_res.values, marker='o', lw=2.8, color='#6a3d9a')
    ax.axhline(0, color='black', lw=1, ls='--', alpha=0.6)
    ax.axvspan(2019.5, 2021.5, alpha=0.10, color='red', label='Pandemia')
    for ano, v in gap_res.items():
        ax.annotate(f'{v:.1f}', (ano, v), textcoords='offset points', xytext=(0, 8),
                    ha='center', fontsize=9)
    ax.set_title('Gap de Resíduo (Baixa − Alta renda) por Ano\n'
                 'Mais negativo = pobres ficaram mais abaixo do esperado que os ricos',
                 fontweight='bold')
    ax.set_xlabel('Ano'); ax.set_ylabel('Gap de resíduo (pontos)')
    ax.set_xticks(gap_res.index); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(PESQUISA / 'etapa3_gap_residuo.png', dpi=130)

    # ---- relatório ----
    pd.set_option('display.width', 160)
    print('Resíduo médio por grupo e ano:')
    print(res.round(2).to_string(index=False))
    print('\nGap de resíduo (baixa - alta) por ano  [negativo = pobres mais prejudicados]:')
    print(gap_res.round(2).to_string())
    print('\nArquivos salvos em:', PESQUISA)


if __name__ == '__main__':
    main()
