"""
Contrafactual com agrupamento por CLUSTER (robustez da Pergunta 5 — Rômulo).

Igual ao modelo_contrafactual.py (Random Forest treinado em 2015-2019, resíduo
= observado - esperado), MAS os grupos não vêm da faixa ABEP — vêm de um
k-means (k=2) sobre as variáveis socioeconômicas AMPLAS + tipo de escola.

Objetivo: testar se a conclusão (pico de dano em 2020) se mantém quando os grupos
são definidos pelos dados (cluster), não por corte fixo. Se o número for parecido,
prova que a conclusão NÃO depende de como definimos rico/pobre.

Entrada: base_ml.csv
Saídas (em 04 - Pesquisa):
  - etapa3_gap_residuo_cluster.png
  - etapa3_obs_vs_esperado_cluster.png
  - etapa3_residuos_por_grupo_cluster.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split

PESQUISA = Path(__file__).resolve().parent.parent
BASE = PESQUISA / 'base_ml.csv'
COL_QUESTOES = [f'Q{i:03d}' for i in range(1, 26)]
ANOS_TREINO = [2015, 2016, 2017, 2018, 2019]
SEED = 42

# Variáveis socioeconômicas amplas (ABEP) para a clusterização + tipo de escola
PESOS = {
    'Q006': {'A': 0, 'B': 1, 'C': 2, 'D': 3, 'E': 4, 'F': 5, 'G': 6, 'H': 7, 'I': 8, 'J': 9,
             'K': 10, 'L': 11, 'M': 12, 'N': 13, 'O': 14, 'P': 15, 'Q': 16},
    'Q001': {'A': 0, 'B': 0, 'C': 1, 'D': 2, 'E': 4, 'F': 7, 'G': 8},
    'Q002': {'A': 0, 'B': 0, 'C': 1, 'D': 2, 'E': 4, 'F': 7, 'G': 8},
    'Q003': {'A': 1, 'B': 2, 'C': 3, 'D': 5, 'E': 8},
    'Q008': {'A': 0, 'B': 1, 'C': 2, 'D': 3, 'E': 4},
    'Q024': {'A': 0, 'B': 3, 'C': 6, 'D': 8, 'E': 11},
    'Q025': {'A': 0, 'B': 2},
}


def montar_features(df):
    return pd.get_dummies(df[COL_QUESTOES].astype('object').fillna('NA'),
                          columns=COL_QUESTOES, dtype='uint8')


def main():
    df = pd.read_csv(BASE, usecols=COL_QUESTOES + ['indice', 'media_notas', 'ano', 'rede'])
    df = df[df['media_notas'].notna()].reset_index(drop=True)
    print(f'Base ML: {len(df):,} linhas | anos {sorted(df.ano.unique())}')

    # ---- CLUSTER (k=2) com variáveis SES amplas + escola ----
    feat = pd.DataFrame({q: df[q].map(PESOS[q]).astype('float64').fillna(0.0) for q in PESOS})
    feat['Escola_priv'] = (df['rede'] == 'privada').astype('float64')
    Xc = StandardScaler().fit_transform(feat.to_numpy())
    rng = np.random.default_rng(SEED)
    fit_idx = rng.choice(len(Xc), size=min(400000, len(Xc)), replace=False)
    km = KMeans(n_clusters=2, n_init=10, random_state=SEED).fit(Xc[fit_idx])
    cl = km.predict(Xc)
    # ordenar: cluster com menor índice ABEP -> "Baixa renda"
    medias = pd.Series(df['indice'].to_numpy()).groupby(cl).mean()
    pobre = int(medias.idxmin())
    df['grupo'] = np.where(cl == pobre, 'Baixa renda (cluster+escola)', 'Alta renda (cluster+escola)')
    print('Tamanho dos clusters:')
    print(df['grupo'].value_counts().to_string())

    # ---- RANDOM FOREST contrafactual ----
    X_all = montar_features(df)
    y_all = df['media_notas'].to_numpy()
    mask_tr = df['ano'].isin(ANOS_TREINO).to_numpy()
    Xtr, Xval, ytr, yval = train_test_split(X_all[mask_tr], y_all[mask_tr],
                                            test_size=0.2, random_state=SEED)
    modelo = RandomForestRegressor(n_estimators=120, min_samples_leaf=50,
                                   max_features='sqrt', n_jobs=-1, random_state=SEED)
    modelo.fit(Xtr, ytr)
    print(f'\nValidacao: R2={r2_score(yval, modelo.predict(Xval)):.4f} '
          f'MAE={mean_absolute_error(yval, modelo.predict(Xval)):.2f}')

    modelo.fit(X_all[mask_tr], y_all[mask_tr])
    df['nota_prevista'] = modelo.predict(X_all)
    df['residuo'] = df['media_notas'] - df['nota_prevista']

    res = (df.groupby(['ano', 'grupo'])['residuo']
           .agg(['mean', 'std', 'count']).reset_index())
    res['se'] = res['std'] / np.sqrt(res['count'])
    res.to_csv(PESQUISA / 'etapa3_residuos_por_grupo_cluster.csv', index=False)
    piv = res.pivot(index='ano', columns='grupo', values='mean')
    gap_res = piv['Baixa renda (cluster+escola)'] - piv['Alta renda (cluster+escola)']

    # ---- plot gap de resíduo (linha única) ----
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(gap_res.index, gap_res.values, marker='o', lw=2.8, color='#6a3d9a')
    ax.axhline(0, color='black', lw=1, ls='--', alpha=0.6)
    ax.axvspan(2019.5, 2021.5, alpha=0.10, color='red', label='Pandemia')
    for ano, v in gap_res.items():
        ax.annotate(f'{v:.1f}', (ano, v), textcoords='offset points', xytext=(0, 8),
                    ha='center', fontsize=9)
    ax.set_title('Gap de Resíduo por Ano — grupos por CLUSTER (SES + escola)\n'
                 'Pobres − Ricos (pontos ENEM); mais negativo = pobres mais prejudicados',
                 fontweight='bold')
    ax.set_xlabel('Ano'); ax.set_ylabel('Gap de resíduo (pontos ENEM)')
    ax.set_xticks(gap_res.index); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(PESQUISA / 'etapa3_gap_residuo_cluster.png', dpi=130)

    # ---- plot observado vs esperado ----
    oe = df.groupby(['ano', 'grupo']).agg(observado=('media_notas', 'mean'),
                                          esperado=('nota_prevista', 'mean')).reset_index()
    cores = {'Baixa renda (cluster+escola)': '#d73027', 'Alta renda (cluster+escola)': '#1a9850'}
    fig, ax = plt.subplots(figsize=(11, 6.5))
    for grupo, g in oe.groupby('grupo'):
        c = cores[grupo]
        ax.plot(g['ano'], g['esperado'], lw=2, ls='--', color=c, alpha=0.7,
                marker='o', mfc='white', label=f'{grupo} — ESPERADO')
        ax.plot(g['ano'], g['observado'], lw=2.5, color=c, marker='o',
                label=f'{grupo} — OBSERVADO')
    ax.axvspan(2019.5, 2021.5, alpha=0.10, color='red', label='Pandemia')
    ax.set_title('Observado vs Esperado por Cluster (SES + escola)', fontweight='bold')
    ax.set_xlabel('Ano'); ax.set_ylabel('Nota média'); ax.set_xticks(sorted(df.ano.unique()))
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(PESQUISA / 'etapa3_obs_vs_esperado_cluster.png', dpi=130)

    # ---- relatório ----
    pd.set_option('display.width', 160)
    print('\nGap de resíduo (baixa - alta) por CLUSTER+escola:')
    print(gap_res.round(2).to_string())
    print('\nArquivos salvos em:', PESQUISA)


if __name__ == '__main__':
    main()
