"""
Clusterização socioeconômica (Pergunta 5 / Rômulo) — método de ML do material (aula 05c).

Em vez de impor faixas fixas do índice ABEP, deixa os DADOS definirem os grupos
socioeconômicos naturais, via k-means, usando as variáveis mais discriminantes
(renda, escolaridade dos pais, computador, internet, banheiros, ocupação do pai).
Conjunto AMPLO (não só tecnologia) para não sobrepor o recorte do colega.

Faz:
  1. Seleção de k (elbow + silhouette).
  2. k-means final; perfila cada cluster (médias das variáveis + índice ABEP + nota + tamanho).
  3. Concordância cluster × faixa ABEP (o agrupamento atual se sustenta?).

Entrada: base_ml.csv
Saídas (em 04 - Pesquisa):
  - cluster_selecao_k.png         (elbow + silhouette)
  - cluster_perfil.csv            (perfil de cada cluster)
  - cluster_nota_por_cluster.png  (nota média por cluster, ordenado por SES)
  - cluster_concordancia.csv      (cross-tab cluster × faixa ABEP)
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

PESQUISA = Path(__file__).resolve().parent.parent
BASE = PESQUISA / 'base_ml.csv'
SEED = 42
# 'escola' como argumento inclui TP_ESCOLA (rede privada=1) entre as variáveis e salva com sufixo.
INCLUI_ESCOLA = 'escola' in sys.argv
SUF = '_escola' if INCLUI_ESCOLA else ''

# Variáveis socioeconômicas AMPLAS + pesos ABEP (escala socioeconômica de cada uma)
PESOS = {
    'Q006': {'A': 0, 'B': 1, 'C': 2, 'D': 3, 'E': 4, 'F': 5, 'G': 6, 'H': 7, 'I': 8, 'J': 9,
             'K': 10, 'L': 11, 'M': 12, 'N': 13, 'O': 14, 'P': 15, 'Q': 16},   # renda
    'Q001': {'A': 0, 'B': 0, 'C': 1, 'D': 2, 'E': 4, 'F': 7, 'G': 8},          # escolaridade pai
    'Q002': {'A': 0, 'B': 0, 'C': 1, 'D': 2, 'E': 4, 'F': 7, 'G': 8},          # escolaridade mãe
    'Q003': {'A': 1, 'B': 2, 'C': 3, 'D': 5, 'E': 8},                          # ocupação pai
    'Q008': {'A': 0, 'B': 1, 'C': 2, 'D': 3, 'E': 4},                          # banheiros
    'Q024': {'A': 0, 'B': 3, 'C': 6, 'D': 8, 'E': 11},                         # computador
    'Q025': {'A': 0, 'B': 2},                                                  # internet
}
ROTULO = {'Q006': 'Renda', 'Q001': 'Esc.Pai', 'Q002': 'Esc.Mae', 'Q003': 'Ocup.Pai',
          'Q008': 'Banheiros', 'Q024': 'Computador', 'Q025': 'Internet'}
QS = list(PESOS.keys())


def main():
    df = pd.read_csv(BASE, usecols=QS + ['indice', 'faixa', 'media_notas', 'rede'])
    df = df[df['media_notas'].notna()].reset_index(drop=True)

    # matriz de features: cada Q vira seu valor ABEP
    feat = pd.DataFrame({q: df[q].map(PESOS[q]).astype('float64').fillna(0.0) for q in QS})
    if INCLUI_ESCOLA:
        # rede privada=1, caso contrário 0 (pública/não informado)
        feat['Escola_priv'] = (df['rede'] == 'privada').astype('float64')
    X = StandardScaler().fit_transform(feat.to_numpy())
    print(f'Base: {len(df):,} alunos | {feat.shape[1]} variáveis '
          f'({"COM" if INCLUI_ESCOLA else "SEM"} tipo de escola)')

    # ---- seleção de k (amostra para velocidade) ----
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(X), size=min(30000, len(X)), replace=False)
    Xs = X[idx]
    ks = range(2, 7)
    inercias, silhs = [], []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Xs)
        inercias.append(km.inertia_)
        silhs.append(silhouette_score(Xs, km.labels_, sample_size=10000, random_state=SEED))
        print(f'  k={k}: inercia={km.inertia_:,.0f}  silhouette={silhs[-1]:.3f}')
    k_otimo = list(ks)[int(np.argmax(silhs))]
    print(f'\nk ótimo (maior silhouette) = {k_otimo}')

    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    ax[0].plot(list(ks), inercias, marker='o'); ax[0].set_title('Elbow (inércia)')
    ax[0].set_xlabel('k'); ax[0].set_ylabel('inércia'); ax[0].grid(alpha=0.3)
    ax[1].plot(list(ks), silhs, marker='s', color='#b2182b'); ax[1].set_title('Silhouette (maior = melhor)')
    ax[1].set_xlabel('k'); ax[1].set_ylabel('silhouette'); ax[1].grid(alpha=0.3)
    ax[1].axvline(k_otimo, ls='--', color='gray')
    fig.suptitle('Seleção do número de clusters (k-means)', fontweight='bold')
    fig.tight_layout(); fig.savefig(PESQUISA / f'cluster_selecao_k{SUF}.png', dpi=130)

    # ---- k-means final (fit em amostra grande, prediz em todos) ----
    fit_idx = rng.choice(len(X), size=min(400000, len(X)), replace=False)
    km = KMeans(n_clusters=k_otimo, n_init=10, random_state=SEED).fit(X[fit_idx])
    df['cluster'] = km.predict(X)

    # ordenar clusters por índice ABEP médio (0 = mais pobre)
    ordem = df.groupby('cluster')['indice'].mean().sort_values().index.tolist()
    remap = {c: i for i, c in enumerate(ordem)}
    df['cluster'] = df['cluster'].map(remap)

    # ---- perfil dos clusters ----
    perfil = df.groupby('cluster').agg(
        n=('media_notas', 'size'), indice_abep=('indice', 'mean'),
        nota=('media_notas', 'mean'),
        **{ROTULO[q]: (q, lambda s, q=q: s.map(PESOS[q]).mean()) for q in QS}
    ).round(2)
    perfil['%'] = (perfil['n'] / perfil['n'].sum() * 100).round(1)
    perfil['%priv'] = (df.assign(p=(df['rede'] == 'privada'))
                       .groupby('cluster')['p'].mean() * 100).round(1)
    perfil.to_csv(PESQUISA / f'cluster_perfil{SUF}.csv')

    # ---- concordância cluster × faixa ABEP ----
    conc = pd.crosstab(df['cluster'], df['faixa'], normalize='index').round(3) * 100
    conc.to_csv(PESQUISA / f'cluster_concordancia{SUF}.csv')

    # ---- plot nota por cluster ----
    fig, ax = plt.subplots(figsize=(9, 5.5))
    cores = plt.cm.viridis(np.linspace(0.1, 0.9, k_otimo))
    ax.bar(perfil.index.astype(str), perfil['nota'], color=cores)
    for i, (idx_c, row) in enumerate(perfil.iterrows()):
        ax.annotate(f"{row['nota']:.0f}\n({row['%']}%)", (i, row['nota']),
                    ha='center', va='bottom', fontsize=9)
    ax.set_title(f'Nota Média por Cluster Socioeconômico (k={k_otimo})\n'
                 'Clusters ordenados do mais pobre (0) ao mais rico', fontweight='bold')
    ax.set_xlabel('Cluster (0 = menor SES)'); ax.set_ylabel('Nota média')
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout(); fig.savefig(PESQUISA / f'cluster_nota_por_cluster{SUF}.png', dpi=130)

    # ---- relatório ----
    pd.set_option('display.width', 180, 'display.max_columns', 20)
    print('\n===== PERFIL DOS CLUSTERS (ordenados por SES) =====')
    print(perfil.to_string())
    print('\n===== CONCORDÂNCIA cluster × faixa ABEP (% da linha) =====')
    print(conc.to_string())
    print('\nArquivos salvos em:', PESQUISA)


if __name__ == '__main__':
    main()
