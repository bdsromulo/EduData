"""
Extração de base INDIVIDUAL para o modelo contrafactual (Pergunta 3 — Rômulo / Tarefa 3 ML).

Diferente de gerar_base_gap.py (que agrega), aqui guardamos UMA LINHA POR ALUNO
(amostra aleatória), pois o ML precisa de dados individuais.

Para cada ano disponível, lê microdados em chunks, filtra concluintes do EM
(TP_ST_CONCLUSAO == 2), calcula índice ABEP + faixa + rede, e guarda uma
amostra aleatória de ALVO_POR_ANO alunos com as 25 questões cruas (one-hot
depois no modelo) e a nota média.

Saída: base_ml.csv  (~ALVO_POR_ANO × n_anos linhas)
Colunas: ano, rede, indice, faixa, media_notas, Q001..Q025

Uso:
    python gerar_base_ml.py          # todos os anos disponíveis
    python gerar_base_ml.py test     # só 2019, poucos chunks
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

BASE_PATH = Path(r"H:\Meu Drive\Trabalho Ciência de Dados\Data")
ANOS = [2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023]
CHUNKSIZE = 120_000
ALVO_POR_ANO = 300_000
SEED = 42

FAIXA_BORDAS = [20, 40, 60, 80, 100, 120]
FAIXA_LABELS = ['0-20', '20-40', '40-60', '60-80', '80-100', '100-120', '120+']

QUESTOES = {
    'Q001': {'A': 0, 'B': 0, 'C': 1, 'D': 2, 'E': 4, 'F': 7, 'G': 8},
    'Q002': {'A': 0, 'B': 0, 'C': 1, 'D': 2, 'E': 4, 'F': 7, 'G': 8},
    'Q003': {'A': 1, 'B': 2, 'C': 3, 'D': 5, 'E': 8},
    'Q004': {'A': 1, 'B': 2, 'C': 3, 'D': 5, 'E': 8},
    'Q005': {str(i): (10 / i if i > 0 else 0) for i in range(1, 21)},
    'Q006': {'A': 0, 'B': 1, 'C': 2, 'D': 3, 'E': 4, 'F': 5, 'G': 6, 'H': 7, 'I': 8, 'J': 9,
             'K': 10, 'L': 11, 'M': 12, 'N': 13, 'O': 14, 'P': 15, 'Q': 16},
    'Q007': {'A': 0, 'B': 2, 'C': 4, 'D': 6},
    'Q008': {'A': 0, 'B': 1, 'C': 2, 'D': 3, 'E': 4},
    'Q009': {'A': 0, 'B': 3, 'C': 7, 'D': 10, 'E': 14},
    'Q010': {'A': 0, 'B': 3, 'C': 7, 'D': 10, 'E': 14},
    'Q011': {'A': 0, 'B': 1, 'C': 3, 'D': 3, 'E': 3},
    'Q012': {'A': 0, 'B': 2, 'C': 3, 'D': 5, 'E': 5},
    'Q013': {'A': 0, 'B': 2, 'C': 4, 'D': 6, 'E': 6},
    'Q014': {'A': 0, 'B': 2, 'C': 4, 'D': 6, 'E': 6},
    'Q015': {'A': 0, 'B': 2, 'C': 2, 'D': 2, 'E': 2},
    'Q016': {'A': 0, 'B': 2, 'C': 4, 'D': 4, 'E': 4},
    'Q017': {'A': 0, 'B': 3, 'C': 6, 'D': 6, 'E': 6},
    'Q018': {'A': 0, 'B': 2},
    'Q019': {'A': 0, 'B': 3, 'C': 6, 'D': 6, 'E': 6},
    'Q020': {'A': 0, 'B': 2},
    'Q021': {'A': 0, 'B': 2},
    'Q022': {'A': 0, 'B': 3, 'C': 6, 'D': 6, 'E': 6},
    'Q023': {'A': 0, 'B': 1},
    'Q024': {'A': 0, 'B': 3, 'C': 6, 'D': 8, 'E': 11},
    'Q025': {'A': 0, 'B': 2},
}
COL_NOTAS = ['NU_NOTA_CN', 'NU_NOTA_CH', 'NU_NOTA_LC', 'NU_NOTA_MT']
COL_QUESTOES = [f'Q{i:03d}' for i in range(1, 26)]
COL_ESCOLA = 'TP_ESCOLA'


def usecols_do_arquivo(arquivo):
    cab = pd.read_csv(arquivo, sep=';', encoding='latin-1', nrows=0)
    disp = set(cab.columns)
    desejadas = COL_NOTAS + COL_QUESTOES + ['TP_ST_CONCLUSAO', COL_ESCOLA]
    return [c for c in desejadas if c in disp]


def processar_ano(ano, rng, max_chunks=None):
    arquivo = BASE_PATH / f'microdados_enem_{ano}' / 'DADOS' / f'MICRODADOS_ENEM_{ano}.csv'
    if not arquivo.exists():
        print(f'  [{ano}] AUSENTE: {arquivo}', flush=True)
        return None
    usecols = usecols_do_arquivo(arquivo)
    dtypes = {c: 'float32' for c in COL_NOTAS if c in usecols}
    for q in COL_QUESTOES:
        if q in usecols:
            dtypes[q] = 'string'
    for c in ['TP_ST_CONCLUSAO', COL_ESCOLA]:
        if c in usecols:
            dtypes[c] = 'Int64'

    coletados = []
    n_conc = 0
    # Fração de amostragem estimada: alvo / concluintes esperados (~1.4M) com folga
    frac = min(1.0, ALVO_POR_ANO / 1_300_000 * 1.15)
    reader = pd.read_csv(arquivo, sep=';', encoding='latin-1', usecols=usecols,
                         dtype=dtypes, chunksize=CHUNKSIZE, low_memory=True)
    for i, chunk in enumerate(reader):
        if max_chunks is not None and i >= max_chunks:
            break
        if 'TP_ST_CONCLUSAO' in chunk.columns:
            chunk = chunk[chunk['TP_ST_CONCLUSAO'] == 2]
        if chunk.empty:
            continue
        n_conc += len(chunk)
        # amostragem por chunk
        mask = rng.random(len(chunk)) < frac
        chunk = chunk[mask]
        if chunk.empty:
            continue
        notas = [c for c in COL_NOTAS if c in chunk.columns]
        media = chunk[notas].astype('float32').mean(axis=1)
        indice = np.zeros(len(chunk), dtype='float64')
        for q in COL_QUESTOES:
            if q in chunk.columns:
                indice += chunk[q].map(QUESTOES[q]).astype('float64').fillna(0.0).to_numpy()
        faixa_i = np.searchsorted(FAIXA_BORDAS, indice, side='right')
        escola = chunk[COL_ESCOLA] if COL_ESCOLA in chunk.columns else None
        # Alguns anos (2015, 2017, 2018) codificam privada como 4 -> normaliza 4->3 sempre.
        if escola is not None:
            escola = escola.replace(4, 3)
        rede = np.where(escola.eq(2).to_numpy(), 'publica',
                        np.where(escola.eq(3).to_numpy(), 'privada', 'outra')) \
            if escola is not None else np.full(len(chunk), 'outra')

        out = pd.DataFrame({'ano': ano, 'rede': rede, 'indice': indice,
                            'faixa': [FAIXA_LABELS[k] for k in faixa_i],
                            'media_notas': media.to_numpy(dtype='float64')})
        for q in COL_QUESTOES:
            out[q] = chunk[q].to_numpy() if q in chunk.columns else pd.NA
        out = out[~out['media_notas'].isna()]
        coletados.append(out)

    if not coletados:
        return None
    df = pd.concat(coletados, ignore_index=True)
    if len(df) > ALVO_POR_ANO:
        df = df.sample(n=ALVO_POR_ANO, random_state=SEED).reset_index(drop=True)
    print(f'  [{ano}] OK — {n_conc:,} concluintes, amostra final {len(df):,}', flush=True)
    return df


def main():
    modo_teste = len(sys.argv) > 1 and sys.argv[1] == 'test'
    anos = [2019] if modo_teste else ANOS
    max_chunks = 5 if modo_teste else None
    rng = np.random.default_rng(SEED)
    print(f'BASE_PATH = {BASE_PATH} (existe? {BASE_PATH.exists()})')
    print(f'Modo: {"TESTE" if modo_teste else "COMPLETO"} | alvo/ano = {ALVO_POR_ANO:,}\n')

    partes = []
    for ano in anos:
        print(f'Processando {ano}...', flush=True)
        d = processar_ano(ano, rng, max_chunks=max_chunks)
        if d is not None:
            partes.append(d)
    if not partes:
        print('NENHUM dado processado.')
        return
    base = pd.concat(partes, ignore_index=True)
    saida = Path(__file__).resolve().parent.parent / ('base_ml_TESTE.csv' if modo_teste else 'base_ml.csv')
    base.to_csv(saida, index=False, encoding='utf-8')
    print(f'\nSalvo: {saida}  ({len(base):,} linhas, {base.shape[1]} colunas)')
    print(base.groupby('ano').size().to_string())


if __name__ == '__main__':
    main()
