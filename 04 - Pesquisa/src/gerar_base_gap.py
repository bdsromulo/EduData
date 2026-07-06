"""
Geração da base analítica do gap de desempenho (Pergunta 3 — Rômulo).

Lê os microdados do ENEM em chunks, calcula o índice socioeconômico (pesos ABEP,
mesma metodologia do notebook do grupo) por participante CONCLUINTE do Ensino Médio
(TP_ST_CONCLUSAO == 2) e agrega por:  ano × faixa de renda × rede (pública/privada/total).

Saída: base_gap.csv — uma linha por (ano, rede, faixa), com média, desvio-padrão e N
       das notas objetivas e da redação. É o insumo enxuto para as etapas de
       estatística (DiD) e machine learning (contrafactual).

Uso:
    python gerar_base_gap.py          # processa todos os anos disponíveis (pesado)
    python gerar_base_gap.py test     # modo teste: só 2019, primeiros chunks (rápido)
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

# ===================== PARÂMETROS =====================
# CORREÇÃO DE CAMINHO (Tarefa 0): os dados ficam na pasta-mãe do Trabalho, não em H:\Meu Drive\Data
BASE_PATH = Path(r"H:\Meu Drive\Trabalho Ciência de Dados\Data")
ANOS = [2017, 2018, 2019, 2020, 2021, 2022, 2023]   # processa os que existirem
CHUNKSIZE = 120_000

# Faixas de renda ancoradas em valor ABSOLUTO do índice (largura 20), iguais às da Apresentação 1.
# Última faixa é aberta (120+). Bordas internas usadas para np.searchsorted:
FAIXA_BORDAS = [20, 40, 60, 80, 100, 120]
FAIXA_LABELS = ['0-20', '20-40', '40-60', '60-80', '80-100', '100-120', '120+']
N_FAIXAS = len(FAIXA_LABELS)

# ===================== ÍNDICE ABEP (idêntico ao notebook do grupo) =====================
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
COL_REDACAO = 'NU_NOTA_REDACAO'
COL_QUESTOES = [f'Q{i:03d}' for i in range(1, 26)]
COL_ESCOLA = 'TP_ESCOLA'  # 2 = pública, 3 = privada


def escolher_usecols(arquivo):
    cab = pd.read_csv(arquivo, sep=';', encoding='latin-1', nrows=0)
    disp = set(cab.columns)
    desejadas = COL_NOTAS + [COL_REDACAO] + COL_QUESTOES + ['TP_ST_CONCLUSAO', COL_ESCOLA]
    return [c for c in desejadas if c in disp]


def faixa_idx(indice_np):
    """Mapeia o índice contínuo para o índice da faixa (0..N_FAIXAS-1)."""
    return np.searchsorted(FAIXA_BORDAS, indice_np, side='right')


class Acumulador:
    """Acumula soma, soma de quadrados e contagem por (rede, faixa) para notas e redação."""
    def __init__(self):
        self.redes = ['total', 'publica', 'privada']
        z = lambda: np.zeros(N_FAIXAS, dtype=np.float64)
        zi = lambda: np.zeros(N_FAIXAS, dtype=np.int64)
        self.sn = {r: z() for r in self.redes}   # soma notas
        self.qn = {r: z() for r in self.redes}   # soma quadrados notas
        self.cn = {r: zi() for r in self.redes}  # count notas
        self.sr = {r: z() for r in self.redes}   # soma redação
        self.qr = {r: z() for r in self.redes}   # soma quadrados redação
        self.cr = {r: zi() for r in self.redes}  # count redação

    def add(self, fi, valor_np, rede_mask, alvo_s, alvo_q, alvo_c):
        valido = ~np.isnan(valor_np) & rede_mask
        f = fi[valido]; v = valor_np[valido]
        np.add.at(alvo_s, f, v)
        np.add.at(alvo_q, f, v * v)
        np.add.at(alvo_c, f, 1)

    def processar_chunk(self, fi, media_notas, redacao, escola):
        mask_total = np.ones(len(fi), dtype=bool)
        mask_pub = (escola == 2).to_numpy() if escola is not None else np.zeros(len(fi), bool)
        mask_priv = (escola == 3).to_numpy() if escola is not None else np.zeros(len(fi), bool)
        for rede, m in [('total', mask_total), ('publica', mask_pub), ('privada', mask_priv)]:
            self.add(fi, media_notas, m, self.sn[rede], self.qn[rede], self.cn[rede])
            self.add(fi, redacao, m, self.sr[rede], self.qr[rede], self.cr[rede])

    def linhas(self, ano):
        out = []
        for rede in self.redes:
            for f in range(N_FAIXAS):
                cn = self.cn[rede][f]; cr = self.cr[rede][f]
                mn = self.sn[rede][f] / cn if cn else np.nan
                mr = self.sr[rede][f] / cr if cr else np.nan
                sd_n = np.sqrt(max(self.qn[rede][f] / cn - mn * mn, 0.0)) if cn else np.nan
                sd_r = np.sqrt(max(self.qr[rede][f] / cr - mr * mr, 0.0)) if cr else np.nan
                out.append({
                    'ano': ano, 'rede': rede, 'faixa': FAIXA_LABELS[f],
                    'n_notas': int(cn), 'media_notas': mn, 'std_notas': sd_n,
                    'n_redacao': int(cr), 'media_redacao': mr, 'std_redacao': sd_r,
                })
        return out


def processar_ano(ano, max_chunks=None):
    arquivo = BASE_PATH / f'microdados_enem_{ano}' / 'DADOS' / f'MICRODADOS_ENEM_{ano}.csv'
    if not arquivo.exists():
        print(f'  [{ano}] AUSENTE: {arquivo}')
        return None
    usecols = escolher_usecols(arquivo)
    dtypes = {c: 'float32' for c in COL_NOTAS + [COL_REDACAO] if c in usecols}
    for q in COL_QUESTOES:
        if q in usecols:
            dtypes[q] = 'string'
    for col in ['TP_ST_CONCLUSAO', COL_ESCOLA]:
        if col in usecols:
            dtypes[col] = 'Int64'

    acc = Acumulador()
    n_total = n_conc = 0
    reader = pd.read_csv(arquivo, sep=';', encoding='latin-1', usecols=usecols,
                         dtype=dtypes, chunksize=CHUNKSIZE, low_memory=True)
    for i, chunk in enumerate(reader):
        if max_chunks is not None and i >= max_chunks:
            break
        n_total += len(chunk)
        if 'TP_ST_CONCLUSAO' in chunk.columns:
            chunk = chunk[chunk['TP_ST_CONCLUSAO'] == 2]
        n_conc += len(chunk)
        if chunk.empty:
            continue
        notas_presentes = [c for c in COL_NOTAS if c in chunk.columns]
        media_notas = chunk[notas_presentes].astype('float32').mean(axis=1).to_numpy(dtype='float64')
        redacao = chunk[COL_REDACAO].astype('float32').to_numpy(dtype='float64') \
            if COL_REDACAO in chunk.columns else np.full(len(chunk), np.nan)
        indice = np.zeros(len(chunk), dtype='float64')
        for q in COL_QUESTOES:
            if q in chunk.columns:
                indice += chunk[q].map(QUESTOES[q]).astype('float64').fillna(0.0).to_numpy()
        fi = faixa_idx(indice)
        escola = chunk[COL_ESCOLA] if COL_ESCOLA in chunk.columns else None
        # Em 2018 o INEP codificou privada como 4 (nos demais anos é 3). Normaliza 4->3.
        if escola is not None and ano == 2018:
            escola = escola.replace(4, 3)
        acc.processar_chunk(fi, media_notas, redacao, escola)
        if (i + 1) % 10 == 0:
            print(f'  [{ano}] {i + 1} chunks (~{n_total:,} linhas)...', flush=True)
    print(f'  [{ano}] OK — {n_total:,} registros, {n_conc:,} concluintes (TP_ST_CONCLUSAO==2)', flush=True)
    return acc.linhas(ano)


def main():
    modo_teste = len(sys.argv) > 1 and sys.argv[1] == 'test'
    anos = [2019] if modo_teste else ANOS
    max_chunks = 5 if modo_teste else None
    print(f'BASE_PATH = {BASE_PATH}')
    print(f'Existe? {BASE_PATH.exists()}')
    print(f'Modo: {"TESTE (2019, 5 chunks)" if modo_teste else "COMPLETO"}\n')

    linhas = []
    for ano in anos:
        print(f'Processando {ano}...', flush=True)
        r = processar_ano(ano, max_chunks=max_chunks)
        if r:
            linhas.extend(r)

    if not linhas:
        print('NENHUM dado processado — verifique caminhos.')
        return
    df = pd.DataFrame(linhas)
    saida = Path(__file__).resolve().parent.parent / ('base_gap_TESTE.csv' if modo_teste else 'base_gap.csv')
    df.to_csv(saida, index=False, encoding='utf-8')
    print(f'\nSalvo: {saida}  ({len(df)} linhas)')
    with pd.option_context('display.width', 160, 'display.max_columns', 20):
        print(df[df['rede'] == 'total'].round(1).to_string(index=False))


if __name__ == '__main__':
    main()
