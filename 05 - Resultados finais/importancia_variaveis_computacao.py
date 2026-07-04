import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import os
import gc
import warnings
warnings.filterwarnings('ignore')

base_dir = r"c:\Users\cjean\Documents\Ciência de Dados\enem_concluintes"
arquivo_dados = os.path.join(base_dir, 'event_study_master.csv')

# 1. REGRAS DO SISU
sisu_all = pd.read_csv(os.path.join(base_dir, 'sisu_utfpr_curitiba_all.csv'))
eng = sisu_all[sisu_all['nome_curso'].str.contains('ENGENHARIA DA COMPUTA', case=False, na=False)]

regras_ano = {}
for ano in eng['ano'].unique():
    a_df = eng[eng['ano'] == ano]
    if a_df.empty: continue
    nc = a_df['nota_corte'].mean()
    p_l = a_df['peso_l'].mean() if pd.notna(a_df['peso_l'].mean()) else 1.0
    p_ch = a_df['peso_ch'].mean() if pd.notna(a_df['peso_ch'].mean()) else 1.0
    p_cn = a_df['peso_cn'].mean() if pd.notna(a_df['peso_cn'].mean()) else 2.0
    p_m = a_df['peso_m'].mean() if pd.notna(a_df['peso_m'].mean()) else 4.0
    p_r = a_df['peso_r'].mean() if pd.notna(a_df['peso_r'].mean()) else 1.0
    regras_ano[ano] = {'nc': nc, 'pesos': [p_cn, p_ch, p_l, p_m, p_r], 'sum_p': p_l+p_ch+p_cn+p_m+p_r}

N_POR_ANO = 30000

# Gera Q001 até Q025
colunas_candidatas = [f'Q{str(i).zfill(3)}' for i in range(1, 26)] + ['TP_ESCOLA', 'TP_DEPENDENCIA_ADM_ESC', 'TP_FAIXA_ETARIA', 'TP_SEXO']
colunas_necessarias = colunas_candidatas + [
    'NU_ANO', 'TP_STATUS_REDACAO', 'NU_NOTA_REDACAO', 'NU_NOTA_CN', 'NU_NOTA_CH', 'NU_NOTA_LC', 'NU_NOTA_MT', 'SG_UF_ESC'
]

df_raw = pd.read_csv(arquivo_dados, sep=';', usecols=lambda c: c in colunas_necessarias)
df_raw = df_raw[(df_raw['TP_STATUS_REDACAO'] == 1.0) & df_raw['NU_NOTA_REDACAO'].notnull() & df_raw['NU_NOTA_CN'].notnull() & df_raw['NU_NOTA_CH'].notnull() & df_raw['NU_NOTA_LC'].notnull() & df_raw['NU_NOTA_MT'].notnull()].copy()

amostras = []
for ano in sorted(df_raw['NU_ANO'].dropna().unique()):
    if ano not in regras_ano: continue
    df_ano = df_raw[df_raw['NU_ANO'] == ano].copy()
    
    r = regras_ano[ano]
    df_ano['NOTA_SISU'] = (df_ano['NU_NOTA_CN']*r['pesos'][0] + df_ano['NU_NOTA_CH']*r['pesos'][1] + df_ano['NU_NOTA_LC']*r['pesos'][2] + df_ano['NU_NOTA_MT']*r['pesos'][3] + df_ano['NU_NOTA_REDACAO']*r['pesos'][4]) / r['sum_p']
    df_ano['Abaixo_Corte'] = (df_ano['NOTA_SISU'] < r['nc']).astype(int)
    
    if len(df_ano) > N_POR_ANO:
        df_ano = df_ano.sample(N_POR_ANO, random_state=42)
    amostras.append(df_ano)

df = pd.concat(amostras, ignore_index=True)
del df_raw
gc.collect()

cols_ordinais_letra = [f'Q{str(i).zfill(3)}' for i in range(1, 26) if f'Q{str(i).zfill(3)}' not in ['Q005']]
def letra_para_ordinal(serie):
    return serie.astype(str).str.strip().str.upper().apply(
        lambda x: ord(x[0]) - ord('A') if len(x) == 1 and x.isalpha() else np.nan
    )
for col in cols_ordinais_letra:
    if col in df.columns:
        df[col + '_num'] = letra_para_ordinal(df[col])

df['Q005_num'] = pd.to_numeric(df['Q005'], errors='coerce')
df['TP_ESCOLA_num'] = pd.to_numeric(df['TP_ESCOLA'], errors='coerce')
df['TP_DEPENDENCIA_ADM_ESC_num'] = pd.to_numeric(df.get('TP_DEPENDENCIA_ADM_ESC'), errors='coerce')
df['TP_FAIXA_ETARIA_num'] = pd.to_numeric(df.get('TP_FAIXA_ETARIA'), errors='coerce')
df['TP_SEXO_num'] = df['TP_SEXO'].map({'M': 0, 'F': 1})

features_dict = {f'Q{str(i).zfill(3)}': f'Q{str(i).zfill(3)}_num' for i in range(1, 26)}
features_dict.update({
    'Escola': 'TP_ESCOLA_num',
    'Dep. Adm.': 'TP_DEPENDENCIA_ADM_ESC_num',
    'Faixa Etária': 'TP_FAIXA_ETARIA_num',
    'Sexo': 'TP_SEXO_num'
})
features_validas = {nome: col for nome, col in features_dict.items() if col in df.columns and df[col].notna().sum() > 0}
cols_modelo = list(features_validas.values())
nome_para_col = {v: k for k, v in features_validas.items()}

df_modelo = df.dropna(subset=cols_modelo + ['NOTA_SISU', 'Abaixo_Corte', 'NU_ANO']).copy()
df_modelo['Y_z'] = df_modelo.groupby('NU_ANO')['NOTA_SISU'].transform(lambda x: (x - x.mean()) / x.std())

scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(df_modelo[cols_modelo]), columns=cols_modelo, index=df_modelo.index)
df_log = X_scaled.copy()
df_log['Abaixo_Corte'] = df_modelo['Abaixo_Corte'].values

# LOGÍSTICA
importancias_por_ano_log = []
for ano in sorted(df_modelo['NU_ANO'].unique()):
    df_ano_log = df_log[df_modelo['NU_ANO'] == ano]
    formula_log = "Abaixo_Corte ~ " + " + ".join(cols_modelo)
    try:
        mod_ano = smf.logit(formula_log, data=df_ano_log).fit(disp=0)
        coefs = mod_ano.params.drop('Intercept').abs()
        linha_log = {'Ano': int(ano)}
        for col in cols_modelo:
            linha_log[nome_para_col[col]] = coefs[col]
        importancias_por_ano_log.append(linha_log)
    except Exception as e:
        pass

df_imp_ano_log = pd.DataFrame(importancias_por_ano_log).set_index('Ano')
df_imp_ano_log.to_csv(os.path.join(base_dir, 'Apresentacao_Final', 'Resultados_Brutos_Logistica_Computacao.csv'))

media_pre_log = df_imp_ano_log.loc[[a for a in [2017, 2018, 2019] if a in df_imp_ano_log.index]].mean()
media_pandemia_log = df_imp_ano_log.loc[[a for a in [2020, 2021] if a in df_imp_ano_log.index]].mean()
elegveis_log = media_pre_log.index
variacao_relativa_log = ((media_pandemia_log[elegveis_log] - media_pre_log[elegveis_log]) / media_pre_log[elegveis_log]).abs()

df_resumo_log = pd.DataFrame({
    'Importância Média (Pré-Pandemia)': media_pre_log[elegveis_log],
    'Importância Média (Pandemia)': media_pandemia_log[elegveis_log],
    'Variação Relativa (%)': variacao_relativa_log * 100
}).sort_values('Variação Relativa (%)', ascending=False)

df_resumo_log.round(2).to_markdown(os.path.join(base_dir, 'Apresentacao_Final', 'Tabela_Logistica_Computacao_Completa.md'))

# RANDOM FOREST
importancias_por_ano_rf = []
for ano in sorted(df_modelo['NU_ANO'].unique()):
    df_ano = df_modelo[df_modelo['NU_ANO'] == ano]
    X_ano = df_ano[cols_modelo]
    y_ano = df_ano['Y_z']
    rf_ano = RandomForestRegressor(n_estimators=50, max_depth=10, random_state=42, n_jobs=-1)
    rf_ano.fit(X_ano, y_ano)
    linha_rf = {'Ano': int(ano)}
    for col in cols_modelo:
        linha_rf[nome_para_col[col]] = rf_ano.feature_importances_[cols_modelo.index(col)]
    importancias_por_ano_rf.append(linha_rf)

df_imp_ano_rf = pd.DataFrame(importancias_por_ano_rf).set_index('Ano')
df_imp_ano_rf.to_csv(os.path.join(base_dir, 'Apresentacao_Final', 'Resultados_Brutos_RandomForest_Computacao.csv'))

media_pre_rf = df_imp_ano_rf.loc[[a for a in [2017, 2018, 2019] if a in df_imp_ano_rf.index]].mean()
media_pandemia_rf = df_imp_ano_rf.loc[[a for a in [2020, 2021] if a in df_imp_ano_rf.index]].mean()
elegveis_rf = media_pre_rf.index
variacao_relativa_rf = ((media_pandemia_rf[elegveis_rf] - media_pre_rf[elegveis_rf]) / media_pre_rf[elegveis_rf]).abs()

df_resumo_rf = pd.DataFrame({
    'Importância Média (Pré-Pandemia)': media_pre_rf[elegveis_rf],
    'Importância Média (Pandemia)': media_pandemia_rf[elegveis_rf],
    'Variação Relativa (%)': variacao_relativa_rf * 100
}).sort_values('Variação Relativa (%)', ascending=False)

df_resumo_rf.round(2).to_markdown(os.path.join(base_dir, 'Apresentacao_Final', 'Tabela_RandomForest_Computacao_Completa.md'))
