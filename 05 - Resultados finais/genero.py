import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
import scipy.stats as stats
import os
import gc
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("DYNAMIC EVENT STUDY: THE PANDEMIC GENDER GAP (2017-2023)")
print("="*80)

base_dir = r"c:\Users\cjean\Documents\Ciência de Dados\enem_concluintes"
arquivo_dados = os.path.join(base_dir, 'event_study_master.csv')
out_dir = os.path.join(base_dir, 'Apresentacao_Final')

# LEITURA E LIMPEZA
print("1/8. Carregando dados e aplicando limpeza (Filtros de Presença e Status)...")

# Leitura em chunks se for muito grande, ou carregando colunas alvo
cols = [
    'NU_ANO', 'TP_SEXO', 'Q005', 'Q006', 'Q001', 'Q002', 'TP_ESCOLA', 'SG_UF_ESC',
    'TP_STATUS_REDACAO', 'NU_NOTA_REDACAO', 'NU_NOTA_MT', 'NU_NOTA_CN', 'NU_NOTA_CH', 'NU_NOTA_LC',
    'TP_PRESENCA_MT', 'TP_PRESENCA_CN', 'TP_PRESENCA_CH', 'TP_PRESENCA_LC'
]

df = pd.read_csv(arquivo_dados, sep=';', usecols=cols)

# Limpeza Q005
df['Q005'] = pd.to_numeric(df['Q005'], errors='coerce')
# Regra do Boxplot (1.5 IQR)
Q1 = df['Q005'].quantile(0.25)
Q3 = df['Q005'].quantile(0.75)
IQR = Q3 - Q1
upper_bound = Q3 + 1.5 * IQR
df = df[df['Q005'] <= upper_bound]

# Limpeza controles
controles = ['Q001', 'Q002', 'Q006', 'TP_ESCOLA', 'SG_UF_ESC', 'TP_SEXO', 'NU_ANO']
df = df.dropna(subset=controles + ['Q005'])

df['ANO_cat'] = df['NU_ANO'].astype(int)

# GERAR BASES E PADRONIZAR (Z-SCORE)
print("3/8. Criando 3 bases de disciplinas (Redação, MT, Objetivas) e aplicando Z-Scores...")

# Base 1: Redação
df_redacao = df[(df['TP_STATUS_REDACAO'] == 1.0) & (df['NU_NOTA_REDACAO'].notnull())].copy()
df_redacao['Y_z'] = (df_redacao['NU_NOTA_REDACAO'] - df_redacao['NU_NOTA_REDACAO'].mean()) / df_redacao['NU_NOTA_REDACAO'].std()

# Base 2: Matemática
df_mt = df[(df['TP_PRESENCA_MT'] == 1.0) & (df['NU_NOTA_MT'].notnull())].copy()
df_mt['Y_z'] = (df_mt['NU_NOTA_MT'] - df_mt['NU_NOTA_MT'].mean()) / df_mt['NU_NOTA_MT'].std()

# Base 3: Objetivas (CN, CH, LC, MT)
df_obj_raw = df[(df['TP_PRESENCA_CN'] == 1.0) & (df['TP_PRESENCA_CH'] == 1.0) & (df['TP_PRESENCA_LC'] == 1.0) & (df['TP_PRESENCA_MT'] == 1.0)].copy()
df_obj_raw = df_obj_raw.dropna(subset=['NU_NOTA_CN', 'NU_NOTA_CH', 'NU_NOTA_LC', 'NU_NOTA_MT'])
df_obj_raw['NU_NOTA_OBJETIVAS'] = df_obj_raw[['NU_NOTA_CN', 'NU_NOTA_CH', 'NU_NOTA_LC', 'NU_NOTA_MT']].mean(axis=1)
df_obj = df_obj_raw.copy()
df_obj['Y_z'] = (df_obj['NU_NOTA_OBJETIVAS'] - df_obj['NU_NOTA_OBJETIVAS'].mean()) / df_obj['NU_NOTA_OBJETIVAS'].std()

del df, df_obj_raw
gc.collect()

# EXPLORATÓRIA
print("4/8. Gerando análise descritiva e Gráfico de Linhas por Lotação...")

def cat_familia(x):
    if x <= 3: return '1_Pequena(1-3)'
    elif x <= 5: return '2_Média(4-5)'
    else: return '3_Superlotada(6+)'

df_redacao['Cat_Fam'] = df_redacao['Q005'].apply(cat_familia)
desc_red = df_redacao.groupby(['ANO_cat', 'TP_SEXO', 'Cat_Fam'])['NU_NOTA_REDACAO'].mean().unstack(level=[1,2])

# Plot Descritiva Redação
plt.figure(figsize=(12, 6))
cores_m = ['#add8e6', '#1f77b4', '#00008b'] # Tons azul (M)
cores_f = ['#ffb6c1', '#e63946', '#8b0000'] # Tons vermelho (F)

for i, col in enumerate(desc_red['M'].columns):
    plt.plot(desc_red.index, desc_red['M'][col], label=f"M - {col}", color=cores_m[i], linestyle='--')
for i, col in enumerate(desc_red['F'].columns):
    plt.plot(desc_red.index, desc_red['F'][col], label=f"F - {col}", color=cores_f[i], linewidth=2)

plt.axvline(2019, color='gray', linestyle=':', alpha=0.5, label='Pré-Pandemia')
plt.axvline(2021, color='black', linestyle=':', label='Pico Pandêmico')
plt.title("Evolução Bruta: Nota Média de Redação por Ano, Sexo e Tamanho da Família")
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "Passo4_Descritiva_Redacao.png"), dpi=300)
plt.close()

# Teste t Ano a Ano (Redação) Média vs Superlotada para Meninas
print(" -> Testes-T anuais para meninas (Pequena vs Superlotada) na Redação:")
for ano in df_redacao['ANO_cat'].unique():
    f_peq = df_redacao[(df_redacao['ANO_cat'] == ano) & (df_redacao['TP_SEXO'] == 'F') & (df_redacao['Cat_Fam'] == '1_Pequena(1-3)')]['NU_NOTA_REDACAO']
    f_lota = df_redacao[(df_redacao['ANO_cat'] == ano) & (df_redacao['TP_SEXO'] == 'F') & (df_redacao['Cat_Fam'] == '3_Superlotada(6+)')]['NU_NOTA_REDACAO']
    t_stat, p_val = stats.ttest_ind(f_peq, f_lota, equal_var=False)
    print(f"    Ano {ano}: Dif = {f_peq.mean() - f_lota.mean():.1f} pontos | p-val: {p_val:.4f}")

# RANDOM FOREST ANUAL EXPLORATÓRIO
print("5/8. Random Forest Anual: Mapeando Importância das Variáveis (Amostragem de 30k por ano)...")
importances_list = []
le_sexo = LabelEncoder()

features = ['Q005', 'Q006_num', 'TP_ESCOLA', 'Q001_num']
# Pre-processamento rápido para RF
df_redacao['Q006_num'] = df_redacao['Q006'].apply(lambda x: ord(str(x)[0]) if pd.notnull(x) else 0)
df_redacao['Q001_num'] = df_redacao['Q001'].apply(lambda x: ord(str(x)[0]) if pd.notnull(x) else 0)

for ano in sorted(df_redacao['ANO_cat'].unique()):
    df_ano = df_redacao[df_redacao['ANO_cat'] == ano]
    if len(df_ano) > 30000:
        df_ano = df_ano.sample(30000, random_state=42)
    
    X = df_ano[features]
    y = df_ano['Y_z']
    
    rf = RandomForestRegressor(n_estimators=30, max_depth=8, random_state=42, n_jobs=-1)
    rf.fit(X, y)
    
    imp = rf.feature_importances_
    importances_list.append({
        'Ano': ano,
        'Lotação (Q005)': imp[0],
        'Renda (Q006)': imp[1],
        'Escola': imp[2],
        'Escolaridade Pai (Q001)': imp[3]
    })

df_imp = pd.DataFrame(importances_list).set_index('Ano')
df_imp.plot(kind='line', marker='o', figsize=(10,5))
plt.title("Random Forest (Redação): Evolução do Peso das Variáveis")
plt.ylabel("Feature Importance (%)")
plt.savefig(os.path.join(out_dir, "Passo5_RF_Importances_Redacao.png"))
plt.close()

# MODELO OLS (EVENT STUDY) COM ERROS CLUSTERIZADOS
print("6/8. Ajustando Modelos OLS de Interação Tripla (Event Study c/ Clusterização por UF)...")

formula_base = (
    "Y_z ~ Q005 * C(TP_SEXO, Treatment('M')) * C(ANO_cat, Treatment(2019)) "
    "+ C(Q006) + C(TP_ESCOLA) + C(Q001) + C(Q002)" # Removido UF dos controles e fixado no cluster
)

def rodar_modelo(df_modelo, nome_prova):
    print(f" -> Treinando modelo para {nome_prova}...")
    # OLS com robustez de Cluster (cov_type='cluster')
    modelo = smf.ols(formula_base, data=df_modelo).fit(
        cov_type='cluster', cov_kwds={'groups': df_modelo['SG_UF_ESC']}
    )
    return modelo

mod_red = rodar_modelo(df_redacao, "Redação")
mod_mt = rodar_modelo(df_mt, "Matemática")
# mod_obj = rodar_modelo(df_obj, "Objetivas")

def extrair_lambdas(modelo):
    nomes_param = list(modelo.params.index)

    def nome_var(ano):
        return f"Q005:C(TP_SEXO, Treatment('M'))[T.F]:C(ANO_cat, Treatment(2019))[T.{ano}]"

    anos_nao_base = [2017, 2018, 2020, 2021, 2022, 2023]
    idx = {}
    for ano in anos_nao_base:
        var_name = nome_var(ano)
        try:
            idx[ano] = nomes_param.index(var_name)
        except ValueError:
            print(f"Erro ao achar {var_name}")

    n_params = len(nomes_param)

    def vetor_contraste(ano_alvo):
        """
        R tal que R @ beta = lambda_ano_alvo - media(lambda_2017, lambda_2018, lambda_2019)
        Como lambda_2019 = 0 por ser o baseline nativo do modelo (C(..., Treatment(2019))),
        media_pre = (lambda_2017 + lambda_2018 + 0) / 3, então 2019 contribui 0 e não
        precisa de termo próprio no vetor.
        """
        R = np.zeros(n_params)
        if ano_alvo != 2019:
            R[idx[ano_alvo]] += 1.0
        R[idx[2017]] -= 1/3
        R[idx[2018]] -= 1/3
        return R

    resultados = []
    todos_anos = [2017, 2018, 2019, 2020, 2021, 2022, 2023]
    for ano in todos_anos:
        R = vetor_contraste(ano)
        teste = modelo.t_test(R)
        resultados.append({
            'Ano': ano,
            'Lambda': float(teste.effect[0]),
            'CI_Inf': float(teste.conf_int()[0, 0]),
            'CI_Sup': float(teste.conf_int()[0, 1]),
            'P-Value': float(teste.pvalue),
        })

    return pd.DataFrame(resultados).sort_values('Ano').reset_index(drop=True)

df_lambda_red = extrair_lambdas(mod_red)
df_lambda_mt = extrair_lambdas(mod_mt)
# df_lambda_obj = extrair_lambdas(mod_obj)

# VISUALIZAÇÃO DO RESULTADO PRINCIPAL
print("7/8. Gerando a Visualização Final (Event Study Comparativo)...")

plt.figure(figsize=(12, 7))

def plot_event_study(df_lambda, color, label, std_global=None, ano_anotar=2023):
    plt.plot(df_lambda['Ano'], df_lambda['Lambda'], marker='o', linewidth=2, color=color, label=label, zorder=3)
    plt.fill_between(df_lambda['Ano'], df_lambda['CI_Inf'], df_lambda['CI_Sup'], color=color, alpha=0.15, zorder=1)

    if std_global is not None:
        row_ano = df_lambda[df_lambda['Ano'] == ano_anotar]
        if not row_ano.empty:
            val_z = row_ano['Lambda'].values[0]
            pontos = val_z * std_global
            texto = f"Y = {val_z:.4f} (Z-score)\n≈ {pontos:.2f} pontos na nota"
            plt.annotate(texto,
                         (ano_anotar, val_z),
                         textcoords="offset points",
                         xytext=(12, -12),
                         ha='left', fontsize=10, color=color, fontweight='bold',
                         arrowprops=dict(arrowstyle='-', color=color, alpha=0.8, lw=1.2),
                         bbox=dict(
                             boxstyle='round,pad=0.5',   # 'round' dá o efeito de pílula/balão
                             facecolor='white',
                             edgecolor=color,
                             linewidth=1.5,
                             alpha=0.95
                         ),
                         zorder=10)  # zorder alto garante que a caixa fique acima das linhas/grid
            plt.scatter([ano_anotar], [val_z], color=color, s=90, zorder=11, edgecolor='black', linewidth=1)

plot_event_study(df_lambda_red, '#d62728', 'Redação', std_global=168.91, ano_anotar=2023)
plot_event_study(df_lambda_mt, '#1f77b4', 'Matemática (Isolada)', std_global=113.03, ano_anotar=2023)
# plot_event_study(df_lambda_obj, '#2ca02c', 'Objetivas (CN, CH, LC, MT)')

plt.axhline(0, color='black', linestyle='--', linewidth=1)
plt.axvspan(2016.5, 2019.5, color='gray', alpha=0.1, label='Período Base (Média = 0)')
# plt.axvline(2021, color='orange', linestyle=':', label='Pico Pandêmico')

plt.title(
    "Gap no efeito da lotação domiciliar entre mulheres e homens,\n"
    "em comparação com o gap médio na pré-pandemia (2017-2019)",
    fontsize=14
)
plt.ylabel(r"Diferença do Gap M-H vs. Pré-Pandemia (Desvios-Padrão / $\lambda_t$)")
plt.xlabel("Ano do ENEM")
plt.xticks([2017, 2018, 2019, 2020, 2021, 2022, 2023])
plt.xlim(2016.5, 2024.3)
plt.legend()
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "Passo7_Event_Study_Final.png"), dpi=300)
plt.close()

# ROBUSTEZ LOGÍSTICA
print("8/8. Rodando Modelo de Robustez (Regressão Logística para Risco de Ficar Abaixo da Mediana)...")
df_redacao['Abaixo_Mediana'] = df_redacao.groupby('ANO_cat')['Y_z'].transform(lambda x: (x < x.median()).astype(int))

df_log_sample = df_redacao.sample(frac=0.1, random_state=42)
form_log = "Abaixo_Mediana ~ Q005 * C(TP_SEXO, Treatment('M')) * C(ANO_cat, Treatment(2019)) + C(Q006)"
mod_log = smf.logit(form_log, data=df_log_sample).fit(disp=0)

ano = 2021
var_log = f"Q005:C(TP_SEXO, Treatment('M'))[T.F]:C(ANO_cat, Treatment(2019))[T.{ano}]"
coef_log = mod_log.params[var_log]
pval_log = mod_log.pvalues[var_log]
print(f" -> Robustez (Redação 2021): Log-Odds de ficar abaixo da mediana = {coef_log:.4f} (p-val={pval_log:.4f})")
if pval_log < 0.05 and coef_log > 0:
    print("    [Validado] A chance da menina com casa lotada ficar abaixo da mediana subiu significativamente.")

print("\n[V] EXECUÇÃO DO PLANO CIENTÍFICO FINALIZADA COM SUCESSO!")
print("Todos os gráficos e coeficientes foram extraídos.")
