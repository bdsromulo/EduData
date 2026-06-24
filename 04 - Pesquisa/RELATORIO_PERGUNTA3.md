# Relatório — Pergunta 3: O gap de desempenho entre baixa e alta renda foi ampliado na pandemia?
**Autor:** Rômulo · Equipe EduData · Introdução à Ciência de Dados (UTFPR)

---

## 0. Pergunta de pesquisa

> **O gap de desempenho entre alunos de baixa e alta renda foi ampliado pela pandemia de COVID-19?**

Para responder com rigor, aplicamos as **três estratégias** exigidas na disciplina —
**visualização, estatística e machine learning** — sobre os microdados do ENEM.

---

## 1. Dados utilizados

| Item | Descrição |
|---|---|
| Fonte | Microdados públicos do ENEM (INEP) |
| Anos | 2018, 2019, 2020, 2021, 2022, 2023 |
| Volume bruto | ~5,5 M de linhas/ano (~2,6 GB cada arquivo .csv) |
| Recorte | Apenas **concluintes do EM no ano** (`TP_ST_CONCLUSAO == 2`) — 1,15 a 1,64 M/ano |
| Variáveis-chave | Notas (CN, CH, LC, MT, Redação); questionário socioeconômico Q001–Q025; TP_ESCOLA |
| Encoding | `latin-1`, separador `;` |

**Por que só concluintes?** Para comparar "maçãs com maçãs": alunos que terminaram o EM
naquele ano, evitando misturar treineiros e egressos de anos anteriores.

---

## 2. Limpeza e preparação de dados (ETL)

### 2.1 Leitura em chunks
Os arquivos são grandes demais para a RAM. Lemos em blocos de 120.000 linhas
(`chunksize`), processando e descartando cada bloco — memória constante.

### 2.2 Correções de qualidade
- **TP_ESCOLA em 2018:** o INEP usou código `4` para escola privada (nos demais anos é `3`).
  Normalizamos `4 → 3` apenas em 2018.
- **Notas ausentes:** alunos que faltaram à prova têm nota `NaN`. São descartados das
  médias (e, no ML, da base individual). Isso explica por que os anos de pandemia têm
  amostra menor — muita gente faltou.
- **Caminho dos dados:** corrigido para a pasta real dos microdados.

### 2.3 Índice socioeconômico (proxy de renda)
Não existe "renda" direta nos microdados. Construímos um **índice** a partir das
respostas Q001–Q025 (posse de bens, escolaridade dos pais, renda familiar declarada),
usando os **pesos do Critério Brasil (ABEP)** — o mesmo sistema que classifica classes
A/B/C/D/E no Brasil. O índice de cada aluno é a soma ponderada das respostas.

A partir do índice, dividimos em **7 faixas fixas** de largura 20 (0-20, 20-40, …, 120+).
**Faixas absolutas (não percentis)** são essenciais: garantem que "baixa renda" significa
o mesmo ponto do índice em todos os anos, mesmo que a composição de quem presta o ENEM mude.

**Binarização (igual às entregas anteriores):**
- **Baixa renda** = faixas N1–N3 (0 a 60)
- **Alta renda** = faixas N4–N7 (60+)

---

## 3. Camada ESTATÍSTICA

Insumo: `base_gap.csv` (média, desvio e N por ano × rede × faixa — destilado de ~21 M de registros).

### 3.1 Gap binário como série temporal
**O que é:** para cada ano, `gap = média_alta − média_baixa`, com **IC 95%**.
**Pergunta que responde:** "a distância de nota entre ricos e pobres aumentou nos anos de pandemia?"
**Método:** médias combinadas ponderadas por N; erro-padrão a partir da variância agregada.

**Resultado:**
| Ano | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 |
|---|---|---|---|---|---|---|
| Gap | 70,6 | 73,0 | **78,2** | 70,6 | 65,3 | 74,3 |

Pico em **2020**, queda em 2021–2022, retorno em 2023.

### 3.2 Regressão + slope por ano
**O que é:** regressão linear ponderada (WLS) de `nota ~ índice` ajustada **separadamente por ano**.
O coeficiente **β (slope)** mede quantos pontos de nota cada ponto do índice "compra".
**Pergunta que responde:** "a renda ficou MAIS determinante da nota durante a pandemia?"

**Resultado:** β = 1,71 (2018) → 1,76 (2019) → **1,84 (2020)** → 1,74 (2021) → 1,63 (2022) → 1,79 (2023).
Mesmo formato do gap (pico em 2020), **mas os ICs se sobrepõem** → o slope sozinho não
prova mudança estrutural; é consistente com a narrativa, não conclusivo. R² ~0,99 (relação
renda→nota é fortíssima e quase linear).

### 3.3 Por que não focar no p-valor
Com milhões de registros, qualquer diferença mínima tem p < 0,001. O que importa é o
**tamanho do efeito** (quantos pontos) e o **intervalo de confiança**, não a "significância".

---

## 4. Camada MACHINE LEARNING — Modelo contrafactual

Insumo: `base_ml.csv` (amostra individual de ~2,53 M alunos, 300 mil/ano, com Q001–Q025 cruas + nota).
Baseline pré-pandemia expandido para **2015–2019** (5 anos) — dados 2015–2017 validados como
compatíveis com 2018–2019 (mesmo questionário, mesma relação índice→nota).

### 4.1 A ideia (o "gêmeo virtual")
A estatística compara **grupos**. O ML compara **a realidade contra um mundo sem pandemia**.

1. **Treino:** modelo aprende a relação `perfil socioeconômico → nota` usando **2015–2019**
   (pré-pandemia). Vira um "especialista no mundo normal".
2. **Projeção:** aplicamos o modelo em 2020–2023. Ele prevê a nota que cada aluno teria
   *num ano normal* — o gêmeo virtual.
3. **Resíduo** = `nota_real − nota_prevista`. Negativo = aluno ficou abaixo do que o perfil
   dele previa → dano da pandemia.
4. **Comparação por grupo:** se o resíduo dos pobres é mais negativo que o dos ricos, a
   pandemia ampliou o gap REAL.

### 4.2 Por que isso escapa do viés de seleção
O gap binário se contamina porque a *composição* dos pobres muda (só os resilientes ficam).
O contrafactual compara **cada aluno com a previsão feita a partir das características dele** —
não com a média do grupo. Então o viés de composição não distorce a conclusão.

### 4.3 Modelo e validação
- **Algoritmo:** `RandomForestRegressor` (Random Forest do scikit-learn — modelo de ML conhecido,
  mesma família usada por outro membro do grupo) — lida com as 25 questões categóricas (one-hot)
  e com não-linearidades.
- **Validação interna (20% do pré-pandemia):** R² = 0,32 · MAE = 45,4 pts.
- **Robustez:** o resultado foi confirmado com um segundo algoritmo (HistGradientBoosting, R²=0,34) —
  ambos apontam 2020 como pico do dano assimétrico. Conclusão estável à troca de modelo.

### 4.4 Resultado (gap de resíduo = baixa − alta)
| Ano | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 |
|---|---|---|---|---|---|---|---|---|---|
| Gap resíduo | +0,8 | −0,5 | −0,7 | −0,2 | −2,3 | **−6,8** | +1,6 | +4,8 | −2,4 |

**Baseline plano valida o modelo:** nos 5 anos pré-pandemia (2015–2019) o gap de resíduo fica
≈ 0 (entre +0,8 e −2,3) → o modelo é justo, não subestima sistematicamente nenhum grupo.
Contra esse fundo plano, **2020 salta para −6,8**: os pobres ficaram ~7 pts abaixo do esperado
pelo próprio perfil, vs ricos — **dano real e assimétrico**. Em 2021–2022 o sinal inverte
(pobres "acima do esperado") = assinatura do viés de seleção.

---

## 5. Insights no contexto global do projeto

1. **As três técnicas convergem:** gap binário, slope e resíduo contrafactual apontam todas
   para **2020 como o pico da desigualdade educacional**.
2. **2020 > 2021 como ano-chave.** O senso comum olharia 2021 (auge do ensino remoto), mas
   foi 2020 que abriu o gap antes da evasão em massa mascarar o efeito.
3. **A "recuperação" de 2021–2022 é ilusão estatística**, não melhora real: resultado do
   colapso de −57% na participação dos pobres, que deixou no exame apenas os mais resilientes.
4. **O ML isola o efeito causal aproximado** que a estatística sozinha não consegue, porque
   neutraliza a mudança de composição.
5. **Resposta à pergunta:** SIM, há evidência de que a pandemia ampliou o gap — com pico
   nítido em 2020 — desde que se trate o viés de seleção, sem o qual os números brutos
   enganam ao sugerir estabilidade/redução do gap.

---

## 4.5 Análise complementar — Pública vs Privada (segunda frente)

Estratégia líder: **Regressão Linear** (aula 05a). Insumo: `base_ml.csv` (coluna `rede`).

- **O gap de renda NÃO é "escola privada disfarçada":** mesmo fixando a rede, o gap de renda persiste
  (~40–59 pts dentro da pública, ~42–57 dentro da privada). Renda e rede são fatores independentes.
- **Efeito-escola ≈ +40 pts:** pela regressão `nota ~ índice + privada`, um aluno da privada tira ~40 pts
  a mais que um da pública **no mesmo nível de renda**.
- **Achado central:** o dano da pandemia concentrou-se nos **pobres da escola pública** — o gap de renda
  *dentro da rede pública* saltou para **~59 em 2020** (de ~44). Dentro da privada, encolheu.
- A queda do gap público-privado em 2021–22 e o rebote em 2023 reproduzem o mesmo viés de seleção.

Saídas: `escola_nota_por_rede.png`, `escola_decomposicao.png`, `escola_gap_por_ano.csv`, `escola_efeito_controlado.txt`.

---

## 5.1 Nível de confiabilidade dos resultados

| Resultado | Confiança | Por quê |
|---|---|---|
| Gap binário + pico 2020 | **Alta** | IC 95% estreitíssimo (N em milhões); 3 técnicas convergem |
| Resíduo ML 2020 (−6,8) | **Alta (médias de grupo)** | baseline 2015–19 plano (≈0) prova modelo justo; erro-padrão ~0,2 |
| Slope (renda mais determinante) | **Média** | ICs se sobrepõem entre anos — reforça, não prova |
| Previsão individual | **Baixa** | R²=0,34 — perfil explica só ~1/3 da nota de um indivíduo |

---

## 6. Limitações (honestidade científica)

- **R² = 0,34:** o perfil socioeconômico explica ~34% da variância individual da nota. Previsão
  individual é fraca; conclusões valem para **médias de grupo** (N de 150–220 mil/célula → robustas).
- **Degrau 2018→2019** na dificuldade da prova desloca o nível absoluto dos resíduos (afeta os
  dois grupos igualmente; o *gap* entre eles permanece confiável).
- **Slope com ICs sobrepostos:** sustenta, mas não prova isoladamente, mudança estrutural.
- **Magnitude pequena na régua estatística** (~0,1 desvio-padrão), mas é um *piso* (o viés de
  seleção esconde parte do efeito) e relevante no contexto TRI/SISU (escala densa, não-linear).
- O índice ABEP é proxy calibrada para o Brasil geral, não específica para estudantes do ENEM.

---

## 7. Próximos passos possíveis

1. **SHAP** — identificar *quais* variáveis (escolaridade da mãe, internet, renda) mais pesam,
   e se pesam diferente entre pobres e ricos. Enriquece a narrativa causal.
2. **Detrend do baseline** — remover o degrau 2018/2019 para limpar os resíduos absolutos.
3. **Tratamento formal do viés de seleção** — subpopulação estável / propensity score, cruzando
   com a frente de evasão (Pergunta 2 do grupo).
4. **Notebook final consolidado** — unir as 3 camadas num entregável reproduzível.

---

## Arquivos gerados
| Arquivo | Conteúdo |
|---|---|
| `base_gap.csv` | Base agregada (126 linhas) para estatística |
| `base_ml.csv` | Base individual (2,53 M linhas, 9 anos 2015–2023) para ML — fora do git, regenerável |
| `etapa2_gap_binario.{csv,png}` | Gap binário + IC por ano |
| `etapa2_slope_por_ano.{csv,png}` | Slope da regressão por ano |
| `etapa3_residuos_por_grupo.csv` · `etapa3_residuos.png` | Resíduos contrafactuais por grupo |
| `etapa3_metricas_modelo.txt` | R² / MAE do modelo |
| `src/*.py` | Scripts reproduzíveis das três etapas |
