# Apresentação 2 — Conteúdo do Rômulo (2 perguntas)
> Material pronto para virar slides. Cada bloco = 1 slide. Os gráficos referenciados estão em `04 - Pesquisa/`.
> Regra da entrega: a visualização deve se explicar sozinha; o texto aqui é o roteiro de fala, não para encher slide.

---

## PERGUNTA 5 — "Como o desempenho dos estudantes divergiu do esperado durante a pandemia?"
*(recorte do Rômulo: divergência estratificada por RENDA)*

### Slide 1 — A pergunta e a abordagem
- **Pergunta:** a pandemia derrubou os alunos pobres mais do que o perfil socioeconômico deles já previa?
- **Dados:** ENEM 2015–2023, concluintes do EM (~2,5 M alunos amostrados; índice socioeconômico ABEP via Q001–Q025).
- **Estratégias:** Visualização (gap por ano) → Estatística (regressão/slope) → **ML (modelo contrafactual, Random Forest)**.
- **Ênfase:** Machine Learning.

### Slide 2 — Visualização: o gap por ano
- **Mostrar:** `etapa2_gap_binario.png`
- **Fala:** o gap de nota entre alta e baixa renda **pica em 2020 (78 pts)**, cai em 2021–22 e volta em 2023.
  A queda no meio é suspeita — entra o ML para explicar.

### Slide 3 — ML: o modelo contrafactual (o coração)
- **Mostrar:** `etapa3_residuos.png`
- **Como funciona (1 frase):** treinamos um Random Forest **só com 2015–2019** para prever a nota esperada
  "num mundo sem pandemia"; aplicamos em 2020–2023 e medimos o resíduo (real − esperado).
- **Resultado:** em **2020**, os pobres ficaram **~11 pts abaixo** do esperado pelo próprio perfil, vs ricos
  (gap de resíduo −11,5). Como cada aluno é comparado consigo mesmo, **isso não é viés de seleção**.
- **Robustez:** confirmado por 2 algoritmos (Random Forest e Gradient Boosting).

### Slide 4 — A reviravolta: por que 2021–22 "melhora"
- **Fala:** os pobres sumiram do ENEM em 2021 (**−57% de participação**); só os resilientes ficaram, inflando a
  média. A "recuperação" de 2021–22 é **ilusão estatística**. Em 2023, com a participação normalizada, o gap
  reaparece — voltando ao patamar pré-pandemia (sem cicatriz permanente, mas sem cura da desigualdade).

---

## PERGUNTA 2 (Rômulo) — "Quanto do gap é RENDA e quanto é a ESCOLA (pública vs privada)?"

### Slide 5 — A pergunta e a abordagem
- **Pergunta:** o gap de renda é genuíno, ou é "escola privada disfarçada"? E a pandemia agiu por qual porta?
- **Dados:** mesmos do ENEM + `TP_ESCOLA` (pública/privada).
- **Estratégia líder:** **Estatística (Regressão Linear)**; apoio em visualização.

### Slide 6 — Renda e escola são portas independentes
- **Mostrar:** `escola_decomposicao.png`
- **Fala:** mesmo fixando a rede, o gap de renda **persiste** (~40–59 pts dentro da pública, ~42–57 na privada).
  Logo, **não é escola disfarçada** — renda pesa por conta própria. E o **efeito-escola é ~+40 pts**: a privada
  rende 40 pts a mais que a pública *no mesmo nível de renda*.

### Slide 7 — Onde a pandemia bateu
- **Mostrar:** `escola_nota_por_rede.png`
- **Fala (achado central):** o dano se concentrou nos **pobres da escola pública** — o gap de renda *dentro da
  rede pública* saltou para **~59 em 2020**. A mensagem de política pública: o ponto de ruptura foi o aluno
  pobre dependente da escola pública.

---

## Slide 8 — Limitações e trabalhos futuros (das duas perguntas)
- **Previsão individual fraca** (R² ≈ 0,32): conclusões valem para **médias de grupo**, não para indivíduos.
- **Viés de seleção** domina 2021–22; tratamos de forma indireta (faixas fixas + contrafactual), não com
  propensity score formal — fica como trabalho futuro.
- **Índice ABEP** é proxy do Brasil geral, não específica do ENEM.
- **Magnitude pequena na régua estatística** (~0,1 desvio), mas é um *piso* (a evasão esconde parte) e
  relevante no contexto TRI/SISU.
- **Futuro:** cruzar com dados socioeconômicos municipais (IDHM, internet, PIB); propensity score; SHAP.

---

## Mapa rápido: pergunta → estratégias → arquivo
| Pergunta | Visualização | Estatística | ML | Arquivos |
|---|---|---|---|---|
| P5 — divergência por renda | gap por ano | slope WLS + IC | **Random Forest contrafactual** | `etapa2_*.png`, `etapa3_residuos.png` |
| Pública vs Privada | nota por rede / decomposição | **Regressão Linear** | (ablação opcional) | `escola_*.png` |
