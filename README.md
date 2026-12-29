# Detecção de Anomalias em Transações de Cartão de Crédito

Projeto prático desenvolvido durante o **Bootcamp Santander - Dados com Python e IA** da [DIO](https://dio.me), com foco em detecção de fraudes em um conjunto de dados reais e altamente desbalanceado.

> **Notebook do projeto:** `deteccao_anomalias_comentado.ipynb` (executado no Google Colab, com todas as tabelas e gráficos salvos).

---

## 1. O problema e por que o desbalanceamento muda tudo

O objetivo é identificar transações fraudulentas de cartão de crédito a partir da base `creditcard.csv`, carregada **diretamente pelo link oficial** (sem subir o arquivo CSV para o repositório, pois ele ultrapassa o limite de 100 MB do GitHub):

`https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`

A base possui **284.807 transações** e **31 colunas** (`Time`, `V1` a `V28` transformadas por PCA para privacidade, `Amount` e `Class`):

- **Transações normais (`Class = 0`):** 284.315 (**99,83%**)
- **Fraudes (`Class = 1`):** 492 (**0,17%**)

Por causa desse desbalanceamento extremo, a **acurácia engana**: um modelo que simplesmente respondesse "normal" para todas as transações teria **99,83% de acurácia** sem detectar **nenhuma fraude**.

Por isso, a avaliação foca na **classe `1` (fraude)**:
- **Recall:** de todas as fraudes reais, quantas o modelo conseguiu capturar (prioridade para não deixar fraude passar).
- **Precision (precisão):** dos alertas disparados como fraude, quantos eram fraude de verdade (evita bloquear compras normais).
- **F1-score:** equilíbrio entre *precision* e *recall*.

---

## 2. Preparação dos dados

1. **Exploração inicial:** inspeção das primeiras linhas (`head()`), dimensões (`shape`) e proporção de fraudes (`value_counts(normalize=True)`).
2. **Transformação de valor:** criação da coluna `Amount_log` com `np.log1p(df['Amount'])` para suavizar valores extremos sem gerar erro em transações de valor `0`.
3. **Separação de entradas e alvo:** remoção de `Class` (gabarito) e `Amount` (substituído por `Amount_log`) de `X`, resultando em **30 variáveis**.
4. **Divisão treino/teste estratificada:** `train_test_split` com **80% treino** (227.845 linhas) e **20% teste** (56.962 linhas, sendo **98 fraudes reais** e **56.864 normais**), usando `stratify=y` e `random_state=42`.
5. **Padronização sem vazamento de dados:** `StandardScaler` ajustado **apenas no treino** (`fit_transform`) e depois aplicado ao teste (`transform`).

---

## 3. Comparação dos modelos (classe `1` — fraude)

| Modelo | Precision | Recall | F1-score | Fraudes pegas (de 98) | Alarmes falsos | Accuracy | ROC (AUC) | PR (AP) |
|---|---|---|---|---|---|---|---|---|
| Regressão Logística (limiar `0.5`) | 0.8312 | 0.6531 | 0.7314 | 64 | 13 | 0.9992 | 0.96 | 0.74 |
| Regressão Logística (`Pipeline`, limiar `0.3`) | 0.7556 | 0.6939 | 0.7234 | 68 | 22 | 0.9991 | — | — |
| Random Forest (`class_weight='balanced'`) | **0.9605** | 0.7449 | 0.8391 | 73 | **3** | 0.9995 | 0.95 | 0.85 |
| XGBoost (`scale_pos_weight`) | 0.8710 | 0.8265 | **0.8482** | 81 | 12 | 0.9995 | **0.97** | **0.88** |
| Reg. Logística (`GridSearchCV`, `balanced`) | 0.0603 | **0.9184** | 0.1131 | **90** | ~1.403 | 0.9752 | — | — |

### Principais conclusões da comparação
- **Por que a acurácia engana (na prática):** Random Forest e XGBoost empataram com `0.9995` de acurácia, mas o **XGBoost capturou 8 fraudes a mais** (81 contra 73).
- **Por que a curva Precisão-Recall é mais útil que a ROC:** na curva ROC, os três modelos pareceram quase empatados (`0.95` a `0.97`). Na curva Precisão-Recall (`AP`), a diferença real apareceu claramente: **Regressão Logística (`0.74`) < Random Forest (`0.85`) < XGBoost (`0.88`)**.
- **Melhor equilíbrio geral:** **XGBoost**, com maior F1-score (`0.8482`), maior `AP` (`0.88`) e bom equilíbrio entre fraudes pegas (81/98) e alarmes falsos (12). Já o **Random Forest** se destacou pela altíssima precisão (`0.9605`, apenas 3 alarmes falsos).

---

## 4. Limiar de decisão, GridSearchCV e explicabilidade (SHAP)

### Limiar de decisão (`0.5` vs `0.3`)
- Na Regressão Logística dentro de um `Pipeline` (`StandardScaler` + `LogisticRegression`), baixar o limiar de `0.5` para `0.3` deixou o modelo mais sensível: o **recall subiu** de `0.6531` para `0.6939` (+4 fraudes detectadas), enquanto a **precision caiu** de `0.8312` para `0.7556` (+9 alarmes falsos).
- No `GridSearchCV` otimizado exclusivamente por `recall` (`cv=3`), a melhor combinação foi `C=1` com `class_weight='balanced'` (`recall` médio no CV = `0.9163`). No teste, o `recall` chegou a `0.9184` (90 de 98 fraudes), mas a `precision` despencou para `0.0603` (~1.403 transações normais bloqueadas por engano) — mostrando por que olhar **apenas** o recall não basta em um cenário real de banco.

### O que o gráfico de importância e o SHAP mostraram (XGBoost)
- **Importância das variáveis (Top 10):** `V14` liderou com grande folga (cerca de 60% da importância), seguida por `V4`, `V12`, `V8` e **`Amount_log`** (criada na preparação dos dados) fechando o Top 5.
- **SHAP (amostra de 1.000 transações de teste):**
  - `V14`, `V4` e `V12` confirmaram o Top 3 de influência.
  - Valores **baixos** de `V14`, `V12`, `V10` e `V3` empurram a previsão fortemente para **fraude** (em especial `V14`).
  - Valores **altos** de `V4` e `V11` empurram a previsão para **fraude**.

---

## 5. O que eu mudei em relação ao caminho da aula

- Ajustei o `StandardScaler` **apenas depois** da divisão treino/teste (usando `fit_transform` no treino e `transform` no teste) para evitar vazamento de dados.
- Sobrepus as curvas **ROC** e **Precisão-Recall** dos três modelos no mesmo gráfico para comparar visualmente `AUC` e `AP`.
- Testei o `GridSearchCV` combinando `model__C` e `model__class_weight` dentro do `Pipeline` e registrei o trade-off real entre `recall` muito alto e excesso de alarmes falsos.
- Comentei todas as células do notebook passo a passo para facilitar o estudo e a revisão.

Achei muito interessante comparar as diferenças de acertos entre os modelos na prática e perceber como o recall e a precision contam uma história bem diferente da acurácia.

---

## 6. Como executar

1. Abra o arquivo `deteccao_anomalias_comentado.ipynb` no [Google Colab](https://colab.research.google.com/).
2. Se o ambiente não possuir `shap` instalado, descomente a primeira linha da última célula (`!pip install -q shap`).
3. Execute as células em ordem (**Ambiente de execução → Executar tudo**). A base de dados é lida automaticamente pelo link oficial.

## Tecnologias utilizadas

- Python
- Pandas e NumPy
- Scikit-learn (`train_test_split`, `StandardScaler`, `Pipeline`, `GridSearchCV`, `LogisticRegression`, `RandomForestClassifier`, métricas e curvas)
- XGBoost
- Matplotlib
- SHAP
