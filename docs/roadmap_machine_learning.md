# 🗺️ Roadmap de Machine Learning — Do Zero ao Avançado

> Um guia estruturado para quem quer aprender ML de forma sólida.
> Cada fase tem pré-requisitos, o que estudar, projetos práticos e recursos.

---

## Visão Geral

```
Fase 1 → Fundamentos Matemáticos
Fase 2 → Python para Data Science
Fase 3 → ML Clássico — Fundamentos
Fase 4 → ML Clássico — Avançado
Fase 5 → Feature Engineering & Dados Reais
Fase 6 → Avaliação & Métricas (aprofundamento)
Fase 7 → MLOps — Colocar em Produção
Fase 8 → Especialização (NLP, Computer Vision, Tabular...)
```

**Tempo estimado (dedicação de ~1h/dia):**
- Fases 1–3: 2–3 meses (base sólida)
- Fases 4–6: mais 2–3 meses (competente)
- Fases 7–8: ongoing (especialista)

---

## Fase 1 — Fundamentos Matemáticos

> Você não precisa ser matemático, mas precisa de intuição nos três pilares.

### 1.1 Álgebra Linear

**O que estudar:**
- Vetores, matrizes, produto interno
- Transformações lineares e sua interpretação geométrica
- Decomposição: autovalores e autovetores (base do PCA!)
- SVD (Singular Value Decomposition)
- Normas (L1, L2) — aparecem em regularização

**Por que importa para ML:**
- Dados são matrizes (linhas = amostras, colunas = features)
- Redes neurais são multiplicações de matrizes em sequência
- PCA usa autodecomposição
- Regularização usa normas

**Recursos:**
- 📹 [3Blue1Brown — Essence of Linear Algebra](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab) ← imprescindível, visual e intuitivo
- 📖 *Mathematics for Machine Learning* (Deisenroth et al.) — capítulos 2–3 — gratuito em PDF
- 🎓 Gilbert Strang — MIT OCW Linear Algebra (mais rigoroso, para quem quer profundidade)

---

### 1.2 Estatística e Probabilidade

**O que estudar:**
- Distribuições: Normal, Binomial, Bernoulli, Poisson
- Média, variância, desvio padrão, correlação
- Teorema de Bayes (base do ML bayesiano e Naive Bayes)
- Testes de hipótese: p-value, intervalos de confiança
- Lei dos grandes números, Teorema Central do Limite
- MLE (Maximum Likelihood Estimation) — base do treinamento de modelos

**Por que importa:**
- Você precisa entender *por que* uma distribuição importa
- Overfitting/underfitting têm explicação estatística (bias-variance tradeoff)
- Métricas como ROC-AUC têm interpretações probabilísticas

**Recursos:**
- 📹 StatQuest with Josh Starmer (YouTube) ← melhor canal de stats para ML
- 📖 *Think Stats* (Allen Downey) — gratuito, código Python
- 📖 *An Introduction to Statistical Learning* (ISLR) — cap. 1–2 — gratuito

---

### 1.3 Cálculo

**O que estudar:**
- Derivadas e regra da cadeia (essencial para backpropagation)
- Gradiente e gradiente descendente
- Derivadas parciais e Jacobiano
- Otimização: mínimos e máximos, condições de primeira e segunda ordem

**Por que importa:**
- Toda atualização de peso em ML é um passo de gradiente descendente
- Entender a regra da cadeia = entender backpropagation

**Recursos:**
- 📹 [3Blue1Brown — Essence of Calculus](https://www.youtube.com/playlist?list=PLZHQObOWTQDMsr9K-rj53DwVRMYO3t5Yr)
- 📹 StatQuest — Gradient Descent (curto e direto)

---

## Fase 2 — Python para Data Science

### 2.1 Python

**Pré-requisito:** variáveis, loops, funções, classes básicas.

**O que aprender além do básico:**
- Compreensão de listas e dict (`[x**2 for x in range(10)]`)
- `*args` e `**kwargs`
- Decoradores (aparecem no sklearn e PyTorch)
- Context managers (`with`)
- Type hints (código mais legível)

**Recursos:**
- 📖 *Automate the Boring Stuff with Python* (Sweigart) — gratuito — para bases
- 📖 *Python Fluente* (Luciano Ramalho) — para aprofundar

---

### 2.2 NumPy

**Núcleo de toda computação científica em Python.**

**O que dominar:**
```python
# Arrays e operações vetorizadas
a = np.array([1, 2, 3])
a * 2           # sem loops!
a[a > 1]        # boolean indexing

# Broadcasting
A = np.ones((3, 4))
b = np.ones(4)
A + b           # b é "expandido" para (3,4)

# Álgebra linear
np.dot(A, B)
np.linalg.eig(A)
```

**Recursos:**
- 📖 Documentação oficial — numpy.org/doc (guia de início rápido)
- 🧪 Kaggle Learn — NumPy (exercícios práticos)

---

### 2.3 Pandas

**O que dominar:**
```python
# Leitura e exploração
df = pd.read_csv('file.csv')
df.describe(), df.info(), df.isnull().sum()

# Seleção
df['col'], df[['a', 'b']], df.loc[mask], df.iloc[0:5]

# Transformações
df['new'] = df['a'] + df['b']
df.groupby('class').agg({'amount': ['mean', 'std']})
df.pivot_table(...)

# Merge e join
pd.merge(df1, df2, on='id', how='left')
```

**Recursos:**
- 📖 *Python for Data Analysis* (Wes McKinney, criador do pandas)
- 🧪 Kaggle Learn — Pandas

---

### 2.4 Matplotlib e Seaborn

**O que dominar:**
- `plt.figure`, `axes`, subplots
- Tipos: `plot`, `scatter`, `hist`, `bar`, `boxplot`, `heatmap`
- Seaborn: `pairplot`, `violinplot`, `displot`, `heatmap`

**Recursos:**
- 📖 Documentação Matplotlib Gallery (exemplos visuais)
- 📹 Corey Schafer — Matplotlib Tutorial (YouTube)

---

## Fase 3 — ML Clássico — Fundamentos

> Agora o coração da área. Foque em entender a teoria + implementar do zero antes de usar sklearn.

### 3.1 O Problema Geral de ML

**Conceitos essenciais:**
- Aprendizado supervisionado vs não-supervisionado vs por reforço
- Bias-Variance Tradeoff: underfitting × overfitting
- Generalização: por que métricas no treino enganam
- Cross-validation: K-Fold, Stratified K-Fold
- O pipeline geral: EDA → Pré-processamento → Modelo → Avaliação → Tuning

---

### 3.2 Regressão Linear e Logística

**Regressão Linear:**
```
ŷ = Xw + b
L = (1/n) Σ (yᵢ - ŷᵢ)²   ← MSE
w ← w - η × ∂L/∂w         ← gradiente descendente
```

**Regressão Logística (classificação):**
```
P(y=1|x) = σ(Xw + b)     ← sigmoid
L = -Σ [yᵢ log(ŷᵢ) + (1-yᵢ)log(1-ŷᵢ)]   ← Cross-Entropy
```

**O que implementar do zero:**
- Regressão linear com gradiente descendente
- Regressão logística com regularização L1/L2

**Recursos:**
- 📹 Andrew Ng — Machine Learning Specialization (Coursera) ← ponto de partida perfeito
- 📖 ISLR capítulo 3–4

---

### 3.3 Árvores de Decisão

**Como funciona:**
1. Para cada feature, encontra o split que maximiza a redução de impureza (Gini/Entropia)
2. Repete recursivamente até critério de parada
3. Predição = folha à qual a amostra chegou

**O que implementar:** árvore simples com Gini

**O que entender:**
- Por que árvores sofrem de overfitting sem poda?
- Como profundidade (`max_depth`) controla a complexidade?

---

### 3.4 Random Forest e Ensemble Methods

**Três princípios:**
1. **Bagging:** treina modelos em subsets aleatórios do dataset
2. **Feature subsampling:** cada split considera apenas `sqrt(n_features)` features
3. **Aggregation:** média (regressão) ou votação (classificação)

**Por que funciona:** diversidade entre árvores reduz variância sem aumentar bias.

**Outros ensembles importantes:**
- Bagging (BaggingClassifier)
- Voting Classifier (combina diferentes modelos)
- Stacking (aprende meta-modelo)

---

### 3.5 SVM

**Intuição:** encontra o hiperplano com máxima margem entre classes.

**Conceitos para entender:**
- Support vectors (os pontos que definem o hiperplano)
- Margem hard vs soft (parâmetro C)
- Kernel trick: projeta para maior dimensão sem calcular explicitamente
- Kernels: linear, RBF, polynomial

---

### 3.6 KNN

**Mais simples possível:** classifica pelo voto dos K vizinhos mais próximos.

**O que entender:**
- K pequeno = baixo bias, alta variância
- K grande = alto bias, baixa variância
- Distâncias: Euclidiana, Manhattan, Minkowski
- Curse of dimensionality: por que KNN degrada com muitas features

---

### 3.7 Naive Bayes

**Base:** Teorema de Bayes + independência condicional entre features.

```
P(classe | features) ∝ P(classe) × Π P(featureᵢ | classe)
```

**Melhor para:** classificação de texto (muitas features binárias/esparsas).

**Tipos:** GaussianNB, MultinomialNB, BernoulliNB

---

## Fase 4 — ML Clássico — Avançado

### 4.1 Gradient Boosting (XGBoost, LightGBM, CatBoost)

**O algoritmo:**
1. Inicializa com predição constante (média/mediana)
2. Calcula resíduos (pseudo-gradientes)
3. Treina nova árvore nos resíduos
4. Adiciona a árvore ao ensemble com fator η
5. Repete N vezes

**Hiperparâmetros críticos:**
| Hiperparâmetro | Efeito |
|---|---|
| `n_estimators` | Número de árvores — mais = melhor (até overfitting) |
| `learning_rate` | Fator de contração — menor = precisa mais árvores mas generaliza melhor |
| `max_depth` | Profundidade das árvores — controla capacidade |
| `subsample` | Fração de dados por árvore — regulariza |
| `colsample_bytree` | Fração de features por árvore — regulariza |
| `min_child_weight` | Peso mínimo numa folha — controla overfitting |

**Diferenças XGBoost vs LightGBM:**
- LightGBM: leaf-wise growth (mais rápido e preciso), melhor para datasets grandes
- XGBoost: level-wise growth (mais conservador), mais estável em datasets pequenos
- CatBoost: melhor para features categóricas sem pré-processamento

**Recursos:**
- 📖 XGBoost documentation (Tianqi Chen) — Introduction to Boosted Trees
- 📹 StatQuest — XGBoost (série de 4 vídeos)

---

### 4.2 Clustering (K-Means, DBSCAN, Hierarchical)

**K-Means:**
```
1. Inicializa k centroids aleatoriamente
2. Atribui cada ponto ao centroid mais próximo
3. Recalcula centroids como média do cluster
4. Repete até convergir
```

**Quando usar cada um:**
- K-Means: clusters esféricos, k conhecido
- DBSCAN: clusters de forma arbitrária, detecta outliers
- Hierarchical: não precisa definir k, gera dendrograma

---

### 4.3 Redução de Dimensionalidade

**PCA (Principal Component Analysis):**
- Encontra direções de máxima variância (componentes principais)
- Usa SVD da matriz de covariância
- Usado para compressão, visualização, remoção de ruído

**t-SNE:**
- Preserva estrutura local para visualização 2D/3D
- Não pode ser usado para transformar novos dados

**UMAP:**
- Mais rápido que t-SNE, preserva estrutura global e local
- Pode transformar novos dados (serve para pipeline)

---

### 4.4 Detecção de Anomalias

**Isolation Forest:**
- Isola anomalias com poucas divisões aleatórias
- Anomalias são isoladas mais facilmente (path length curto)
- Não supervisionado

**One-Class SVM:**
- Aprende a fronteira de "normalidade"
- Tudo fora da fronteira = anomalia

**Local Outlier Factor (LOF):**
- Mede a densidade local comparada com os vizinhos
- Pontos em regiões de baixa densidade = anomalias

---

## Fase 5 — Feature Engineering & Dados Reais

> Esta fase separa quem resolve Kaggle de quem resolve problemas reais.

### 5.1 Tratamento de Dados Reais

**Valores nulos:**
- Entender por que são nulos (MCAR, MAR, MNAR)
- Imputação: média/mediana/moda, KNN imputer, iterative imputer
- Criar feature binária indicando se era nulo

**Outliers:**
- Detectar: Z-score, IQR, Isolation Forest
- Tratar: clipping, log-transform, remover

**Dados textuais:**
- TF-IDF, Bag of Words
- Encoding de strings categóricas

### 5.2 Feature Engineering

**Para features numéricas:**
- Log transform (skewed distributions)
- Binning (discretização)
- Interações (multiplicar features)
- Operações de janela (rolling mean/std) para séries temporais

**Para features categóricas:**
- Label Encoding (para árvores)
- One-Hot Encoding (para modelos lineares)
- Target Encoding (cuidado com vazamento!)
- Frequency Encoding

**Para datas:**
- Extrair: hora, dia da semana, mês, trimestre, é_fim_de_semana
- Distância desde evento (tempo desde último login, etc.)

### 5.3 Feature Selection

- **Filter methods:** correlação, mutual information, chi²
- **Wrapper methods:** RFE (Recursive Feature Elimination)
- **Embedded methods:** importância de árvores, L1 regularization
- **Permutation importance:** embaralha feature, mede degradação da performance

---

## Fase 6 — Avaliação & Métricas (aprofundamento)

### Métricas de classificação

| Métrica | Fórmula | Quando usar |
|---|---|---|
| Acurácia | (VP+VN)/Total | Classes balanceadas |
| Precision | VP/(VP+FP) | Custo alto de FP |
| Recall | VP/(VP+FN) | Custo alto de FN |
| F1 | 2PR/(P+R) | Equilíbrio P e R |
| ROC-AUC | Área sob curva ROC | Threshold-free, datasets balanceados |
| PR-AUC | Área sob curva PR | Datasets **desbalanceados** |
| MCC | Matthews CC | Melhor para desbalanceamento extremo |

### Métricas de regressão

| Métrica | Fórmula | Quando usar |
|---|---|---|
| MAE | Σ\|y-ŷ\|/n | Robusta a outliers |
| MSE | Σ(y-ŷ)²/n | Penaliza erros grandes |
| RMSE | √MSE | Interpretável na unidade original |
| R² | 1 - SS_res/SS_tot | Proporção da variância explicada |

### Validação cruzada

```python
# K-Fold estratificado (para classificação desbalanceada)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Nested CV (para tuning + avaliação honesta)
outer_cv = StratifiedKFold(n_splits=5)
inner_cv = StratifiedKFold(n_splits=3)
# Tuning no inner, avaliação no outer
```

### Calibração de probabilidades
Um modelo pode ter boa AUC mas probabilidades mal calibradas.
Platt Scaling e Isotonic Regression recalibram as probabilidades.
Útil quando você precisa de probabilidades confiáveis, não só rankings.

---

## Fase 7 — MLOps — Colocar em Produção

### O que é MLOps?
A interseção de ML e DevOps: as práticas para colocar modelos em produção
de forma confiável, escalável e monitorada.

### Habilidades desta fase:

**Rastreamento de experimentos:**
- MLflow, Weights & Biases (W&B), Neptune
- Versionar modelos, parâmetros e métricas

**Serialização de modelos:**
```python
import joblib
joblib.dump(model, 'model.pkl')
model = joblib.load('model.pkl')
```

**APIs para servir modelos:**
- FastAPI (recomendado) ou Flask
- Containerização com Docker
- Nuvem: AWS SageMaker, GCP Vertex AI, Azure ML

**Monitoramento:**
- Data drift: distribuição das features mudou?
- Model drift: performance degradou?
- Logging de predições para re-treinamento

**Pipeline de treinamento:**
- Prefect, Airflow, Kubeflow
- Re-treinamento automático quando drift detectado

---

## Fase 8 — Especialização

Escolha uma ou mais trilhas:

### Trilha A — ML Tabular (Kaggle, finanças, saúde)
- AutoML (AutoGluon, H2O.ai, FLAML)
- Stacking avançado
- Feature stores
- Competições Kaggle (grandmaster techniques)

### Trilha B — Processamento de Linguagem Natural (NLP)
- Tokenização, stemming, lemmatization
- Word2Vec, GloVe (word embeddings)
- Transformers e BERT (ver roadmap DL)
- LLMs e fine-tuning

### Trilha C — Computer Vision
- Convolutional Neural Networks (ver roadmap DL)
- Detecção de objetos (YOLO, Faster R-CNN)
- Segmentação (U-Net, SAM)

### Trilha D — Séries Temporais
- ARIMA, SARIMA, Prophet
- LightGBM para séries (features de lag)
- LSTM e Transformers para séries

### Trilha E — ML com dados grandes (Big Data)
- Spark MLlib
- Dask para pandas distribuído
- Databricks

---

## Recursos Gerais de Alta Qualidade

### Cursos
| Recurso | Tipo | Nível |
|---|---|---|
| Andrew Ng — ML Specialization (Coursera) | Curso | Iniciante–Intermediário |
| fast.ai — Practical Deep Learning | Curso | Intermediário |
| CS229 — Stanford ML (YouTube) | Curso | Avançado |
| Kaggle Learn | Micro-cursos gratuitos | Iniciante |

### Livros
| Livro | Melhor para |
|---|---|
| *Hands-On ML* (Aurélien Géron) | Prático, código, sklearn + keras |
| *ISLR* (James et al.) | Teoria estatística acessível (grátis) |
| *Pattern Recognition and ML* (Bishop) | Teoria densa, referência |
| *The Elements of Statistical Learning* | Referência avançada (grátis) |

### Para praticar
| Plataforma | Foco |
|---|---|
| Kaggle | Competições, datasets, notebooks |
| LeetCode ML | Perguntas de entrevista |
| Papers With Code | State-of-the-art com código |
| Towards Data Science | Artigos práticos |

---

## Checkpoints de Autoavaliação

### Você está pronto para a Fase 4 quando consegue:
- [ ] Explicar bias-variance tradeoff com suas palavras
- [ ] Implementar regressão logística do zero com NumPy
- [ ] Justificar a escolha de cada hiperparâmetro do Random Forest
- [ ] Interpretar uma confusion matrix e escolher a métrica certa para um problema

### Você está pronto para o mercado quando consegue:
- [ ] Construir um pipeline completo de ML para um dataset real
- [ ] Detectar e tratar data leakage
- [ ] Justificar cada decisão de modelagem para uma audiência não-técnica
- [ ] Colocar um modelo em produção com uma API simples

> **Dica final:** trabalhe sempre com datasets reais. Kaggle tem centenas deles.
> Cada projeto completo ensina mais que 10 cursos assistidos passivamente.
