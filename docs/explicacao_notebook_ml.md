# 📘 Explicação Detalhada — Notebook de Machine Learning

> Este documento explica o **porquê** de cada decisão no notebook `01_ml_fraud_detection.ipynb`.
> Não é um resumo do que o código faz — é o raciocínio por trás de cada escolha.

---

## Seção 1 — Setup & Import

### Por que importar tantas bibliotecas logo no início?
No ecossistema Python para ML, cada biblioteca tem um papel específico:

| Biblioteca | Papel |
|---|---|
| `pandas` | Manipulação de dados tabulares (DataFrames) |
| `numpy` | Operações numéricas vetorizadas (base de tudo) |
| `matplotlib` / `seaborn` | Visualizações (seaborn é uma camada sobre matplotlib) |
| `sklearn` | Pipeline de ML: pré-processamento, modelos, métricas |
| `xgboost` / `lightgbm` | Gradient boosting de alta performance |
| `imbalanced-learn` | Técnicas para datasets desbalanceados (SMOTE etc.) |
| `kagglehub` | Download automático de datasets do Kaggle |

### Por que `SEED = 42`?
Algoritmos de ML têm componentes aleatórios (inicialização de pesos, divisão de dados, amostragerm). Fixar uma semente garante **reprodutibilidade**: qualquer pessoa que rodar o código obterá os mesmos resultados. O número 42 é convenção — qualquer número funciona.

---

## Seção 2 — EDA (Análise Exploratória de Dados)

### O que é EDA e por que ela vem antes de tudo?
EDA é o processo de *entender o dataset antes de modelar*. Você precisa saber:
- Quantas amostras e features existem?
- Existem valores nulos?
- Qual é a distribuição das classes?
- Há features com distribuições suspeitas?

Modelar sem entender os dados é como construir uma casa sem ver o terreno.

### Por que a distribuição de classes importa tanto?
Neste dataset, temos **0.172% de fraudes**. Isso é extremo. Considere:

```
Um modelo "burro" que prevê SEMPRE "legítimo":
  Acurácia = 99.828%  ← impressionante!
  Recall de fraudes = 0%  ← inútil para o negócio
```

Por isso, **acurácia não é a métrica certa** para este problema.

### Por que V1–V28 já são "prontas" e não precisam de feature engineering?
As features V1–V28 são resultado de **PCA (Principal Component Analysis)** aplicado
ao dataset original (que continha dados de comerciantes, terminais, etc.). O banco
de dados anonimizou os dados por questões de privacidade, mas manteve a estrutura
estatística. O PCA já:
- Removeu correlações entre features
- Reduziu dimensionalidade
- Preservou a maior parte da variância

Por isso, só precisamos normalizar `Time` e `Amount` — as únicas features originais restantes.

### O que a correlação com `Class` nos diz?
Features com alta correlação (positiva ou negativa) com `Class` são *candidatas a ser importantes* para os modelos. Mas cuidado:
- Correlação de Pearson mede relações **lineares** — modelos tree-based capturam não-linearidades
- Features pouco correlacionadas individualmente podem ser importantes **em conjunto**
- V14, V17, V12 e V10 costumam aparecer como as mais importantes neste dataset

---

## Seção 3 — Pré-processamento

### Por que normalizar `Time` e `Amount` mas não V1–V28?
`StandardScaler` transforma uma feature para ter **média 0 e desvio padrão 1**.

- **V1–V28** já passaram por PCA, que naturalmente normaliza os dados
- **`Amount`** varia de $0 a $25.691 — sem normalização, domina a loss de algoritmos baseados em distância
- **`Time`** vai de 0 a 172.792 segundos — mesma razão

Algoritmos afetados pela escala: Logistic Regression, SVM, KNN, redes neurais.
Algoritmos **não** afetados: Random Forest, XGBoost, LightGBM (baseados em splits).

### Por que stratify=y no train_test_split?
Sem estratificação, por puro azar o conjunto de teste poderia ter proporções diferentes
de fraudes. Com `stratify=y`, garantimos que tanto treino quanto teste tenham ~0.172%
de fraudes — a proporção real do dataset.

Isso é essencial para que as métricas no teste reflitam o desempenho **real** do modelo.

---

## Seção 4 — Tratamento de Desbalanceamento

### O problema central: por que desbalanceamento é difícil?
Um modelo treinado em dados desbalanceados aprende que "tudo é legítimo" é uma
boa estratégia. Ele minimiza a loss global se concentrando na classe majoritária.

Resultado: **alto recall para legítimas, recall quase zero para fraudes**.

### SMOTE — Synthetic Minority Oversampling Technique

```
Ideia: para cada amostra da classe minoritária,
       cria amostras sintéticas ao longo das retas
       entre ela e seus k vizinhos mais próximos.
```

**Prós:**
- Aumenta a classe minoritária sem simplesmente duplicar amostras
- Cria pontos "novos" que generalizam melhor

**Contras:**
- Pode criar amostras em regiões de sobreposição entre classes
- Aumenta o tempo de treinamento (mais dados)
- Pode introduzir ruído se k_neighbors for mal escolhido

### Random UnderSampling

```
Ideia: remove aleatoriamente amostras da classe majoritária
       até atingir a proporção desejada.
```

**Prós:** rápido, reduz o dataset (menos memória)

**Contras:** descarta informação real — pode prejudicar o modelo

### SMOTEENN

Combina SMOTE (over) com **ENN (Edited Nearest Neighbors)** (under+limpeza):
1. Aplica SMOTE para gerar sintéticas
2. Remove amostras mal classificadas pelos vizinhos (de qualquer classe)

É mais agressivo na limpeza, mas pode resultar em um dataset menor e mais "limpo".

### Por que aplicar balanceamento SÓ no treino?

O teste deve refletir a distribuição **real do mundo**. Se balancearmos o teste,
estamos medindo o modelo em condições artificiais que não existem em produção.

Regra de ouro: **nunca vaze informação do teste para o treino**.

### class_weight='balanced' — a alternativa mais simples

Muitos modelos (Logistic Regression, Random Forest, SVM) aceitam `class_weight='balanced'`.
Isso ajusta os pesos de cada classe durante o treinamento:

```
peso_classe = n_amostras / (n_classes × n_amostras_da_classe)
```

Fraudes recebem peso ~580x maior que legítimas. O modelo "penaliza mais" os erros
em fraudes. É equivalente a SMOTE em muitos casos, sem o overhead de gerar dados.

---

## Seção 5 — Treinamento de Modelos

### Logistic Regression
**O que é:** modelo linear que aprende a separar classes com um hiperplano.

**Como funciona:**
```
P(fraude | X) = sigmoid(w₁x₁ + w₂x₂ + ... + wₙxₙ + b)
```
O sigmoid transforma qualquer valor real em probabilidade [0, 1].

**Prós:** interpretável, rápido, bom como baseline

**Contras:** só captura relações lineares — se fraudes e legítimas não forem
linearmente separáveis, o desempenho é limitado.

**Por que `max_iter=1000`?** A convergência padrão pode não ser suficiente para
datasets grandes. Aumentamos o limite para garantir convergência.

---

### Random Forest
**O que é:** ensemble de múltiplas Árvores de Decisão, cada uma treinada em
um subconjunto aleatório de dados e features.

**Como funciona:**
1. Cria N árvores com bootstrap (amostragem com reposição)
2. Cada split usa um subconjunto aleatório de features
3. Predição = votação majoritária das N árvores

**Por que é robusto?**
- Diversidade das árvores reduz variância (overfitting)
- Funciona bem sem normalização
- Naturalmente captura interações não-lineares

**`n_estimators=200`:** mais árvores = mais estável, mas mais lento. 200 é um bom equilíbrio.

---

### XGBoost (eXtreme Gradient Boosting)
**O que é:** gradient boosting implementado de forma otimizada.

**Como funciona (diferente do Random Forest!):**
1. Treina uma árvore fraca (shallow)
2. Calcula os **resíduos** (erros do modelo atual)
3. Treina a próxima árvore nos resíduos
4. Repete N vezes, cada árvore "corrige" os erros da anterior

```
F(x) = h₁(x) + η·h₂(x) + η·h₃(x) + ... + η·hₙ(x)
              ↑
         learning rate (evita overfitting)
```

**`scale_pos_weight`:** peso especial do XGBoost para desbalanceamento.
Calculamos como `n_legítimas / n_fraudes ≈ 578`. O modelo trata cada fraude
como se fossem 578 amostras.

**Por que XGBoost costuma ganhar em dados tabulares?**
- Regularização L1/L2 embutida
- Tratamento nativo de valores nulos
- Paralelismo eficiente
- Pruning inteligente das árvores

---

### LightGBM
**O que é:** variante do gradient boosting desenvolvida pela Microsoft, otimizada
para velocidade.

**Diferença do XGBoost:**
- Cresce árvores **leaf-wise** (em vez de level-wise): expande a folha com maior redução de loss
- Usa **GOSS** (Gradient-based One-Side Sampling) para amostrar dados
- **Binning** de features para acelerar o processamento

**Resultado:** muito mais rápido que XGBoost em datasets grandes, com performance similar.

---

### SVM (Support Vector Machine)
**O que é:** encontra o hiperplano de máxima margem entre as classes.

**Como funciona com kernel (rbf):**
O kernel RBF projeta os dados em um espaço de maior dimensão onde eles são
linearmente separáveis.

```
K(x, z) = exp(-γ||x - z||²)
```

**Por que é mais lento?**
SVM tem complexidade O(n²) a O(n³) — em 284k amostras seria impraticável.
Por isso usamos SMOTE para reduzir para ~500 fraudes vs ~500 legítimas.

**`probability=True`:** por padrão SVM só dá classe prevista, não probabilidade.
Ativamos isto para calcular ROC-AUC e PR-AUC.

---

### KNN (K-Nearest Neighbors)
**O que é:** classifica cada ponto baseado nas classes dos K vizinhos mais próximos.

**Como funciona:**
```
Para prever x:
  1. Calcule distância de x para todos os pontos de treino
  2. Pegue os 5 mais próximos
  3. Predição = classe majoritária entre eles
```

**Prós:** simples, intuitivo, não faz suposições sobre distribuição

**Contras:**
- Lento na inferência (recalcula distâncias)
- Muito afetado por desbalanceamento (por isso usamos SMOTE)
- Sofre com "curse of dimensionality" em muitas features

---

## Seção 6 — Avaliação & Comparação

### As métricas e quando usar cada uma

#### Acurácia — NÃO usar aqui
```
Acurácia = (VP + VN) / Total
```
Num modelo que prevê tudo como legítimo: (0 + 284315) / 284807 = 99.83%.
**Enganosa para classes desbalanceadas.**

#### F1-Score — bom resumo
```
Precision = VP / (VP + FP)   ← dos que previu fraude, quantos eram fraude?
Recall    = VP / (VP + FN)   ← das fraudes reais, quantas detectou?
F1        = 2 × (P × R) / (P + R)  ← média harmônica
```

A média harmônica pune fortemente quando um dos dois é muito baixo.
Um modelo com Precision=1.0 e Recall=0.01 tem F1=0.02 — ruim.

#### ROC-AUC — probabilidade de ranking correto
Mede a probabilidade de que o modelo rankeia uma fraude acima de uma legítima.
AUC=0.5 é aleatório, AUC=1.0 é perfeito.

**Problema:** ROC-AUC é otimista em datasets desbalanceados. Com muitos negativos,
muitos TN fazem a curva parecer boa mesmo com alta taxa de falsos positivos.

#### PR-AUC (Average Precision) — a métrica principal aqui
A curva PR foca **apenas nas predições positivas** — não é influenciada pelos TN.

```
Baseline = proporção de fraudes = 0.172%
Bom modelo = PR-AUC >> 0.172%
```

PR-AUC é a métrica mais informativa para detecção de fraude.

### Confusion Matrix — interpretando
```
                Previsto
              Legítima  Fraude
Real Legítima    TN       FP   ← Falso Positivo = cliente bloqueado indevidamente
     Fraude      FN       VP   ← Falso Negativo = fraude não detectada
```

No contexto de fraude, o **custo de um FN** (fraude passando) é muito maior
que o **custo de um FP** (cliente bloqueado). Portanto, priorizamos Recall.

---

## Seção 7 — Feature Importance

### O que a feature importance mede?
Para modelos tree-based, importance mede **quanto cada feature contribuiu para
reduzir a impureza** (Gini ou MSE) ao longo de todas as árvores.

Feature com importância alta = foi usada frequentemente em splits que separaram
bem as classes.

### Por que V14, V17, V12 tendem a aparecer?
Estas features têm distribuições **muito diferentes** entre fraudes e legítimas
(visível na correlação do EDA). O modelo aprende rapidamente a usá-las.

### Limitação: importance ≠ causalidade
Uma feature pode ter alta importance e ser um proxy de outra. Feature importance
é útil para interpretação, mas não deve ser usada cegamente para remover features.

---

## Seção 8 — Tuning de Hiperparâmetros

### O que são hiperparâmetros?
- **Parâmetros** são aprendidos pelo modelo (pesos, splits das árvores)
- **Hiperparâmetros** são configurações que você define antes do treinamento

Exemplos: `n_estimators`, `max_depth`, `learning_rate`, `C`...

### GridSearch vs RandomizedSearch

**GridSearchCV:** testa *todas* as combinações do grid.
- 5 valores × 5 valores × 5 valores = 125 combinações × 3 folds = 375 treinos
- Completo mas **muito lento** para muitos parâmetros

**RandomizedSearchCV:** amostra N combinações aleatórias.
- 30 iterações × 3 folds = 90 treinos — muito mais rápido
- Empiricamente, com `n_iter=30-50`, encontra resultados tão bons quanto GridSearch
- **Vantagem extra:** com distribuições contínuas (`uniform`), explora espaços infinitos

### Por que optimizar PR-AUC (scoring='average_precision')?
O CV otimiza a métrica que você especifica. Se usarmos `accuracy`, o modelo
vai otimizar a acurácia — que não é o que queremos. `average_precision` é equivalente
a PR-AUC e é a métrica mais alinhada com o objetivo de negócio.

### StratifiedKFold — por que não KFold simples?
Em cada fold, mantemos a proporção de classes. Sem estratificação, um fold poderia
ter 0 fraudes — impossível calcular PR-AUC.

---

## Resumo Pedagógico

```
Dataset Desbalanceado
         ↓
EDA: entenda o problema
         ↓
Pré-processamento: escale as features certas
         ↓
Balanceamento: SMOTE ou class_weight
(apenas no treino!)
         ↓
Treine múltiplos modelos
         ↓
Avalie com PR-AUC, F1, Recall
(NÃO com acurácia)
         ↓
Feature importance: entenda o modelo
         ↓
Tuning: RandomizedSearchCV com PR-AUC
         ↓
Modelo final: avalie no teste
```

> **Próximo passo:** veja `explicacao_notebook_dl.md` para entender as
> redes neurais e autoencoders usados no notebook de Deep Learning.
