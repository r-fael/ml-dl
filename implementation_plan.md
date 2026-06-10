# 🏗️ Projeto: Credit Card Fraud Detection — ML & Deep Learning

## Contexto

**Dataset:** [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (mlg-ulb)
- **284.807 transações** de cartão de crédito em 2 dias
- **31 colunas:** `Time`, `V1`–`V28` (PCA), `Amount`, `Class` (0=legítimo, 1=fraude)
- **Altamente desbalanceado:** apenas **0.172%** são fraudes (492 de 284.807)
- Features V1–V28 já são resultado de PCA (dados anonimizados)

---

## User Review Required

> [!IMPORTANT]
> **Download do Dataset:** O dataset será baixado via API do Kaggle (`kagglehub`). Você precisa ter o Kaggle configurado (`kaggle.json` com suas credenciais). Posso ajudá-lo a configurar se necessário.

> [!IMPORTANT]
> **Framework de Deep Learning:** O plano usa **PyTorch** para o notebook de Deep Learning. Se preferir **TensorFlow/Keras**, posso adaptar.

> [!IMPORTANT]
> **Idioma dos Notebooks:** Os notebooks serão escritos em **português** (comentários e markdown) com código em inglês (padrão da indústria). Se preferir tudo em inglês ou tudo em português, me avise.

---

## Open Questions

1. **Ambiente:** Você vai executar localmente ou no Google Colab? Isso afeta como configuramos o download do dataset.
2. **GPU:** Você tem GPU disponível para o treinamento de Deep Learning? (Afeta a configuração do PyTorch)
3. **Modelos adicionais:** Além dos modelos clássicos (Logistic Regression, Random Forest, XGBoost, SVM, KNN, LightGBM), há algum modelo específico que gostaria de incluir?

---

## Proposed Changes

### Estrutura do Projeto

```
c:\Users\Rafael\Desktop\ML\
├── data/                          # Dataset (baixado automaticamente)
│   └── creditcard.csv
├── notebooks/
│   ├── 01_ml_fraud_detection.ipynb    # Notebook de Machine Learning
│   └── 02_dl_fraud_detection.ipynb    # Notebook de Deep Learning
├── requirements.txt               # Dependências do projeto
└── README.md                      # Documentação do projeto
```

---

### Fase 1 — Setup do Projeto

#### [NEW] [requirements.txt](file:///c:/Users/Rafael/Desktop/ML/requirements.txt)
- Dependências: `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `xgboost`, `lightgbm`, `imbalanced-learn`, `torch`, `kagglehub`, `jupyter`

#### [NEW] [README.md](file:///c:/Users/Rafael/Desktop/ML/README.md)
- Descrição do projeto, instruções de setup, estrutura de pastas

---

### Fase 2 — Notebook de Machine Learning

#### [NEW] [01_ml_fraud_detection.ipynb](file:///c:/Users/Rafael/Desktop/ML/notebooks/01_ml_fraud_detection.ipynb)

O notebook seguirá este fluxo completo:

| Seção | Conteúdo |
|-------|----------|
| **1. Setup & Import** | Importação de libs, download do dataset via kagglehub |
| **2. EDA (Análise Exploratória)** | Distribuição das classes, estatísticas descritivas, correlações, distribuição de `Time` e `Amount`, análise de outliers |
| **3. Pré-processamento** | Normalização de `Time` e `Amount` (StandardScaler), remoção de colunas irrelevantes, split train/test estratificado |
| **4. Tratamento de Desbalanceamento** | SMOTE, Random UnderSampling, combinação (SMOTEENN) — comparação das estratégias |
| **5. Treinamento de Modelos** | Logistic Regression, Random Forest, XGBoost, LightGBM, SVM, KNN |
| **6. Avaliação & Comparação** | Confusion Matrix, Classification Report, ROC-AUC, PR-AUC, tabela comparativa |
| **7. Análise de Feature Importance** | Importância das features nos modelos tree-based |
| **8. Tuning de Hiperparâmetros** | GridSearchCV/RandomizedSearchCV no melhor modelo |
| **9. Conclusões** | Resumo dos resultados e insights |

---

### Fase 3 — Notebook de Deep Learning

#### [NEW] [02_dl_fraud_detection.ipynb](file:///c:/Users/Rafael/Desktop/ML/notebooks/02_dl_fraud_detection.ipynb)

| Seção | Conteúdo |
|-------|----------|
| **1. Setup & Import** | PyTorch, Dataset/DataLoader customizados |
| **2. Preparação dos Dados** | Reutilização do pré-processamento, criação de tensores, DataLoaders com WeightedRandomSampler |
| **3. Arquitetura da Rede Neural** | MLP com BatchNorm, Dropout, Residual connections |
| **4. Treinamento** | Loss function ponderada (class weights), Early Stopping, Learning Rate Scheduler |
| **5. Autoencoder para Anomaly Detection** | Abordagem não-supervisionada: treinar apenas com transações legítimas, detectar anomalias pelo erro de reconstrução |
| **6. Avaliação** | Métricas comparativas entre MLP e Autoencoder, comparação com os modelos ML |
| **7. Visualizações** | Loss curves, distribuição do erro de reconstrução, t-SNE dos embeddings |
| **8. Conclusões** | Quando usar DL vs ML clássico para este tipo de problema |

---

### Fase 4 — Artefatos Educacionais

#### [NEW] Explicação do Notebook ML
Artefato Markdown detalhado explicando:
- Por que cada etapa é necessária
- Teoria por trás de cada modelo (como funciona, prós/contras)
- Por que SMOTE e outras técnicas de balanceamento são importantes
- Interpretação das métricas (quando usar ROC-AUC vs PR-AUC)
- Decisões de design do pipeline

#### [NEW] Explicação do Notebook DL
Artefato Markdown detalhado explicando:
- Fundamentos de redes neurais (camadas, ativações, backpropagation)
- Por que usar BatchNorm e Dropout
- Como funciona um Autoencoder e por que é útil para anomaly detection
- Diferença entre abordagem supervisionada vs não-supervisionada
- Quando Deep Learning faz sentido vs ML clássico

---

### Fase 5 — Roadmaps de Estudo

#### [NEW] Roadmap de Machine Learning
Roadmap estruturado do zero ao avançado:
- Fundamentos matemáticos (Álgebra Linear, Estatística, Cálculo)
- Python para Data Science
- Algoritmos clássicos de ML
- Feature Engineering
- Avaliação de modelos
- Projetos práticos
- Recursos recomendados (cursos, livros, canais)

#### [NEW] Roadmap de Deep Learning
Roadmap estruturado do zero ao avançado:
- Pré-requisitos (ML básico, matemática)
- Redes Neurais fundamentais
- CNNs, RNNs, Transformers
- Frameworks (PyTorch/TensorFlow)
- Projetos práticos por complexidade
- Papers e recursos

---

## Verification Plan

### Automated Tests
- Execução das células do notebook ML para garantir que o pipeline roda sem erros
- Execução das células do notebook DL para validar treinamento e métricas

### Manual Verification
- Verificar que todos os gráficos são gerados corretamente
- Verificar que as métricas fazem sentido (PR-AUC > baseline, modelos convergem)
- Revisar os artefatos educacionais para clareza e precisão
- Confirmar que os roadmaps cobrem os tópicos essenciais

---

## Ordem de Execução

```mermaid
graph TD
    A["Fase 1: Setup do Projeto"] --> B["Fase 2: Notebook ML"]
    B --> C["Fase 3: Notebook DL"]
    C --> D["Fase 4: Artefatos Explicativos"]
    D --> E["Fase 5: Roadmaps de Estudo"]
    E --> F["Verificação Final"]
```

> [!NOTE]
> O checklist de progresso (task.md) será criado após a aprovação deste plano, servindo como guia durante toda a execução.
