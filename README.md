# 💳 Credit Card Fraud Detection — ML & Deep Learning

Projeto completo de detecção de fraude em cartão de crédito, comparando modelos
de **Machine Learning clássico** e **Deep Learning**, com foco didático para quem
está aprofundando os conhecimentos na área.

---

## 📊 Sobre o Dataset

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (`mlg-ulb`)

| Característica | Valor |
|---|---|
| Transações | 284.807 |
| Período | 2 dias (set/2013, Europa) |
| Colunas | 31 (`Time`, `V1`–`V28`, `Amount`, `Class`) |
| Fraudes | 492 (**0.172%** — altamente desbalanceado) |
| Anonimização | `V1`–`V28` são componentes de **PCA** |

> ⚠️ O desbalanceamento extremo é o coração deste projeto. Acurácia é uma métrica
> **enganosa** aqui (um modelo que prevê "tudo legítimo" acerta 99.8%). Por isso
> usamos **PR-AUC**, **Recall** e **F1** como métricas principais.

---

## 🗂️ Estrutura do Projeto

```
ML/
├── data/                              # Dataset (baixado automaticamente)
│   └── creditcard.csv
├── notebooks/
│   ├── 01_ml_fraud_detection.ipynb    # Pipeline de Machine Learning
│   └── 02_dl_fraud_detection.ipynb    # Pipeline de Deep Learning
├── docs/
│   ├── explicacao_notebook_ml.md      # Explicação detalhada do notebook ML
│   ├── explicacao_notebook_dl.md      # Explicação detalhada do notebook DL
│   ├── roadmap_machine_learning.md    # Roadmap de estudo: ML do zero
│   └── roadmap_deep_learning.md       # Roadmap de estudo: DL do zero
├── requirements.txt
├── task.md                            # Checklist de progresso do projeto
└── README.md
```

---

## 🚀 Setup

### 1. Criar ambiente virtual (recomendado)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Instalar dependências

```powershell
pip install -r requirements.txt
```

### 3. Configurar credenciais do Kaggle

O dataset é baixado via `kagglehub`. Você precisa de uma conta no Kaggle:

1. Acesse [kaggle.com](https://www.kaggle.com) → **Account** → **Create New API Token**
2. Isso baixa um arquivo `kaggle.json`
3. Coloque-o em: `C:\Users\<seu-usuario>\.kaggle\kaggle.json`

> 💡 **Alternativa sem Kaggle:** baixe o CSV manualmente da página do dataset e
> coloque em `data/creditcard.csv`. Os notebooks detectam o arquivo local e
> pulam o download automático.

### 4. Rodar os notebooks

```powershell
jupyter notebook
```

Execute na ordem: **`01_ml_fraud_detection.ipynb`** → **`02_dl_fraud_detection.ipynb`**.

---

## 🧭 Por onde começar?

| Se você quer... | Comece por... |
|---|---|
| Entender o pipeline de ML passo a passo | [docs/explicacao_notebook_ml.md](docs/explicacao_notebook_ml.md) |
| Entender redes neurais e autoencoders | [docs/explicacao_notebook_dl.md](docs/explicacao_notebook_dl.md) |
| Estudar ML do zero | [docs/roadmap_machine_learning.md](docs/roadmap_machine_learning.md) |
| Estudar DL do zero | [docs/roadmap_deep_learning.md](docs/roadmap_deep_learning.md) |
| Acompanhar o progresso do projeto | [task.md](task.md) |

---

## 🔬 O que cada notebook cobre

### `01_ml_fraud_detection.ipynb` — Machine Learning
EDA → Pré-processamento → Tratamento de desbalanceamento (SMOTE, UnderSampling,
SMOTEENN) → Treino de 6 modelos (Logistic Regression, Random Forest, XGBoost,
LightGBM, SVM, KNN) → Avaliação comparativa (ROC-AUC, PR-AUC, F1) → Feature
importance → Tuning de hiperparâmetros → Conclusões.

### `02_dl_fraud_detection.ipynb` — Deep Learning
MLP supervisionado (BatchNorm, Dropout, class weights, early stopping) +
Autoencoder não-supervisionado para anomaly detection → Comparação entre as
abordagens e contra os modelos clássicos → Visualizações (loss curves, erro de
reconstrução, t-SNE).

---

## 🛠️ Tecnologias

`Python` · `pandas` · `scikit-learn` · `XGBoost` · `LightGBM` ·
`imbalanced-learn` · `PyTorch` · `matplotlib` · `seaborn`

---

## 📝 Licença

Projeto educacional. O dataset pertence ao [Machine Learning Group — ULB](https://mlg.ulb.ac.be).
