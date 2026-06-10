# ✅ Checklist de Progresso — Credit Card Fraud Detection

> Guia de execução do projeto. Marque cada item conforme avança.
> Execute os notebooks na ordem indicada.

---

## Fase 1 — Setup do Projeto

- [x] `requirements.txt` criado
- [x] `README.md` criado
- [ ] Ambiente virtual criado (`.venv`)
- [ ] Dependências instaladas (`pip install -r requirements.txt`)
- [ ] Kaggle configurado (`~/.kaggle/kaggle.json`) **OU** CSV colocado em `data/creditcard.csv`

**Comando de setup:**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## Fase 2 — Notebook de Machine Learning

**Arquivo:** [notebooks/01_ml_fraud_detection.ipynb](notebooks/01_ml_fraud_detection.ipynb)

### Seções do notebook
- [ ] **Seção 1 — Setup:** libs importadas sem erros
- [ ] **Seção 1.1 — Download:** dataset carregado (`df.shape == (284807, 31)`)
- [ ] **Seção 2 — EDA:** todos os gráficos gerados
  - [ ] Distribuição das classes (barplot + pie)
  - [ ] Distribuição de Amount por classe
  - [ ] Distribuição de Time por classe
  - [ ] Mapa de correlação
  - [ ] Correlação das features com Class
- [ ] **Seção 3 — Pré-processamento:** `X_train`, `X_test` criados
- [ ] **Seção 4 — Balanceamento:** 4 estratégias visualizadas
- [ ] **Seção 5 — Treinamento:** 6 modelos treinados sem erros
  - [ ] Logistic Regression
  - [ ] Random Forest
  - [ ] XGBoost
  - [ ] LightGBM
  - [ ] SVM
  - [ ] KNN
- [ ] **Seção 6 — Avaliação:** tabela comparativa + curvas ROC/PR
- [ ] **Seção 7 — Feature Importance:** importâncias dos 3 modelos tree-based
- [ ] **Seção 8 — Tuning:** RandomizedSearchCV concluído
- [ ] **Seção 9 — Conclusões:** lidas e compreendidas

**Verificação de sanidade (métricas esperadas):**
```
Mínimo aceitável:  PR-AUC > 0.60
Bom:               PR-AUC > 0.75
Excelente:         PR-AUC > 0.85
```

---

## Fase 3 — Notebook de Deep Learning

**Arquivo:** [notebooks/02_dl_fraud_detection.ipynb](notebooks/02_dl_fraud_detection.ipynb)

### Seções do notebook
- [ ] **Seção 1 — Setup:** PyTorch carregado, device confirmado (CPU ou GPU)
- [ ] **Seção 2 — Dados:** DataLoaders criados
- [ ] **Seção 3 — MLP:** arquitetura definida e treinada
  - [ ] FraudMLP instanciado com sucesso
  - [ ] FocalLoss definida
  - [ ] Loop de treinamento executado até early stopping
  - [ ] Curvas de treinamento geradas
  - [ ] Avaliação no teste concluída
- [ ] **Seção 4 — Autoencoder:** treinado apenas com legítimas
  - [ ] Autoencoder instanciado
  - [ ] Treinamento concluído
  - [ ] Distribuição do erro de reconstrução gerada
  - [ ] Threshold ótimo calculado
- [ ] **Seção 5 — Comparação:** tabela MLP vs Autoencoder
- [ ] **Seção 6 — Visualizações:** t-SNE + distribuição de erros
- [ ] **Seção 7 — Conclusões:** lidas e compreendidas

**Verificação de sanidade:**
```
MLP PR-AUC > 0.70 (supervisionado, deve ser bom)
Autoencoder PR-AUC > 0.30 (não-supervisionado, mais limitado)
```

---

## Fase 4 — Artefatos Educacionais

- [x] [docs/explicacao_notebook_ml.md](docs/explicacao_notebook_ml.md) — criado
- [x] [docs/explicacao_notebook_dl.md](docs/explicacao_notebook_dl.md) — criado
- [ ] Leitura do artefato ML — após completar o notebook ML
- [ ] Leitura do artefato DL — após completar o notebook DL

---

## Fase 5 — Roadmaps de Estudo

- [x] [docs/roadmap_machine_learning.md](docs/roadmap_machine_learning.md) — criado
- [x] [docs/roadmap_deep_learning.md](docs/roadmap_deep_learning.md) — criado

**Próximos passos de estudo sugeridos (baseado no projeto):**
- [ ] Implementar Logistic Regression do zero em NumPy (Roadmap ML — Fase 3.2)
- [ ] Implementar backpropagation manual (Roadmap DL — Fase 1.3)
- [ ] Estudar XGBoost em profundidade (Roadmap ML — Fase 4.1)
- [ ] Implementar Autoencoder com VAE (Roadmap DL — Fase 3.3)
- [ ] Fazer 1 competição no Kaggle com estes algoritmos

---

## Verificação Final

- [ ] Todos os notebooks executam sem erros do início ao fim
- [ ] Todos os gráficos são gerados corretamente
- [ ] Métricas de PR-AUC estão acima do baseline (0.172%)
- [ ] Comparação final ML vs DL documentada

---

## Estrutura Final do Projeto

```
ML/
├── data/
│   └── creditcard.csv              ← baixado automaticamente
├── notebooks/
│   ├── 01_ml_fraud_detection.ipynb ← Fase 2 ✅
│   └── 02_dl_fraud_detection.ipynb ← Fase 3 ✅
├── docs/
│   ├── explicacao_notebook_ml.md   ← Fase 4 ✅
│   ├── explicacao_notebook_dl.md   ← Fase 4 ✅
│   ├── roadmap_machine_learning.md ← Fase 5 ✅
│   └── roadmap_deep_learning.md    ← Fase 5 ✅
├── requirements.txt                ← Fase 1 ✅
├── README.md                       ← Fase 1 ✅
├── task.md                         ← este arquivo ✅
└── generate_notebooks.py           ← script gerador (pode deletar)
```

---

## Notas de Execução

> Adicione aqui observações ao executar os notebooks:

```
Data de início:
Ambiente: local / Colab
GPU disponível: sim / não

Notebook ML — resultados:
  Melhor modelo: ___________
  PR-AUC: ___________
  F1: ___________

Notebook DL — resultados:
  MLP PR-AUC: ___________
  Autoencoder PR-AUC: ___________
  Épocas até early stopping: ___________

Observações:

```
