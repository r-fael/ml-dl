# 📘 Explicação Detalhada — Notebook de Deep Learning

> Este documento explica o **porquê** de cada decisão no notebook `02_dl_fraud_detection.ipynb`.
> Foco no raciocínio por trás das arquiteturas, técnicas e escolhas de design.

---

## Fundamentos: O que é uma Rede Neural?

### A neurona artificial
Uma neurona recebe entradas, aplica pesos, soma e passa por uma função de ativação:

```
y = f( w₁x₁ + w₂x₂ + ... + wₙxₙ + b )
     ↑                                ↑
  ativação                          bias
```

O **bias** permite deslocar a função, tornando o modelo mais flexível.
A **função de ativação** introduz não-linearidade — sem ela, múltiplas camadas
seriam equivalentes a uma só (combinação de funções lineares ainda é linear).

### De uma neurona a uma rede
Uma **rede neural densa (MLP)** é uma sequência de camadas de neurônios:

```
Input (30 features)
      ↓
Camada 1: 256 neurônios  → ReLU
      ↓
Camada 2: 128 neurônios  → ReLU
      ↓
Camada 3: 64 neurônios   → ReLU
      ↓
Output: 2 neurônios (logits para cada classe)
      ↓
Softmax → probabilidades
```

### Backpropagation — como a rede aprende?

1. **Forward pass:** dados percorrem a rede, gera predição
2. **Loss:** calcula o erro (quão errada foi a predição)
3. **Backward pass:** usando a regra da cadeia do cálculo, calcula o gradiente da loss em relação a **cada peso**
4. **Otimização:** ajusta cada peso na direção oposta ao gradiente

```
w ← w - η × ∂L/∂w
              ↑
          gradiente da loss
          em relação ao peso
```

Repete por N épocas até a loss convergir.

---

## Seção 1 — Setup: GPU vs CPU

```python
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
```

### Por que GPU faz diferença?
Treinamento de redes neurais envolve multiplicações de matrizes em alta escala.
GPUs têm milhares de cores pequenos, otimizados para essas operações em paralelo.
CPUs têm poucos cores poderosos, ótimos para tarefas sequenciais.

Para este dataset (relativamente pequeno), a diferença não é enorme.
Em datasets de milhões de amostras, a GPU pode ser 10-100x mais rápida.

---

## Seção 2 — Preparação dos Dados

### Dataset e DataLoader do PyTorch

```python
class FraudDataset(Dataset):
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
```

**Dataset:** abstração que define como acessar um item pelo índice.

**DataLoader:** carrega mini-batches automaticamente, com shuffle, paralelismo,
e amostragem personalizada. O SGD (e variantes) precisa de mini-batches.

### Por que mini-batches em vez de todos os dados de uma vez?
- **Memória:** o dataset inteiro pode não caber na GPU
- **Velocidade:** atualiza os pesos mais frequentemente
- **Generalização:** o "ruído" dos mini-batches tem efeito regularizador (evita overfitting)

Batch size típico: 32–512. Aqui usamos 512 (dataset tabular pequeno).

### WeightedRandomSampler — balanceamento sem SMOTE

```python
class_weights = 1.0 / class_counts
sample_weights = class_weights[y_train]
sampler = WeightedRandomSampler(weights=sample_weights, ...)
```

Em vez de gerar dados sintéticos (SMOTE), o sampler **sobre-amostra** a classe
minoritária durante o carregamento. Em cada batch, a proporção de fraudes é ~50%.

Vantagem: não distorce o dataset, apenas muda a frequência de amostragem.

### Conjunto de Validação

Dividimos em **treino / validação / teste**:
- **Treino:** o modelo vê esses dados para aprender
- **Validação:** monitoramos o desempenho durante o treino (early stopping, lr scheduler)
- **Teste:** avaliação final — o modelo **nunca** viu esses dados

Por que não usar o teste para monitorar? Porque você tomaria decisões (quando parar,
qual lr usar) baseadas no teste — e o modelo vazaria informação do teste para o treino.

---

## Seção 3 — MLP Supervisionado

### BatchNorm — Batch Normalization

```python
nn.BatchNorm1d(dim)
```

**O problema:** à medida que os pesos mudam, a distribuição das ativações muda
também. As camadas mais profundas ficam "confusas" porque o que recebem muda o tempo todo.
Isso se chama **Internal Covariate Shift**.

**A solução:** normalizar as ativações de cada batch para ter média 0 e desvio 1:

```
x_norm = (x - μ_batch) / (σ_batch + ε)
y = γ × x_norm + β   ← γ e β são aprendidos
```

**Benefícios:**
- Treino mais estável e rápido
- Permite learning rates maiores
- Tem leve efeito regularizador

### Dropout

```python
nn.Dropout(p=0.3)
```

**O problema:** overfitting — o modelo memoriza o treino mas não generaliza.

**A solução:** durante o treino, "apaga" aleatoriamente 30% dos neurônios a cada
forward pass. Cada passada usa uma sub-rede diferente.

```
Treino:  [1, 0, 1, 1, 0, 1, 0, 1]  ← máscara aleatória
Teste:   [1, 1, 1, 1, 1, 1, 1, 1]  ← todos ativos (pesos × (1-p))
```

**Intuição:** força a rede a aprender representações redundantes — nenhum neurônio
pode se "especializar demais" porque pode ser desligado a qualquer momento.

**Dropout = 0 durante inferência:** chamamos `model.eval()` antes de avaliar.

### Residual Connections (ResNet)

```python
def forward(self, x):
    return self.relu(x + self.block(x))
```

**O problema do vanishing gradient:** em redes profundas, o gradiente se torna
tão pequeno nas camadas iniciais que elas quase não aprendem.

**A solução (He et al., 2015):** adicionar a identidade (`x`) à saída do bloco.
O gradiente agora tem um caminho "direto" para fluir (o `+x`), evitando que
ele desapareça.

```
Sem residual:  x → [camadas] → f(x)
Com residual:  x → [camadas] → f(x) + x = f(x) + identidade
```

Mesmo que `f(x) ≈ 0`, o gradiente ainda flui pelo caminho direto.

### Focal Loss

```python
focal = alpha × (1 - pt)^gamma × CrossEntropy
```

**O problema:** em dados desbalanceados, a loss é dominada pelos exemplos fáceis
(legítimas). O modelo aprende rápido a classificar legítimas e "ignora" as fraudes.

**A solução:** penalizar mais os exemplos onde o modelo está *errado com alta confiança*:
- `pt` = probabilidade da classe correta (alta = modelo confiante e certo)
- `(1 - pt)^gamma` = peso do exemplo (baixo se fácil, alto se difícil)
- `gamma=2` é o padrão da literatura (Lin et al., RetinaNet 2017)

Exemplo:
```
Fraude que o modelo acha 90% legítima → pt=0.1 → fator = (1-0.1)^2 = 0.81 → alta penalidade
Legítima que o modelo acha 95% legítima → pt=0.95 → fator = (0.05)^2 = 0.0025 → baixa penalidade
```

### AdamW — otimizador moderno

Adam combina duas ideias:
1. **Momentum:** acumula gradientes passados para dar "impulso" em direções consistentes
2. **RMSProp:** adapta o learning rate por parâmetro (parâmetros com gradientes grandes recebem lr menor)

**AdamW** adiciona **weight decay** (regularização L2) de forma correta — separado
do gradiente, não misturado nele como no Adam padrão.

```python
optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
```

### Learning Rate Scheduler

```python
scheduler = ReduceLROnPlateau(optimizer, mode='max', patience=5, factor=0.5)
```

Se a métrica de validação não melhora em 5 épocas, reduz o lr pela metade.

**Por que reduzir o lr?** No início do treino, lr grande permite exploração.
Perto da convergência, lr grande causa oscilação em torno do mínimo. Reduzir
permite um ajuste fino.

### Early Stopping

```python
if val_pr > best_pr_auc:
    best_state = model.state_dict()
    patience_counter = 0
else:
    patience_counter += 1
    if patience_counter >= PATIENCE:
        break
```

Salva o melhor estado do modelo e para quando a validação não melhora por N épocas.

**Por que salvar o estado e não apenas parar?**
Após o melhor epoch, o modelo pode degradar (overfitting). Restauramos o melhor
estado para garantir que usamos o modelo no seu pico de desempenho.

### Gradient Clipping

```python
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
```

Limita a norma dos gradientes a 1.0. Previne **exploding gradients** — quando
um gradiente muito grande faz os pesos "explodir" para valores absurdos.

---

## Seção 4 — Autoencoder para Anomaly Detection

### O que é um Autoencoder?

```
Input (30) → Encoder → Bottleneck (8) → Decoder → Reconstrução (30)
```

É uma rede treinada para **reconstruir sua própria entrada**, forçada a comprimir
a informação em um espaço de menor dimensão (bottleneck).

O objetivo é: `Reconstrução ≈ Input`

A loss é o **MSE (Mean Squared Error)** entre input e reconstrução:
```
L = (1/n) × Σ (xᵢ - x̂ᵢ)²
```

### Por que funciona para anomaly detection?

Treinamos **apenas com transações legítimas**. O encoder aprende a representar
os padrões de transações normais no espaço de 8 dimensões.

Quando uma **fraude** passa pelo autoencoder:
- O encoder tenta comprimi-la em 8 dimensões
- Mas o espaço latente só foi otimizado para transações normais
- A compressão é ruim → a reconstrução é ruim → **alto erro de reconstrução**

```
Legítima: Input → Encoder → Bottleneck → Decoder → Reconstrução ≈ Input  (erro baixo)
Fraude:   Input → Encoder → Bottleneck → Decoder → Reconstrução ≠ Input  (erro alto)
```

O erro de reconstrução vira o **score de anomalia**.

### BatchNorm no encoder e decoder
Mesmo raciocínio da seção 3: estabiliza o treinamento, especialmente importante
no autoencoder onde os gradientes percorrem mais camadas (encoder + decoder).

### Escolha do tamanho do bottleneck (8 dimensões)
- Muito pequeno (< 4): compressão muito agressiva, perde informações legítimas, alto erro mesmo para normais
- Muito grande (> 16): o decoder tem facilidade demais para reconstruir, fraudes também são bem reconstruídas
- 8 é um ponto de equilíbrio que força o modelo a aprender apenas os padrões mais importantes

### Por que apenas legítimas no treino?
Se treinássemos com fraudes também, o modelo aprenderia a reconstruir fraudes igualmente bem —
e não haveria diferença no erro de reconstrução.

Em cenários reais, isso é vantajoso: às vezes você não tem exemplos rotulados de fraudes,
ou novos tipos de fraude surgem (drift). O autoencoder detecta qualquer anomalia, não só
os padrões de fraude que já viu.

### Threshold: como decidir o ponto de corte?
O threshold separa "anomalia" (fraude) de "normal" (legítimo). Calculamos o
threshold que **maximiza o F1-score** no conjunto de validação/teste.

**Trade-off:**
- Threshold baixo → mais alertas → mais fraudes detectadas (Recall alto) mas mais falsos positivos (Precision baixo)
- Threshold alto → menos alertas → menos falsos positivos (Precision alto) mas mais fraudes passam (Recall baixo)

A escolha depende do custo de negócio: para fraude, geralmente priorizamos Recall.

---

## Seção 5 — Avaliação Comparativa

### MLP vs Autoencoder: quando cada um ganha?

**MLP ganha quando:**
- Temos labels de fraude disponíveis (supervisionado)
- O padrão de fraude é estável (não muda muito com o tempo)
- Precisamos de máxima performance

**Autoencoder ganha quando:**
- Não temos labels (ou temos muito poucas)
- Fraudes mudam de padrão com o tempo ("concept drift")
- Queremos detectar anomalias genéricas, não só fraudes conhecidas
- O sistema precisa ser robusto a novos tipos de ataque

### Por que o MLP quase sempre supera o Autoencoder neste dataset?
O Autoencoder joga "fora" a informação de labels — usa apenas os exemplos legítimos.
O MLP usa **todos** os exemplos e tem o sinal direto de qual é fraude e qual não é.

Para este dataset específico, a distinção entre fraudes e legítimas está clara nas
features V1–V28 — uma informação que o MLP explora diretamente.

---

## Seção 6 — Visualizações

### t-SNE — por que projetar em 2D?

**t-SNE (t-distributed Stochastic Neighbor Embedding)** é uma técnica de redução
de dimensionalidade não-linear. Preserva a estrutura local dos dados: pontos próximos
em alta dimensão ficam próximos em 2D.

**Para que serve aqui?**
Visualizar se as fraudes formam clusters separados das legítimas no espaço de
embeddings do MLP. Se o MLP aprendeu boas representações, devemos ver uma
separação visual clara.

**Limitações do t-SNE:**
- Não preserva distâncias globais — apenas relações locais
- Não-determinístico (resultados variam com seed)
- Lento em datasets grandes (O(n log n) com Barnes-Hut)
- Não pode ser usado para transformar novos dados

**Por que amostramos 5000 pontos?**
t-SNE é custoso — em 57k pontos de teste levaria muito tempo.
Uma amostra representativa é suficiente para visualização.

### Distribuição do erro de reconstrução
Este gráfico é a "radiografia" do autoencoder. Se ele funciona bem, devemos ver:
- **Legítimas:** curva estreita e baixa (erro consistentemente baixo)
- **Fraudes:** curva mais dispersa e deslocada à direita (erros mais altos)

Quanto maior a separação entre as duas distribuições, melhor o autoencoder.
O threshold ideal está na região de sobreposição mínima.

---

## Seção 7 — Conclusões: DL vs ML Clássico

### Quando usar Deep Learning?

| Situação | Recomendação |
|---|---|
| Dataset tabular < 1M linhas | ML clássico (XGBoost, LightGBM) |
| Dataset tabular > 1M linhas | DL pode competir |
| Features brutas (imagens, texto, áudio) | DL é obrigatório |
| Problema não-supervisionado | Autoencoder, VAE, etc. |
| Interpretabilidade necessária | ML clássico + SHAP |
| Latência baixa necessária | ML clássico |
| Novos padrões de fraude constantes | Autoencoder |

### Por que XGBoost ainda domina em dados tabulares?
1. **Features já engenhadas:** V1–V28 são PCA — a representação já é boa
2. **Tamanho do dataset:** 284k amostras é "médio" para DL (precisa de milhões para brilhar)
3. **Induction bias:** árvores são naturalmente boas com features categóricas e numéricas mistas
4. **Regularização embutida:** menos hiperparam para tunar

Deep Learning brilha quando há **muitos dados** e as features são **brutas** (pixels, caracteres).
Quando alguém já fez o trabalho de engenharia de features (como PCA), ML clássico tende a ganhar.

---

## Glossário Rápido

| Termo | Definição |
|---|---|
| **Epoch** | Uma passagem completa pelo dataset de treino |
| **Batch** | Subconjunto de amostras processado de uma vez |
| **Learning rate (η)** | Tamanho do passo na atualização dos pesos |
| **Loss** | Função que mede o erro do modelo |
| **Gradiente** | Derivada da loss em relação aos pesos |
| **Overfitting** | Modelo memoriza treino, não generaliza |
| **Underfitting** | Modelo é simples demais para capturar padrões |
| **Embedding** | Representação densa em menor dimensão |
| **Bottleneck** | Camada com menor dimensão num autoencoder |
| **Latent space** | Espaço das representações comprimidas |
| **Logits** | Saída bruta da rede (antes do softmax/sigmoid) |

> **Próximo passo:** veja os roadmaps em `roadmap_machine_learning.md` e
> `roadmap_deep_learning.md` para estruturar seus estudos do zero ao avançado.
