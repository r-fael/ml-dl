# 🗺️ Roadmap de Deep Learning — Do Zero ao Avançado

> Guia para quem já tem bases de ML e quer aprofundar em redes neurais.
> Pré-requisito recomendado: Fases 1–3 do Roadmap de ML.

---

## Visão Geral

```
Fase 1 → Fundamentos de Redes Neurais
Fase 2 → Frameworks: PyTorch
Fase 3 → Arquiteturas Clássicas (CNN, RNN)
Fase 4 → Transformers & Atenção
Fase 5 → Projetos por Domínio
Fase 6 → Técnicas Avançadas
Fase 7 → MLOps para Deep Learning
Fase 8 → Frontier: LLMs, Diffusion, RL
```

**Tempo estimado (1h/dia):**
- Fases 1–2: 1–2 meses (base prática)
- Fases 3–4: mais 2–3 meses (competente)
- Fases 5–8: ongoing (especialista)

---

## Fase 1 — Fundamentos de Redes Neurais

### 1.1 Do Neurônio à Rede

**Perceptron (1957, Rosenblatt):**
```
y = f(w·x + b)
f = step function (0 ou 1)
```
Só resolve problemas linearmente separáveis. O XOR mostrou sua limitação.

**Multilayer Perceptron (MLP):**
Adicionando camadas ocultas e funções de ativação não-lineares, a rede
consegue aproximar *qualquer função contínua* (Teorema da Aproximação Universal).

**Funções de ativação — por que importam:**
```
Sem ativação: f(W₂ · f(W₁ · x)) = W₂ · (W₁ · x) = Wx
              (n camadas = 1 camada linear — inútil!)
```

Com ativações não-lineares, cada camada transforma o espaço de forma não-linear,
permitindo representar fronteiras de decisão arbitrariamente complexas.

**Principais ativações:**

| Ativação | Fórmula | Uso típico |
|---|---|---|
| Sigmoid | 1/(1+e^{-x}) | Output binário, gates de LSTM |
| Tanh | (e^x - e^{-x})/(e^x + e^{-x}) | RNNs (saída em [-1,1]) |
| ReLU | max(0, x) | Camadas ocultas (padrão atual) |
| Leaky ReLU | max(αx, x) | Evita "dead neurons" |
| GELU | x·Φ(x) | Transformers (BERT, GPT) |
| Softmax | e^{xᵢ}/Σe^{xⱼ} | Output multiclasse |

**Por que ReLU domina:**
- Gradiente é 1 (x>0) ou 0 (x<0) — sem vanishing gradient nas primeiras camadas
- Computacionalmente simples
- Induz sparsidade (muitos neurônios inativos = representação eficiente)

---

### 1.2 Loss Functions

**Para classificação:**
```
Binary Cross-Entropy:   L = -[y·log(ŷ) + (1-y)·log(1-ŷ)]
Cross-Entropy:          L = -Σ yₖ·log(ŷₖ)
Focal Loss:             L = -α(1-ŷ)^γ · log(ŷ)   (para desbalanceamento)
```

**Para regressão:**
```
MSE:  L = (y - ŷ)²
MAE:  L = |y - ŷ|
Huber: MAE para outliers, MSE para pontos normais
```

**Para autoencoders:**
```
Reconstruction Loss:  L = ||x - x̂||²   (MSE entre input e output)
```

**Como escolher:**
- Classificação binária → Binary Cross-Entropy
- Classificação multiclasse → Cross-Entropy
- Desbalanceamento extremo → Focal Loss
- Regressão sensível a outliers → Huber ou MAE
- Regressão com distribuição normal → MSE

---

### 1.3 Backpropagation

**A regra da cadeia aplicada a redes:**

```
L → layer N → layer N-1 → ... → layer 1 → x
```

Backprop calcula `∂L/∂wᵢⱼ` para cada peso, da última camada à primeira,
usando a regra da cadeia recursivamente:

```
∂L/∂w₁ = ∂L/∂z₂ · ∂z₂/∂a₁ · ∂a₁/∂z₁ · ∂z₁/∂w₁
```

**Você precisa implementar uma vez.** Depois de implementar backprop manualmente
em NumPy, você entenderá PyTorch autograd muito melhor.

**Recursos para implementar:**
- Andrej Karpathy — *micrograd* (130 linhas, motor completo)
- 3Blue1Brown — Backpropagation series

---

### 1.4 Otimizadores

**SGD (Stochastic Gradient Descent):**
```
w ← w - η·∇L
```
Simples, mas lento e sensível ao learning rate.

**Momentum:**
```
v ← βv + (1-β)·∇L
w ← w - η·v
```
Acumula gradiente para superar platôs e oscilações.

**RMSProp:**
```
s ← βs + (1-β)·(∇L)²
w ← w - η·∇L/√(s+ε)
```
Adapta lr por parâmetro — parâmetros com gradientes grandes recebem lr menor.

**Adam = Momentum + RMSProp:**
```
m ← β₁m + (1-β₁)·∇L        (primeiro momento)
v ← β₂v + (1-β₂)·(∇L)²     (segundo momento)
w ← w - η·m̂/√(v̂+ε)         (m̂, v̂ = corrected)
```
Padrão de facto para a maioria dos problemas.

**AdamW = Adam + Weight Decay correto:**
```
w ← w - η·(m̂/√(v̂+ε) + λw)
```
Regularização L2 aplicada diretamente nos pesos, não misturada no gradiente.

**Regra de ouro:**
- Comece com AdamW, lr=1e-3
- Se não convergir: reduza lr, mude para SGD com momentum
- Use ReduceLROnPlateau ou cosine annealing

---

### 1.5 Regularização em Redes Neurais

**Dropout:**
- Durante treino: desativa neurônios aleatoriamente com probabilidade p
- Durante inferência: multiplica pesos por (1-p)
- Efeito: cada mini-batch usa uma sub-rede diferente → ensemble implícito

**Weight Decay (L2):**
- Adiciona `λ||w||²` à loss
- Penaliza pesos grandes → modelos mais simples

**Batch Normalization:**
- Normaliza ativações de cada batch
- Efeito regularizador secundário (adiciona ruído)
- Principalmente melhora velocidade e estabilidade do treino

**Data Augmentation:**
- Transforma amostras de treino (rotação, flip, crop, ruído)
- Aumenta artificialmente a diversidade do dataset

**Early Stopping:**
- Para o treino quando validação para de melhorar
- O modelo mais simples que resolve o problema (princípio de Occam)

---

## Fase 2 — PyTorch

> PyTorch é o framework dominante em pesquisa e está crescendo em produção.
> É mais Pythônico e flexível que TensorFlow para entender o que está acontecendo.

### 2.1 Tensores — o NumPy da GPU

```python
import torch

# Criação
x = torch.tensor([1.0, 2.0, 3.0])
x = torch.zeros(3, 4)
x = torch.randn(3, 4)   # normal padrão

# GPU
x = x.to('cuda')
x = x.cuda()

# Gradientes
x = torch.randn(3, 4, requires_grad=True)
y = x.sum()
y.backward()      # calcula ∂y/∂x
x.grad            # tensor com gradientes

# Autograd detach
with torch.no_grad():
    z = model(x)  # sem rastrear gradientes (inferência)
```

### 2.2 nn.Module — bloco de construção

```python
class MyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 256)
        self.fc2 = nn.Linear(256, 10)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)

model = MyNet()
model.train()    # ativa dropout, batchnorm em modo treino
model.eval()     # desativa
```

### 2.3 Dataset e DataLoader

```python
class MeuDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

loader = DataLoader(
    MeuDataset(X_train, y_train),
    batch_size=64,
    shuffle=True,
    num_workers=4    # carregamento paralelo
)
```

### 2.4 Loop de Treinamento

```python
for epoch in range(EPOCHS):
    model.train()
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)

        optimizer.zero_grad()          # zera gradientes
        logits = model(X_batch)        # forward
        loss = criterion(logits, y_batch)  # calcula loss
        loss.backward()                # backprop
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # gradient clip
        optimizer.step()               # atualiza pesos

    # Validação
    model.eval()
    with torch.no_grad():
        val_loss = ...
```

**Recursos:**
- 📖 PyTorch Documentation — Learn the Basics (tutorial oficial)
- 📹 Andrej Karpathy — Neural Networks: Zero to Hero (YouTube) ← melhor série de DL
- 📖 *Deep Learning with PyTorch* (Viehmann et al.) — gratuito em pdf

---

## Fase 3 — Arquiteturas Clássicas

### 3.1 CNNs — Convolutional Neural Networks

**Para que serve:** imagens, séries temporais 1D, qualquer dado com estrutura espacial/local.

**Convolution:**
```
Filtro (kernel) desliza sobre a imagem, calculando produto interno local.
Input: (H, W, C) → Saída: (H', W', F) onde F = número de filtros
```

**O que as CNNs aprendem:**
- Camadas iniciais: bordas, texturas básicas
- Camadas médias: formas, partes de objetos
- Camadas finais: objetos completos, conceitos

**Blocos essenciais:**
- `Conv2d` → `BatchNorm2d` → `ReLU` → `MaxPool2d`
- Stride: controla o "passo" do filtro (reduz dimensionalidade)
- Padding: preserva dimensões espaciais

**Arquiteturas para estudar (em ordem):**
1. **LeNet-5 (1998):** a primeira CNN prática — implemente do zero
2. **AlexNet (2012):** venceu ImageNet, início da era DL
3. **VGG (2014):** pilha de convoluções 3×3 — simples e eficaz
4. **ResNet (2015):** residual connections — treina redes de 100+ camadas
5. **EfficientNet (2019):** melhor scaling de arquitetura

---

### 3.2 RNNs — Recurrent Neural Networks

**Para que serve:** sequências — texto, séries temporais, áudio.

**O problema:** RNNs simples sofrem de vanishing gradient em sequências longas.

**LSTM (Long Short-Term Memory, 1997):**
```
Portas controlam o fluxo de informação:
- Forget gate: o que esquecer do estado anterior
- Input gate: o que adicionar ao estado
- Output gate: o que passar para o próximo passo
```

O LSTM mantém dois estados: `cell state` (memória longa) e `hidden state` (memória curta).

**GRU (Gated Recurrent Unit):**
Simplificação do LSTM com 2 portas. Mais rápido, performance similar.

**Quando ainda usar RNNs:**
Em 2024, Transformers dominam quase tudo. RNNs ainda são úteis para:
- Dispositivos com restrições de memória
- Streaming (processar token a token)
- Modelos como Mamba (state-space models)

---

### 3.3 Autoencoders (revisão aprofundada)

**Variantes importantes:**

**Denoising Autoencoder:**
- Adiciona ruído ao input, treina para reconstruir o original
- Aprende representações mais robustas

**Variational Autoencoder (VAE):**
- Bottleneck é uma distribuição (μ, σ), não um ponto
- Permite *gerar* novas amostras (modelo generativo)
- Loss = reconstruction + KL divergence

**Sparse Autoencoder:**
- Força representação esparsa (poucos neurônios ativos)
- Usados em interpretabilidade de LLMs (Anthropic, 2024)

---

## Fase 4 — Transformers & Atenção

> A arquitetura que dominou toda a IA moderna. Entender Transformers é essencial.

### 4.1 Atenção — o mecanismo central

**Intuição:** ao processar uma palavra, quais outras palavras da sentença devo "olhar"?

```
Attention(Q, K, V) = softmax(QK^T / √d_k) · V
                            ↑
                   escala para gradientes estáveis
```

- **Q (Query):** "o que estou procurando?"
- **K (Key):** "o que cada posição pode oferecer?"
- **V (Value):** "o que cada posição realmente contém?"

**Self-attention:** Q, K, V vêm da mesma sequência — cada posição atende a todas.
**Cross-attention:** Q vem de uma fonte, K e V de outra (ex: encoder-decoder).

### 4.2 Multi-Head Attention

```
MultiHead(Q, K, V) = Concat(head₁, ..., headₕ) · W^O
headᵢ = Attention(QWᵢ^Q, KWᵢ^K, VWᵢ^V)
```

Múltiplas "cabeças" de atenção capturam diferentes tipos de relações simultaneamente.
Uma cabeça pode aprender sintaxe, outra semântica, outra correferência.

### 4.3 Arquitetura Transformer Completa

```
Encoder:
  Input → Embedding + Positional Encoding
        → N × [Multi-Head Self-Attention + Add&Norm
               + Feed-Forward + Add&Norm]
        → Representações contextuais

Decoder (para seq2seq):
  Output → Embedding + Positional Encoding
         → N × [Masked Self-Attention + Add&Norm
                + Cross-Attention (Q=dec, K=V=enc) + Add&Norm
                + Feed-Forward + Add&Norm]
         → Linear + Softmax → Tokens
```

**Positional Encoding:** Transformers não têm senso de ordem (attention é uma função de conjunto).
PE adiciona informação de posição via senos e cossenos de diferentes frequências.

### 4.4 Modelos pré-treinados

**BERT (Encoder-only, 2018):**
- Pré-treino: Masked Language Model + Next Sentence Prediction
- Use para: classificação, extração, NER, Q&A
- Fine-tuning: adicionar cabeça de classificação

**GPT (Decoder-only, 2018–present):**
- Pré-treino: next token prediction
- Use para: geração de texto, chatbots, código
- Fine-tuning/RLHF: para instrução following

**ViT — Vision Transformer (2020):**
- Divide imagem em patches → cada patch = token
- Mesmo Transformer do NLP para visão

**Recursos:**
- 📹 Andrej Karpathy — *Let's build GPT* (YouTube) ← implementa GPT do zero
- 📖 *Attention Is All You Need* (Vaswani et al., 2017) — paper original
- 📖 *The Illustrated Transformer* (Jay Alammar, blog) — visualização perfeita
- 🎓 Stanford CS224N — NLP with Deep Learning (YouTube)

---

## Fase 5 — Projetos por Domínio

### NLP
| Projeto | Técnicas |
|---|---|
| Classificação de sentimentos | BERT fine-tuning, TF-IDF + LR |
| Named Entity Recognition | BERT + CRF |
| Summarização | BART, T5, fine-tuning |
| Q&A | BERT sobre SQuAD |
| Chatbot simples | GPT-2 fine-tuning ou LangChain + API |

### Computer Vision
| Projeto | Técnicas |
|---|---|
| Classificação de imagens | ResNet transfer learning |
| Detecção de objetos | YOLOv8 (Ultralytics) |
| Segmentação | U-Net, SAM |
| Reconhecimento facial | FaceNet, ArcFace |
| Geração de imagens | Stable Diffusion fine-tuning |

### Dados Tabulares
| Projeto | Técnicas |
|---|---|
| Fraud detection (este!) | MLP + Autoencoder |
| Previsão de churn | MLP com embeddings categóricos |
| Recomendação | Matrix Factorization, NCF |

### Séries Temporais
| Projeto | Técnicas |
|---|---|
| Previsão de energia | LSTM, Temporal Fusion Transformer |
| Detecção de anomalias | Autoencoder LSTM |
| Classificação de sinais | CNN 1D |

---

## Fase 6 — Técnicas Avançadas

### Transfer Learning & Fine-tuning

**O que é:**
Usar um modelo pré-treinado (em dataset grande) como ponto de partida para
um problema específico.

**Estratégias:**
1. **Feature extraction:** congela todo o modelo, treina só a cabeça
2. **Fine-tuning parcial:** descongela as últimas N camadas
3. **Full fine-tuning:** treina tudo com lr muito baixo
4. **LoRA (Low-Rank Adaptation):** injeta matrizes de baixo rank, treina só elas

**Quando congelar layers:**
- Dataset pequeno: congele mais (evita overfitting)
- Dataset grande: descongele mais
- Features do dataset semelhante ao pré-treino: congele mais

---

### Técnicas de Geração

**GANs (Generative Adversarial Networks):**
```
Generator G: ruído → imagem realista
Discriminator D: imagem → real/falsa
Treinamento adversarial: G engana D, D detecta G
```
Difícil de treinar (mode collapse), mas resultados impressionantes.

**Diffusion Models (2020–present):**
```
Forward: adiciona ruído gradualmente (Markov chain)
Reverse: aprende a remover ruído (denoising)
```
Mais estável que GANs, base de Stable Diffusion, DALL-E 3.

**VAEs:** já cobertos na Fase 3.

---

### Interpretabilidade

**Por que importa:** modelos são "caixas pretas" — precisamos entender as decisões.

**SHAP (SHapley Additive exPlanations):**
- Usa teoria dos jogos para atribuir importância a cada feature
- Funciona para qualquer modelo (incluindo redes neurais)
- `shap.DeepExplainer` para redes neurais

**Grad-CAM (Gradient-weighted Class Activation Mapping):**
- Para CNNs: mostra quais regiões da imagem ativaram a predição
- Visualização intuitiva para classificação de imagens

**Attention Visualization:**
- Para Transformers: visualiza os pesos de atenção
- Ferramenta: BertViz

---

### Quantização e Compressão

Para colocar modelos em dispositivos pequenos ou reduzir latência:

- **Quantização:** reduz precisão dos pesos (float32 → int8 → int4)
- **Pruning:** remove pesos pequenos (sparse networks)
- **Knowledge Distillation:** treina modelo pequeno para imitar modelo grande
- **ONNX:** formato universal para portabilidade entre frameworks

---

## Fase 7 — MLOps para Deep Learning

### Experiment Tracking

```python
import wandb
wandb.init(project="fraud-detection", config={"lr": 1e-3, "epochs": 50})
wandb.log({"train_loss": loss, "val_pr_auc": pr_auc})
```

Ferramentas: **Weights & Biases** (W&B), MLflow, Neptune

### Model Serving

**TorchServe:** servidor oficial para modelos PyTorch

**FastAPI + PyTorch:**
```python
@app.post("/predict")
async def predict(data: InputData):
    tensor = preprocess(data)
    with torch.no_grad():
        probs = model(tensor).softmax(dim=-1)
    return {"fraud_probability": probs[0][1].item()}
```

### Otimização para Produção
- `torch.compile()`: compilação JIT para velocidade (PyTorch 2.0+)
- `torch.jit.script()`: serialização para deployment
- ONNX export para diferentes runtimes
- TensorRT para GPUs NVIDIA

---

## Fase 8 — Frontier

### LLMs e Prompting Avançado
- Prompt engineering: few-shot, chain-of-thought, ReAct
- Fine-tuning eficiente: LoRA, QLoRA, PEFT
- RAG (Retrieval-Augmented Generation)
- Agentes: LangChain, LangGraph, Claude API

### Diffusion Models
- DDPM (Denoising Diffusion Probabilistic Models)
- Stable Diffusion — arquitetura LDM
- ControlNet, LoRA para customização

### Reinforcement Learning
- Q-Learning, DQN
- Policy Gradient, PPO
- RLHF — como os LLMs são alinhados

### State Space Models (SSMs)
- Mamba (2023): alternativa eficiente aos Transformers para sequências longas
- Híbridos: Jamba, Falcon Mamba

---

## Recursos de Alto Valor

### Cursos
| Recurso | Nível |
|---|---|
| fast.ai — Practical Deep Learning | Iniciante–Intermediário |
| DeepLearning.AI Specialization (Coursera) | Intermediário |
| Stanford CS231n — CNN for Visual Recognition | Intermediário–Avançado |
| Stanford CS224N — NLP with DL | Intermediário–Avançado |
| Andrej Karpathy — Zero to Hero (YouTube) | Iniciante–Avançado |

### Livros
| Livro | Melhor para |
|---|---|
| *Deep Learning* (Goodfellow et al.) | Teoria fundamental — referência |
| *Dive into Deep Learning* (d2l.ai) | Código interativo, cobertura ampla — gratuito |
| *Natural Language Processing with Transformers* | NLP prático com HuggingFace |
| *Programming PyTorch for Deep Learning* | PyTorch aplicado |

### Para se manter atualizado
| Recurso | Tipo |
|---|---|
| Papers With Code | Papers + código + benchmarks |
| Arxiv Sanity Preserver | Filtra papers relevantes |
| The Batch (DeepLearning.AI) | Newsletter semanal |
| Yannic Kilcher (YouTube) | Explicações de papers |
| Two Minute Papers (YouTube) | Novidades em 2 min |

---

## Checkpoints de Autoavaliação

### Você está pronto para a Fase 4 quando consegue:
- [ ] Implementar backprop manualmente em NumPy para uma rede de 2 camadas
- [ ] Treinar um MLP em PyTorch do zero (sem tutoriais) para um dataset tabular
- [ ] Explicar o papel de BatchNorm, Dropout e residual connections
- [ ] Implementar um autoencoder e usar reconstruction error como score de anomalia

### Você está pronto para o mercado quando consegue:
- [ ] Fine-tunar um BERT para classificação com HuggingFace
- [ ] Treinar e deployar uma CNN para classificação de imagens
- [ ] Usar W&B para rastrear experimentos e comparar hiperparâmetros
- [ ] Explicar o mecanismo de atenção para uma audiência técnica

### Você está no nível avançado quando consegue:
- [ ] Ler um paper de Transformer e implementar a arquitetura do zero
- [ ] Aplicar LoRA para fine-tuning eficiente de um LLM
- [ ] Diagnosticar problemas de treinamento (exploding/vanishing gradients, mode collapse)
- [ ] Compor um pipeline de DL de dados brutos ao deployment

> **Dica final:** implemente clássicos do zero — backprop em NumPy, GPT miniatura,
> ResNet simples. A compreensão que vem de escrever cada linha supera qualquer tutorial.
