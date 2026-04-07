# MuseSteer

Descoberta interpretavel de conceitos e steering em tempo real em modelos generativos de musica via Sparse Autoencoders.

## O que e isto?

Modelos de IA como o MusicGen (Meta) geram musica a partir de texto, mas ninguem sabe o que os seus 300 milhoes de parametros representam internamente. O MuseSteer abre o "capo" do modelo e descobre **conceitos musicais interpretaveis** — genero, instrumentos, humor, energia — escondidos nas ativacoes internas da rede neural.

Treinamos Sparse Autoencoders (SAEs) nas ativacoes residuais do MusicGen-Small e descobrimos 59 features interpretaveis, que automaticamente rotulamos usando CLAP (Contrastive Language-Audio Pretraining). Depois construimos uma interface interativa onde se pode **controlar esses conceitos em tempo real** durante a geracao de musica.

## Funcionalidades

- **Steering multi-camada**: Controla diferentes conceitos em diferentes camadas do transformer simultaneamente (genero na camada 22, instrumento na camada 18, humor na camada 12)
- **Aritmetica de conceitos**: Combina direcoes de conceitos via adicao e subtracao vetorial — como word2vec mas para musica ("Jazz + Electronico - Acustico = ?")
- **Dinamica temporal de features**: Visualiza quais features SAE ativam ao longo do tempo durante a geracao — o "processo criativo" da IA tornado visivel
- **Rotulagem automatica via CLAP**: Cada feature e automaticamente nomeada gerando audio steered e classificando com CLAP
- **Interface Gradio em tempo real**: UI dark com espectrogramas, heatmaps e controles por sliders

## Arquitetura

```
MusicGen-Small (300M params, congelado)
        |
Hook no residual stream nas camadas {6, 12, 18, 22}
        |
Sparse Autoencoder (por camada)
d_in=1024, d_sae=16384 (expansao 16x), TopK k=64
        |
   ┌────┼────┐
   |    |    |
Steering  Aritmetica  Dinamica
Multi-    de          Temporal
Camada    Conceitos
   |    |    |
   └────┼────┘
        |
  Interface Gradio
```

## Requisitos

- Python 3.10
- macOS com Apple Silicon (MPS) ou Linux com CUDA
- 32GB+ RAM (64GB recomendado)
- ~50GB de espaco em disco para ativacoes cached

## Instalacao

```bash
# Clonar o repositorio
git clone https://github.com/NicholasRodrigues/musesteer.git
cd musesteer

# Configurar ambiente (instala todas as dependencias)
chmod +x setup_env.sh
./setup_env.sh

# Ou manualmente:
uv venv .venv --python 3.10
source .venv/bin/activate
uv pip install torch==2.6.0 torchaudio==2.6.0
uv pip install --no-deps audiocraft==1.3.0
# ... (ver setup_env.sh para lista completa)
```

## Uso

### 1. Cache de ativacoes

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=1
python cache_activations_with_musicgen.py \
  system.device=mps \
  saeconfig.hook_layer=21 \
  dataset=fma-small
```

### 2. Treinar SAE

```bash
python train_sae_on_musicgen.py \
  system.device=mps \
  saeconfig.hook_layer=21 \
  saeconfig.expansion_factor=16 \
  saeconfig.activation_fn=topk \
  saeconfig.activation_fn_kwargs.k=64 \
  saeconfig.use_cached_activations=true \
  saeconfig.log_to_wandb=false
```

### 3. Extrair e rotular conceitos

```bash
python extract_concepts.py system.device=mps
python scripts/filter_features.py
python scripts/auto_label_features.py
```

### 4. Lancar a interface

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=1
python -m musesteer.app
# Abre em http://localhost:7860
```

## Estrutura do Projeto

```
musesteer/
  app.py                    # Interface Gradio (3 tabs)
  multi_layer_steering.py   # Steering multi-camada
  concept_arithmetic.py     # Aritmetica vetorial de conceitos
  temporal_dynamics.py      # Rastreamento temporal de features
  evaluation.py             # Metricas de avaliacao
  concept_registry.py       # Registo de conceitos rotulados

sae_components/             # Fork do musicdiscovery (PapayaResearch)
  musicgen_hooked.py        # MusicGen com hook points
  musicgen_sae_training_runner.py
  musicgen_activationsstore.py
  musicgen_cache_activations_runner.py

scripts/
  auto_label_features.py    # Rotulagem automatica via CLAP
  filter_features.py        # Filtragem por taxa de ativacao
  label_concepts-essentia.py # Rotulagem via Essentia

conf/                       # Configuracoes Hydra
patches/                    # Patches para compatibilidade MPS/Apple Silicon
```

## Resultados

- **59 features interpretaveis** descobertas de 16384 dimensoes SAE
- **42 rotulos unicos** atribuidos automaticamente via CLAP (Jazz, Electronico, Flauta, Soul R&B, Reggae, etc.)
- **Steering funcional** — alterar sliders produz mudancas audiveis na musica gerada
- **Aritmetica de conceitos** — combinacoes vetoriais produzem resultados musicais coerentes
- **Visualizacao temporal** — padroes distintos de ativacao para diferentes generos/estilos

## Stack Tecnico

- PyTorch 2.6 (MPS backend)
- MusicGen-Small (audiocraft)
- SAE-Lens 5.3.2
- Transformer-Lens
- CLAP (laion-clap)
- Essentia (classificacao audio)
- Gradio 6 (interface web)
- Plotly (visualizacoes)
- Hydra (gestao de configuracoes)

## Baseado em

- [musicdiscovery](https://github.com/PapayaResearch/musicdiscovery) — Singh & Cherep (ICLR 2026), "Discovering and Steering Interpretable Concepts in Large Generative Music Models"
- [SAE-Lens](https://github.com/jbloomAus/SAELens) — Framework para treino de Sparse Autoencoders
- [MusicGen](https://github.com/facebookresearch/audiocraft) — Modelo generativo de musica da Meta

## Licenca

MIT
