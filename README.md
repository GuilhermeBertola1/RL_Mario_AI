# RL Mario AI 🍄🎮

Este repositório contém um projeto de Aprendizado por Reforço (Reinforcement Learning) projetado para ensinar uma Inteligência Artificial a jogar **Super Mario Bros (NES)** utilizando o algoritmo **PPO (Proximal Policy Optimization)** via a biblioteca **Stable-Baselines3**.

O projeto inclui um pipeline de treinamento otimizado com suporte a múltiplos processos (CPU/CUDA) e um script de visualização em tempo real utilizando Pygame.

---

## 🚀 Arquitetura e Recursos

* **Algoritmo:** PPO (Proximal Policy Optimization) com política de redes neurais convolucionais (`CnnPolicy`).
* **Ambiente Paralelizado:** Utiliza `SubprocVecEnv` para rodar múltiplos ambientes em paralelo, acelerando drasticamente a coleta de experiências.
* **Wrapper Customizado:** Engenharia de recompensa (*Reward Shaping*) detalhada focado em progresso no eixo X, penalidade por estagnação (evitar que o Mario fique travado), bônus por pontuação e captura da bandeira.
* **Visualizador GUI Seguro:** O script `play.py` renderiza os frames brutos (*raw*) do emulador em uma thread separada via Pygame, garantindo que o pipeline de observações da IA (em tons de cinza e redimensionado para 84x84) não seja afetado durante a exibição.

---

## 🛠️ Pré-requisitos e Instalação

Certifique-se de ter o Python instalado (recomendado >= 3.8) e suporte a CUDA configurado caso queira treinar utilizando a GPU.

### 1. Clonar o repositório
```bash
git clone [https://github.com/GuilhermeBertola1/RL_Mario_AI.git](https://github.com/GuilhermeBertola1/RL_Mario_AI.git)
cd RL_Mario_AI 
```

### 2. Criar e Ativar um Ambiente Virtual
```bash
python -m venv venv
source venv/bin/activate
```

### 3. Instalar as Dependências
```bash
pip install gymnasium stable-baselines3 pygame numpy
pip install gym-super-mario-bros nes-py
```

## 🏋️ Como Rodar o Treinamento

O script de treino (mario_ia_2V.py) detecta automaticamente o número de núcleos da sua CPU para abrir instâncias paralelas do jogo e utiliza a GPU (device="cuda") para processar a rede neural.

Para iniciar ou retomar um treino, execute:

```bash
python mario_ia_2V.py
```

Checkpoints: O progresso é salvo automaticamente na pasta ./checkpoints/.

Melhor Modelo: O ambiente de avaliação salva o modelo com melhor pontuação média em ./best_model/best_model.zip.

Métricas: Logs para o TensorBoard são gerados em ./mario_tensorboard/.

## 📺 Como Assistir a IA Jogando (GUI)

Após ter um modelo treinado dentro da pasta best_model/, você pode assistir o comportamento do agente em tempo real executando o visualizador gráfico:

```bash
python play.py
```
A janela do Pygame abrirá renderizando o jogo original na tela.

Pressione Q no teclado a qualquer momento para encerrar a janela e a thread do modelo com segurança.
