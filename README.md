Arquitetura CNN (Redes Neurais Convolucionais)

Discplina: Redes Neurais Artificiais
Porfessor(a): Vitória Freire
Integrantes: Enzo Melo, Gabriel Alessandro, Luis Felipe ,Pedro Henrique e Vinícius Marques


# Como rodar o projeto?
## Para rodar o projeto, primeiro é preciso ter a versão do python 3.12 devido aos requisitos só suportarem essa versão, rode
```bash
winget install Python.Python.3.12
```
## E depois crie o venv (lembre de reiniciar o terminal para que a versão nova do python carregue corretamente)
```bash
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```
## Agora instale as dependencias
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

# Descrição
A seguinte projeto descreve, mostra, analisa, comenta e demostra sobre uma arquitetura usada em deeep learning. O projeto, foi feito para aplicação de conceitos estudados em sala de aula, como também para aprefeiçoamento da aparendizagem. 

Ferramentas utilizadas: Linguagem de programação Python (e suas respctivos modulos), Visual Studio Code, Kaggle

O uso de IA, foi para auxilio na elaboração da explicação do projeto 

O que é arquitetura CNN?

As redes neurais convolucionais (CNNs) são uma arquitetura usada em deep learning para o processamento de dados com estrutura de grade, como matrizes de imagem, áudio e vídeo. Compostas por camadas de entrada, ocultas e de saída, essas redes possuem nós com pesos e limites associados que determinam a ativação e o envio de dados. Antes das CNNs, métodos manuais e demorados eram utilizados para identificar objetos; hoje, essa arquitetura oferece uma abordagem escalável que aproveita princípios da álgebra linear, como a multiplicação de matrizes, para identificar padrões automaticamente, embora exija unidades de processamento gráfico (GPUs) para o treinamento dos modelos.

As CNNs se destacam pelo desempenho superior com inputs de imagem, fala ou áudio por meio de três tipos principais de camadas que aumentam a complexidade da análise, partindo de cores e extremidades até formas completas. Na camada convolucional, um detector de funcionalidades (kernel ou filtro) percorre os campos receptivos dos dados de input para calcular produtos escalares e gerar um mapa de funcionalidades. Em seguida, a camada de agrupamento (pooling) reduz a quantidade de parâmetros e a complexidade computacional, selecionando o valor máximo ou médio de cada sub-região. Por fim, a camada totalmente conectada (FC) conecta todos os nós anteriores para realizar a tarefa de classificação usando funções de ativação, como ReLU e Softmax.

A pesquisa e o desenvolvimento impulsionaram a criação de diferentes arquiteturas de redes neurais convolucionais para aprimorar o reconhecimento de padrões. O modelo pioneiro LeNet-5 foi projetado para o reconhecimento de caracteres manuscritos em documentos, enquanto a AlexNet popularizou a aplicação das CNNs ao demonstrar alta precisão na classificação de imagens com uma estrutura mais profunda. Posteriormente, surgiram outras arquiteturas relevantes, como a ZFNet, a GoogLeNet, a VGGNet e a ResNet, que introduziram melhorias no ajuste de hiperparâmetros, no aumento da profundidade das camadas e na eficiência computacional.

Na visão computacional, as redes neurais convolucionais permitem que computadores e sistemas extraiam informações significativas de imagens digitais, vídeos e outros inputs visuais para tomar ações ou fazer recomendações. Essa tecnologia viabiliza uma ampla gama de aplicações práticas em diferentes setores, incluindo a marcação automatizada de fotos e o reconhecimento facial em plataformas de mídia social, o auxílio na detecção de anomalias em exames radiológicos na área da saúde e a identificação de obstáculos e sinalizações em veículos autônomos.

Fonte: https://www.ibm.com/br-pt/think/topics/convolutional-neural-networks

Projeto: Classificação de Frutas e Vegetais com Visão Computacional

Visão Geral e Objetivo do Projeto

Este projeto consiste em uma aplicação de visão computacional voltada para a classificação multiclasse de imagens, identificando frutas e vegetais entre 36 categorias distintas a partir de uma imagem de entrada. O sistema não utiliza processamento de texto ou embeddings, operando exclusivamente sobre dados visuais através de uma interface interativa desenvolvida em Gradio (app.py), que carrega o modelo treinado e exibe as cinco previsões mais prováveis para o utilizador.

Dados, Auditoria e Preparação

A base de dados utilizada é a kritikseth/fruit-and-vegetable-image-recognition, obtida via KaggleHub e composta originalmente por 3.825 arquivos. Durante a etapa de auditoria (auditar_dados.py), identificou-se que a divisão original possuía 333 grupos de imagens idênticas byte a byte vazando entre diferentes partições (incluindo 357 dos 359 arquivos de teste) e 17 grupos com rótulos conflitantes. Para corrigir esse problema sem alterar os arquivos originais, o script preparar_divisao.py realizou o agrupamento por hash SHA-256, removeu os casos ambíguos e gerou uma divisão estratificada e reproduzível (semente 42) com 2.898 imagens únicas: 2.318 para treino, 290 para validação e 290 para teste. No pré-processamento (dados.py), todas as imagens são redimensionadas para 128 × 128 pixels em três canais RGB e normalizadas do intervalo [0, 255] para [0, 1].

Arquiteturas e Treinamento dos Modelos

Para validar o desempenho da abordagem escolhida, foram implementados dois modelos treinados com otimizador Adam, função de perda sparse_categorical_crossentropy e lotes de 32 imagens (treinar.py):

- Baseline (MLP): Reduz a entrada para 32 × 32 pixels, achata os dados em um vetor de 3.072 valores (Flatten), passa por uma camada densa de 128 neurônios com ativação ReLU e finaliza com camada de saída Softmax, sendo treinada por 10 épocas (tempo registrado de 91,5 s).

- Rede Neural Convolucional (CNN): Processa tensores de 128 × 128 × 3 aplicando aumento de dados (inversão horizontal e rotação) para ampliar a capacidade de generalização. Sua estrutura conta com três blocos convolucionais (32, 64 e 128 filtros) com ativação ReLU e MaxPooling para extrair padrões locais e reduzir dimensionalidade, seguidos por Flatten, uma camada densa de 256 neurônios (ReLU), Dropout de 0,4 e saída Softmax, treinada por 20 épocas (tempo registrado de 345,5 s).

Resultados e Avaliação Comparativa

A avaliação dos modelos na divisão limpa (avaliar.py) utiliza acurácia, precisão macro, recall macro e F1 macro — métrica que atribui peso igual a todas as 36 classes —, descartando as métricas infladas da base original contaminada por duplicatas. Os resultados consolidados em resultados/comparacao_modelos.csv demonstram a superioridade da arquitetura convolucional na extração de características visuais nesta execução:

Modelo: Baseline (MLP)
Acurácia: 13,10%
Precisão Macro: 13,79%
Recall Mcaro: 12,90%
F1 Macro: 9,88%

Modelo: CNN
Acurácia: 45,86%
Precisão Macro: 47,26
Recall Mcaro: 45,04%
F1 Macro: 44,32%

Entre as limitações observadas, destacam-se a baixa quantidade de exemplos de teste por categoria, a semelhança visual entre determinadas espécies e o fato de que a auditoria por SHA-256 identifica apenas cópias exatas, não detectando imagens visualmente semelhantes com compressões distintas ou possíveis erros semânticos nos rótulos originais. Além disso, como a base original já foi inspecionada durante o desenvolvimento, uma validação totalmente independente exigiria o teste com fotografias inéditas.