# Detector de escavadeiras

Detecta e rastreia escavadeiras em tempo real no que aparece na tela, como um vídeo ou uma câmera. Usa YOLOv8 com ajuste fino (fine-tuning), OpenCV e Tkinter. Projeto acadêmico de Ciência da Computação (UNIP).

## Como usar

Requer Windows e Python 3.12.

```powershell
git clone https://github.com/Pedro-Laureano/excavator-tracker-yolo.git
cd excavator-tracker-yolo
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe main.py
```

1. Abra um vídeo com escavadeiras no lado esquerdo da tela.
2. Clique em ▶ para iniciar.
3. Deixe a janela de detecção no lado direito, para ela não capturar a si mesma.
4. Com a janela de detecção em foco, pressione `f` para encerrar.

## Como funciona

1. **Captura:** lê uma área de 960x980 pixels no canto superior esquerdo da tela.
2. **Pré-processamento:** ajusta contraste e nitidez da imagem.
3. **Detecção e rastreamento:** o YOLOv8 localiza cada escavadeira e mantém um ID para ela entre os quadros.
4. **Trajetória:** desenha o caminho dos últimos 30 pontos de cada escavadeira.

| Arquivo | Função |
|---|---|
| `main.py` | Interface, detecção e rastreamento |
| `windowcapture.py` | Captura da tela no Windows |
| `TreinoYolo.py` | Treino do modelo |
| `escavadeira.yaml` | Configuração do conjunto de dados |
| `weights/best.pt` | Modelo treinado |

## Treino e resultados

Ajuste fino do `yolov8n.pt` por 50 épocas, com 100 imagens anotadas manualmente no [makesense.ai](https://www.makesense.ai/): 80 para treino e 20 para validação.

| Métrica (validação) | Imagem original | Com o pré-processamento do programa |
|---|---|---|
| Precisão | 0,90 | 0,94 |
| Recall | 0,91 | 0,82 |
| mAP50 | 0,90 | 0,87 |
| mAP50-95 | 0,71 | 0,67 |

As imagens não estão no repositório por causa dos direitos de uso. Para treinar com as suas, coloque imagens e anotações no formato YOLO em `datasets/escavadeira/train` e `datasets/escavadeira/val`, cada uma com as pastas `images` e `labels`, e rode `python TreinoYolo.py`.

## Limitações

- A validação tem só 20 imagens e 22 escavadeiras, então os resultados podem mudar em outros cenários.
- O modelo reconhece apenas escavadeiras.
- A área de captura é fixa. Para mudar, altere `size` e `origin` em `main.py`.

## Créditos

`windowcapture.py` é adaptado do tutorial de OpenCV do canal [Learn Code By Gaming](https://github.com/learncodebygaming/opencv_tutorials).
