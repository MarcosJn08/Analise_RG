# Classificação de RG por imagem

Treinamos MobileNetV2 e EfficientNetB0 para identificar RG antigo, RG novo (CIN) e imagens da classe inválida. A API também usa o classificador de texto XGBoost da primeira etapa. As três classes mantêm os nomes usados pelo modelo de texto.

## Instalação

Crie um ambiente Python 3.12 na raiz do repositório.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r Visao/requirements.txt
```

Para os modos com OCR, instale o Tesseract com português, inglês e detecção de orientação. O comando abaixo funciona em Debian e Ubuntu.

```bash
sudo apt install tesseract-ocr tesseract-ocr-por tesseract-ocr-eng tesseract-ocr-osd
```

## Treinamento e avaliação

O notebook cobre a preparação da base, o treino, as métricas e o Grad-CAM. Na primeira execução de treino, o Keras baixa os pesos do ImageNet. [Notebook de treinamento](Treinamento.ipynb)

O mesmo treinamento está disponível pelo terminal.

```bash
python -m Visao.treino
```

- Usamos `Dataset/Dataset_Filtrado`. A divisão usa semente 42 e tenta reservar 60% das imagens para treino, 20% para validação e 20% para teste depois de remover duplicatas exatas. Grupos de imagens perceptualmente próximas ficam juntos. O [registro da divisão](modelos/divisao.csv) mostra os arquivos de cada conjunto.
- As redes recebem imagens RGB de 160 × 160. Aumentamos apenas o treino com pequenas rotações, zoom e contraste. Primeiro treinamos uma cabeça de classificação sobre a base congelada. Depois fazemos o ajuste fino das últimas camadas, mantendo Batch Normalization em modo de inferência.
- A escolha dos pesos e do modelo é feita com a validação. Comparamos o menor recall entre as classes, seguido de F1 macro e acurácia. Se as três métricas empatarem, escolhemos a MobileNetV2 por ter menos parâmetros. O teste fornece as métricas finais para as duas redes.
- Os arquivos `Visao/modelos/*.keras` guardam as redes completas. O [relatório](modelos/resultados.json) registra as curvas, métricas por classe, matrizes de confusão e o nome do modelo que a API carrega. O notebook também pode usar os modelos salvos com `TREINAR = False`.
- O Grad-CAM usa a saída convolucional final para visualizar a decisão da classe prevista. O notebook mostra acertos de cada classe e exemplos de erros do teste. As miniaturas dos resultados salvos aparecem pixeladas.

Usamos os guias do Keras para montar as redes com pesos do ImageNet, ajustar as camadas finais e gerar o Grad-CAM. [Transfer Learning no Keras](https://keras.io/guides/transfer_learning/) · [Keras Applications](https://keras.io/api/applications/) · [Grad-CAM no Keras](https://keras.io/examples/vision/grad_cam/)

## Resultados

As duas redes empataram na validação. Ficamos com a MobileNetV2 pelo menor número de parâmetros. O conjunto de teste tinha 79 imagens depois do tratamento de duplicatas.

| Modelo | Acurácia | Precision macro | Recall macro | F1 macro |
| --- | ---: | ---: | ---: | ---: |
| **MobileNetV2** | **100,00%** | **100,00%** | **100,00%** | **100,00%** |
| EfficientNetB0 | 98,73% | 98,96% | 97,92% | 98,40% |

O recall da MobileNetV2 foi de **31/31 em inválidos, 32/32 em RG antigo e 16/16 em RG novo**, acima de 90% em cada classe. A EfficientNetB0 classificou um RG novo como inválido, o que deixou o recall de RG novo em 93,75%.

O Grad-CAM usa as imagens originais para os acertos. A rotação de 90° preservou os 79 acertos. O recorte da metade central em cada dimensão produziu 15 erros, usados para comparar os mapas. As métricas da tabela usam apenas o teste original.

## API

Suba a aplicação na raiz do repositório.

```bash
uvicorn API.classificacao:app --host 127.0.0.1 --port 8000
```

Abra a documentação interativa em `http://127.0.0.1:8000/docs`.

| Método e rota | Uso |
| --- | --- |
| `GET /saude` | Verifica se o servidor está respondendo. |
| `POST /classificar` | Envia uma imagem e escolhe um modo de classificação. |

Use `multipart/form-data`. O campo `arquivo` aceita JPEG, PNG, WebP ou BMP, até 10 MiB e 25 megapixels. O campo `modo` é opcional e vale `ambos` por padrão.

| Modo | Resultado |
| --- | --- |
| `texto` | Extrai termos da imagem pelo OCR e usa o XGBoost. |
| `imagem` | Usa os pixels da imagem com a rede escolhida na validação. |
| `ambos` | Devolve as duas predições e indica a concordância em `resultado.concordam`. |

Cada predição inclui `modelo`, `classe`, `confianca` e as `probabilidades` das três classes. O valor de confiança vai de 0 a 1. Arquivo acima do limite retorna HTTP 413, imagem inválida retorna 415, modo inválido ou arquivo ausente retorna 422, e modelo ou dependência ausente retorna 503.

```bash
curl -sS http://127.0.0.1:8000/saude
curl -sS -F "arquivo=@caminho/para/documento.jpg" -F "modo=ambos" \
  http://127.0.0.1:8000/classificar
```

## Roteiro da demonstração

1. Mostre a divisão de dados no notebook e explique por que imagens semelhantes ficaram no mesmo conjunto.
2. Compare a matriz de confusão das duas redes e confira se o modelo escolhido atingiu 90% de recall em cada classe.
3. Mostre um Grad-CAM de acerto em cada classe e um erro. Compare onde o calor aparece na imagem.
4. Em `/docs`, envie a mesma imagem nos modos `texto`, `imagem` e `ambos`. Mostre as probabilidades e como a resposta conjunta informa a concordância.
