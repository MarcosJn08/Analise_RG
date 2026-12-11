# Analise_RG
Sistema Inteligente que analise se um RG antigo, novo ou Inválido

## Modelos Escolhido(XGBoost):
https://colab.research.google.com/drive/1vk0pb1F_lMAkV4_wjD-3CrdlTbN0553a?usp=sharing

## Outros Modelos
https://colab.research.google.com/drive/1CuyhYUn36n6if4u_6W1YaicrLU1kSFHR?usp=sharing

## Enviar imagens para a API

`POST /classificarArquivo` recebe `multipart/form-data` com o campo obrigatório
`arquivo` (upload da imagem). O campo opcional `modo` pode ser `texto`, `imagem`
ou `ambos` (padrão).

`POST /classificar` recebe JSON com exatamente um campo de imagem: `url`
(HTTPS público direto, sem redirecionamento) ou `base64` (texto Base64 ou data
URI). O campo opcional `modo` usa as mesmas opções:

```json
{"url": "https://exemplo.com/documento.jpg", "modo": "texto"}
```

```json
{"base64": "data:image/png;base64,...", "modo": "ambos"}
```

As imagens aceitas são JPEG, PNG, WebP e BMP, com limite de 10 MiB e 25 megapixels.

O objeto `resultado` traz `concordam`, `classe_indicada`, `decisao` e
`confianca`. Quando os dois modelos concordam, `decisao` vale `ambos` e a
confiança é a média das duas. Quando divergem, a resposta indica o nome e a
confiança do modelo com maior confiança. Em caso de empate, vale o modelo de
texto. Nos modos individuais, `concordam` vale `null` e a decisão traz o nome e
a confiança do único modelo usado.
