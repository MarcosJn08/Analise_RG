# Analise_RG
Sistema Inteligente que analise se um RG antigo, novo ou Inválido

## Modelos De Texto 
https://colab.research.google.com/drive/1iQDEsUuEL1ipRwgpcN0hrvt8PbBzgF1g?usp=sharing

## Modelo de Visão Computacional
https://colab.research.google.com/drive/1CuyhYUn36n6if4u_6W1YaicrLU1kSFHR?usp=sharing

## Como a API funciona

`POST /classificarArquivo`: Recebe uma imagem local do seu computador

`POST /classificar` recebe JSON com exatamente um campo de imagem: `url` ou `base64`. O campo `modo` tem as opções de Texto, Visão e Ambos

### exemplo para inserir url
```json
{"url": "https://exemplo.com/documento.jpg", "modo": "texto"}
```

### exemplo para inserir base64
```json
{"base64": "data:image/png;base64,...", "modo": "ambos"}
```

São aceitas imagens do tipo: JPEG, PNG, WebP e BMP, com limite de 10 MiB e 25 megapixels.

