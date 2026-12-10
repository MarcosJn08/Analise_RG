from functools import lru_cache
from io import BytesIO
import base64
import binascii
import ipaddress
import json
import socket
from typing import Literal
from urllib.parse import urlsplit

import numpy as np
import requests
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image, ImageOps
from pydantic import BaseModel

from Visao.dados import CLASSES, PASTA_MODELOS, PROJETO, redimensionar


app = FastAPI(title="Classificação de RG", version="1.0")
Modo = Literal["texto", "imagem", "ambos"]
LIMITE_BYTES = 10 * 1024 * 1024
LIMITE_PIXELS = 25_000_000


class Predicao(BaseModel):
    modelo: str
    classe: str
    confianca: float
    probabilidades: dict[str, float]


class Resultado(BaseModel):
    modo: Modo
    texto: Predicao | None = None
    imagem: Predicao | None = None
    concordam: bool | None = None


class EntradaJson(BaseModel):
    url: str | None = None
    base64: str | None = None
    modo: Modo = "ambos"


def abrir_imagem_bytes(dados):
    if len(dados) > LIMITE_BYTES:
        raise HTTPException(413, "O arquivo deve ter até 10 MiB.")
    try:
        with Image.open(BytesIO(dados)) as imagem:
            if imagem.format not in {"JPEG", "PNG", "WEBP", "BMP"}:
                raise HTTPException(415, "Envie um JPEG, PNG, WebP ou BMP.")
            if imagem.width * imagem.height > LIMITE_PIXELS:
                raise HTTPException(413, "A imagem deve ter até 25 megapixels.")
            return ImageOps.exif_transpose(imagem).convert("RGB")
    except Image.DecompressionBombError as erro:
        raise HTTPException(413, "A imagem deve ter até 25 megapixels.") from erro
    except (OSError, ValueError, SyntaxError) as erro:
        raise HTTPException(415, "Não foi possível abrir a imagem.") from erro


def abrir_imagem(arquivo):
    return abrir_imagem_bytes(arquivo.file.read(LIMITE_BYTES + 1))


def decodificar_base64(valor):
    if valor.startswith("data:"):
        cabecalho, separador, valor = valor.partition(",")
        if not separador or cabecalho.lower() not in {
            "data:image/jpeg;base64", "data:image/png;base64",
            "data:image/webp;base64", "data:image/bmp;base64",
        }:
            raise HTTPException(422, "Data URI de imagem inválida.")
    if len(valor) > ((LIMITE_BYTES + 2) // 3) * 4 + 4:
        raise HTTPException(413, "O arquivo deve ter até 10 MiB.")
    try:
        return base64.b64decode(valor, validate=True)
    except (binascii.Error, ValueError) as erro:
        raise HTTPException(422, "Base64 inválido.") from erro


def baixar_url(url):
    try:
        partes = urlsplit(url)
        if partes.scheme != "https" or not partes.hostname or partes.username or partes.password:
            raise ValueError
        if partes.port not in (None, 443):
            raise ValueError
        enderecos = socket.getaddrinfo(partes.hostname, 443, type=socket.SOCK_STREAM)
        if not enderecos or any(
            not ipaddress.ip_address(item[4][0]).is_global for item in enderecos
        ):
            raise ValueError
    except ValueError as erro:
        raise HTTPException(422, "Use uma URL HTTPS pública de imagem.") from erro
    except OSError as erro:
        raise HTTPException(502, "Não foi possível resolver a URL da imagem.") from erro

    try:
        with requests.Session() as sessao:
            sessao.trust_env = False
            with sessao.get(url, stream=True, timeout=(5, 10), allow_redirects=False) as resposta:
                if 300 <= resposta.status_code < 400:
                    raise HTTPException(422, "A URL da imagem não pode redirecionar.")
                resposta.raise_for_status()
                dados = bytearray()
                for parte in resposta.iter_content(chunk_size=65536):
                    dados.extend(parte)
                    if len(dados) > LIMITE_BYTES:
                        raise HTTPException(413, "O arquivo deve ter até 10 MiB.")
                return bytes(dados)
    except requests.RequestException as erro:
        raise HTTPException(502, "Não foi possível baixar a imagem da URL.") from erro


def imagem_da_entrada(arquivo=None, url=None, base64_imagem=None):
    if sum(valor is not None for valor in (arquivo, url, base64_imagem)) != 1:
        raise HTTPException(422, "Envie apenas uma imagem: arquivo, URL ou Base64.")
    if arquivo is not None:
        return abrir_imagem(arquivo)
    if url is not None:
        return abrir_imagem_bytes(baixar_url(url))
    return abrir_imagem_bytes(decodificar_base64(base64_imagem))


def resultado_predicao(nome, probs):
    melhor = int(np.argmax(probs))
    return Predicao(
        modelo=nome,
        classe=CLASSES[melhor],
        confianca=float(probs[melhor]),
        probabilidades=dict(zip(CLASSES, map(float, probs))),
    )


@lru_cache(maxsize=1)
def carregar_modelo_texto():
    import joblib

    return joblib.load(PROJETO / "Texto" / "modelo_xgboost.joblib")


def prever_texto(imagem):
    import cv2
    import pandas as pd
    from pytesseract import TesseractError, TesseractNotFoundError

    from Texto.extract_features import extrair_texto, gerar_features_bag_palavras

    modelo = carregar_modelo_texto()
    bgr = cv2.cvtColor(np.asarray(imagem), cv2.COLOR_RGB2BGR)
    try:
        texto = extrair_texto(bgr)
    except (TesseractError, TesseractNotFoundError) as erro:
        raise HTTPException(503, "OCR indisponível. Confira a instalação do Tesseract.") from erro
    colunas = list(modelo.feature_names_in_)
    entrada = pd.DataFrame({"texto extraido": [texto]})
    entrada = gerar_features_bag_palavras(entrada, colunas)[colunas]
    probabilidades = modelo.predict_proba(entrada)[0]
    # O treino usa 0=Invalido, 1=New_RG, 2=Old_RG; a API usa a ordem de CLASSES.
    indices_classes = {0: 0, 1: 2, 2: 1}
    probs = np.zeros(len(CLASSES))
    for classe, probabilidade in zip(modelo.classes_, probabilidades):
        probs[indices_classes[int(classe)]] = probabilidade
    return resultado_predicao("XGBoost", probs)


@lru_cache(maxsize=1)
def carregar_modelo_imagem():
    from tensorflow import keras

    relatorio = json.loads((PASTA_MODELOS / "resultados.json").read_text(encoding="utf-8"))
    nome = relatorio["modelo_selecionado"]
    if nome not in {"MobileNetV2", "EfficientNetB0"} or relatorio["classes"] != list(CLASSES):
        raise ValueError("O relatório de visão não corresponde aos modelos e classes da API.")
    modelo = keras.models.load_model(PASTA_MODELOS / f"{nome}.keras", compile=False)
    return nome, modelo


def prever_imagem(imagem):
    import tensorflow as tf

    nome, modelo = carregar_modelo_imagem()
    altura, largura = modelo.input_shape[1:3]
    pixels = redimensionar(imagem, altura, largura)
    logits = modelo(pixels[None, ...], training=False)
    probs = tf.nn.softmax(logits, axis=-1).numpy()[0]
    return resultado_predicao(nome, probs)


@app.get("/saude")
def saude():
    return {"status": "ok"}


@app.post("/classificar", response_model=Resultado, response_model_exclude_none=True)
def classificar(
    arquivo: UploadFile | None = File(default=None, description="Imagem do documento"),
    url: str | None = Form(default=None),
    base64: str | None = Form(default=None),
    modo: Modo = Form(default="ambos"),
):
    imagem = imagem_da_entrada(arquivo=arquivo, url=url, base64_imagem=base64)
    return classificar_imagem(imagem, modo)


@app.post("/classificar/json", response_model=Resultado, response_model_exclude_none=True)
def classificar_json(entrada: EntradaJson):
    imagem = imagem_da_entrada(url=entrada.url, base64_imagem=entrada.base64)
    return classificar_imagem(imagem, entrada.modo)


def classificar_imagem(imagem, modo):
    resposta = Resultado(modo=modo)
    try:
        if modo in ("texto", "ambos"):
            resposta.texto = prever_texto(imagem)
        if modo in ("imagem", "ambos"):
            resposta.imagem = prever_imagem(imagem)
    except (FileNotFoundError, ImportError) as erro:
        raise HTTPException(503, "Modelo ou dependência indisponível. Confira a instalação.") from erro
    if resposta.texto is not None and resposta.imagem is not None:
        resposta.concordam = resposta.texto.classe == resposta.imagem.classe
    return resposta
