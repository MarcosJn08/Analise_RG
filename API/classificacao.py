from functools import lru_cache
from io import BytesIO
import base64
import binascii
import ipaddress
import json
import os
import socket
import threading
from typing import Literal
from urllib.parse import urlsplit

os.environ.setdefault("OMP_THREAD_LIMIT", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")

import numpy as np
import requests
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps
from pydantic import BaseModel

from Visao.dados import CLASSES, PASTA_MODELOS, PROJETO, redimensionar


app = FastAPI(title="Classificação de RG", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
Modo = Literal["texto", "imagem", "ambos"]
LIMITE_BYTES = 10 * 1024 * 1024
LIMITE_PIXELS = 25_000_000
_INFERENCIA_LOCK = threading.Lock()


class Predicao(BaseModel):
    modelo: str
    classe: str
    confianca: float
    probabilidades: dict[str, float]
    mapa_calor_base64: str | None = None


class Decisao(BaseModel):
    concordam: bool | None
    classe_indicada: str
    decisao: str
    confianca: float


class Resultado(BaseModel):
    modo: Modo
    resultado: Decisao
    texto: Predicao | None = None
    imagem: Predicao | None = None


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
    valor = "".join(valor.split())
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


def imagem_da_entrada(url=None, base64_imagem=None):
    if (url is None) == (base64_imagem is None):
        raise HTTPException(422, "Envie apenas uma imagem: URL ou Base64.")
    if url is not None:
        return abrir_imagem_bytes(baixar_url(url))
    return abrir_imagem_bytes(decodificar_base64(base64_imagem))


def resultado_predicao(nome, probs, mapa_calor_base64=None):
    melhor = int(np.argmax(probs))
    return Predicao(
        modelo=nome,
        classe=CLASSES[melhor],
        confianca=float(probs[melhor]),
        probabilidades=dict(zip(CLASSES, map(float, probs))),
        mapa_calor_base64=mapa_calor_base64,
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
    colunas = list(modelo.feature_names_in_)
    bgr = cv2.cvtColor(np.asarray(imagem), cv2.COLOR_RGB2BGR)
    try:
        texto = extrair_texto(bgr, termos=colunas)
    except (TesseractError, TesseractNotFoundError) as erro:
        raise HTTPException(503, "OCR indisponível. Confira a instalação do Tesseract.") from erro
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
    mapas = modelo.get_layer("classificador").input
    modelo_cam = keras.Model(modelo.input, [mapas, modelo.output])
    return nome, modelo, modelo_cam


def gerar_mapa_calor_base64(imagem, calor):
    import cv2

    miniatura = imagem.copy()
    miniatura.thumbnail((480, 480), Image.Resampling.BILINEAR)
    base_rgb = np.asarray(miniatura, dtype=np.float32)
    calor_u8 = np.clip(calor * 255.0, 0, 255).astype(np.uint8)
    calor_redim = cv2.resize(calor_u8, miniatura.size, interpolation=cv2.INTER_LINEAR)
    mapa_rgb = cv2.cvtColor(cv2.applyColorMap(calor_redim, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    sobreposto = np.clip(0.55 * base_rgb + 0.45 * mapa_rgb.astype(np.float32), 0, 255).astype(np.uint8)
    buffer = BytesIO()
    Image.fromarray(sobreposto).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def prever_imagem(imagem):
    import tensorflow as tf

    nome, modelo, modelo_cam = carregar_modelo_imagem()
    altura, largura = modelo.input_shape[1:3]
    pixels = redimensionar(imagem, altura, largura)
    entrada = tf.convert_to_tensor(pixels[None, ...], dtype=tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(entrada)
        ativacoes, logits = modelo_cam(entrada, training=False)
        classe_prevista = int(tf.argmax(logits[0]).numpy())
        pontuacao = logits[0, classe_prevista]

    gradientes = tape.gradient(pontuacao, ativacoes)
    pesos = tf.reduce_mean(gradientes, axis=(0, 1, 2))
    calor = tf.nn.relu(tf.reduce_sum(ativacoes[0] * pesos, axis=-1))
    calor = tf.math.divide_no_nan(calor, tf.reduce_max(calor)).numpy()
    probs = tf.nn.softmax(logits, axis=-1).numpy()[0]
    mapa_base64 = gerar_mapa_calor_base64(imagem, calor)
    return resultado_predicao(nome, probs, mapa_calor_base64=mapa_base64)


@app.get("/saude")
def saude():
    return {"status": "ok"}


@app.post("/classificarArquivo", response_model=Resultado, response_model_exclude_unset=True)
def classificar_arquivo(
    arquivo: UploadFile = File(description="Imagem do documento"),
    modo: Modo = Form(default="ambos"),
):
    imagem = abrir_imagem(arquivo)
    return classificar_imagem(imagem, modo)


@app.post("/classificar", response_model=Resultado, response_model_exclude_unset=True)
def classificar(entrada: EntradaJson):
    imagem = imagem_da_entrada(url=entrada.url, base64_imagem=entrada.base64)
    return classificar_imagem(imagem, entrada.modo)


def classificar_imagem(imagem, modo):
    predicoes: dict[str, Predicao] = {}
    try:
        with _INFERENCIA_LOCK:
            if modo in ("texto", "ambos"):
                predicoes["texto"] = prever_texto(imagem)
            if modo in ("imagem", "ambos"):
                predicoes["imagem"] = prever_imagem(imagem)
    except (FileNotFoundError, ImportError) as erro:
        raise HTTPException(503, "Modelo ou dependência indisponível. Confira a instalação.") from erro

    concordam = None
    if len(predicoes) == 2:
        concordam = predicoes["texto"].classe == predicoes["imagem"].classe

    indicada = max(predicoes.values(), key=lambda predicao: predicao.confianca)
    confianca = indicada.confianca
    if concordam:
        confianca = (predicoes["texto"].confianca + predicoes["imagem"].confianca) / 2
    return Resultado(
        modo=modo,
        resultado=Decisao(
            concordam=concordam,
            classe_indicada=indicada.classe,
            decisao="ambos" if concordam else indicada.modelo,
            confianca=confianca,
        ),
        **predicoes,
    )
