from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps


PROJETO = Path(__file__).resolve().parent.parent
DATASET = PROJETO / "Dataset" / "Dataset_Filtrado"
PASTA_MODELOS = PROJETO / "Visao" / "modelos"
CLASSES = ("Invalidos", "RG_Antigo", "RG_novo")
PASTAS = ("Invalido", "RG_old", "RG_new")
EXTENSOES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def redimensionar(imagem, altura, largura):
    return np.asarray(imagem.resize((largura, altura), Image.Resampling.BILINEAR))


def hashes_visuais(imagem):
    cinza = imagem.convert("L")
    miniatura = redimensionar(cinza, 32, 32).astype("float32")
    frequencias = cv2.dct(miniatura)[:8, :8].flatten()[1:]
    phash = np.packbits(frequencias > np.median(frequencias))

    tons = redimensionar(cinza, 8, 9)
    dhash = np.packbits(tons[:, 1:] > tons[:, :-1])
    return int.from_bytes(phash, "big"), int.from_bytes(dhash, "big")


def agrupar_parecidas(hashes):
    pais = list(range(len(hashes)))

    def raiz(i):
        while pais[i] != i:
            pais[i] = pais[pais[i]]
            i = pais[i]
        return i

    for i, (phash, dhash) in enumerate(hashes):
        for j, (outro_phash, outro_dhash) in enumerate(hashes[:i]):
            if (phash ^ outro_phash).bit_count() <= 6 and (dhash ^ outro_dhash).bit_count() <= 8:
                pais[raiz(i)] = raiz(j)

    grupos = defaultdict(list)
    for i in range(len(hashes)):
        grupos[raiz(i)].append(i)
    return list(grupos.values())


def separar_dataset(pasta=DATASET, seed=42):
    pasta = Path(pasta)
    rng = np.random.default_rng(seed)
    registros = []
    lidos = {}

    for rotulo, subpasta in enumerate(PASTAS):
        if subpasta == "RG_old" and not (pasta / subpasta).is_dir():
            subpasta = "Old_RG"
        arquivos, hashes = [], []
        for caminho in sorted((pasta / subpasta).rglob("*")):
            if not caminho.is_file() or caminho.suffix.lower() not in EXTENSOES:
                continue
            assinatura = sha256(caminho.read_bytes()).digest()
            if assinatura in lidos:
                if lidos[assinatura] != rotulo:
                    raise ValueError(f"Imagem duplicada em classes diferentes: {caminho}")
                continue
            lidos[assinatura] = rotulo
            with Image.open(caminho) as imagem:
                hashes.append(hashes_visuais(ImageOps.exif_transpose(imagem)))
            arquivos.append(caminho)

        grupos = agrupar_parecidas(hashes)
        if len(grupos) < 3:
            raise ValueError(f"A classe {subpasta} precisa de pelo menos três grupos de imagens.")
        rng.shuffle(grupos)
        grupos.sort(key=len, reverse=True)

        # Mantém cada grupo no mesmo split; o tamanho final depende dos grupos.
        cotas = np.array([0.60, 0.20, 0.20]) * len(arquivos)
        restantes = cotas.copy()
        totais = np.zeros(3, dtype=int)
        for numero, grupo in enumerate(grupos):
            vagas = np.flatnonzero(totais == 0)
            split = vagas[0] if len(vagas) == len(grupos) - numero else int(np.argmax(restantes))
            restantes[split] -= len(grupo)
            totais[split] += len(grupo)
            for indice in grupo:
                registros.append({
                    "arquivo": arquivos[indice].relative_to(pasta).as_posix(),
                    "classe": CLASSES[rotulo],
                    "rotulo": rotulo,
                    "grupo": f"{subpasta}-{numero:03d}",
                    "split": ("treino", "validacao", "teste")[split],
                })

    return pd.DataFrame(registros).sort_values("arquivo").reset_index(drop=True)


def carregar_split(divisao, pasta, split, tamanho):
    linhas = divisao.loc[divisao["split"] == split].reset_index(drop=True)
    imagens = []
    for arquivo in linhas["arquivo"]:
        with Image.open(Path(pasta) / arquivo) as imagem:
            imagem = ImageOps.exif_transpose(imagem).convert("RGB")
            imagens.append(redimensionar(imagem, *tamanho))
    return np.stack(imagens), linhas["rotulo"].to_numpy(), linhas
