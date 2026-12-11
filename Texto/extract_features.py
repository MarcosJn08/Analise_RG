import cv2
import pytesseract
import os
import pandas as pd
import regex
from functools import lru_cache

os.environ.setdefault("OMP_THREAD_LIMIT", "1")

TERMOS_APROXIMADOS = frozenset({
    "Instituto", "Identificação", "Carteira de Identidade", "Assinatura",
    "Titular", "Registro Geral", "Polegar Direito", "DOC. ORIGEM",
    "Órgão Expedidor", "Personal Number", "Nationality", "Card Issuer",
    "Nome Social", "Social Name",
})


def carregar_imagens(pasta_imagens):
    caminhos = []

    labels = {
        "Invalido": 0,
        "New_RG": 1,
        "Old_RG": 2
    }

    for pasta, label in labels.items():
        caminho_pasta = os.path.join(pasta_imagens, pasta)

        for arquivo in os.listdir(caminho_pasta):
            caminho = os.path.join(caminho_pasta, arquivo)

            if arquivo.lower().endswith((".jpg", ".jpeg", ".png")):
                caminhos.append((caminho, label))
                print(f"Lendo: {arquivo} | Label: {label}")
            else:
                print(f"Arquivo inválido: {arquivo}")

    return caminhos


def redimensionar_para_ocr(img, max_lado=1600):
    """Limita o maior lado da imagem para acelerar o OCR sem perda relevante."""

    altura, largura = img.shape[:2]
    maior_lado = max(altura, largura)
    if maior_lado <= max_lado:
        return img
    escala = max_lado / maior_lado
    nova_largura = max(1, round(largura * escala))
    nova_altura = max(1, round(altura * escala))
    return cv2.resize(img, (nova_largura, nova_altura), interpolation=cv2.INTER_AREA)


def corrigir_orientacao(img, max_lado_deteccao=700):
    """Escolhe a rotação com mais palavras reconhecidas com confiança pelo OCR."""

    miniatura = redimensionar_para_ocr(img, max_lado_deteccao)
    rotacoes = (
        miniatura,
        cv2.rotate(miniatura, cv2.ROTATE_90_CLOCKWISE),
        cv2.rotate(miniatura, cv2.ROTATE_180),
        cv2.rotate(miniatura, cv2.ROTATE_90_COUNTERCLOCKWISE),
    )
    melhor_indice = 0
    melhor_pontuacao = 0

    for indice, candidata in enumerate(rotacoes):
        try:
            dados = pytesseract.image_to_data(
                candidata, lang="por", output_type=pytesseract.Output.DICT
            )
        except pytesseract.TesseractError:
            continue

        pontuacao = sum(
            max(float(confianca) - 50, 0)
            for texto, confianca in zip(dados["text"], dados["conf"])
            if texto.strip()
        )
        if pontuacao > melhor_pontuacao:
            melhor_indice = indice
            melhor_pontuacao = pontuacao

    if melhor_indice == 1:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if melhor_indice == 2:
        return cv2.rotate(img, cv2.ROTATE_180)
    if melhor_indice == 3:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def extrair_texto(img, termos=None, corrigir_rotacao=True):
    """Extrai texto; na API, evita testar rotações quando já há termos suficientes."""

    cinza = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cinza = redimensionar_para_ocr(cinza, max_lado=1600)
    if not corrigir_rotacao:
        return pytesseract.image_to_string(cinza, lang="por+eng")

    texto_inicial = None
    if termos is not None:
        texto_inicial = pytesseract.image_to_string(cinza, lang="por+eng")
        texto_limpo = limpar(texto_inicial)
        encontrados = sum(
            termo_presente(texto_limpo, termo) for termo in termos
        )
        if encontrados >= 3:
            return texto_inicial

    orientada = corrigir_orientacao(cinza)
    if orientada is cinza and texto_inicial is not None:
        return texto_inicial
    return pytesseract.image_to_string(orientada, lang="por+eng")


def processar_imagem(caminho, label):
    img = cv2.imread(caminho)

    if img is None:
        print(f"Imagem inválida: {caminho}")
        return None

    print(f"Extraindo texto: {os.path.basename(caminho)}")

    texto = extrair_texto(img)

    return {
        "arquivo": os.path.basename(caminho),
        "texto extraido": texto,
        "label": label
    }


def obter_bag_palavras():
    return {
        #COMUM
        "Instituto",
        "Identificação",
        "Carteira de Identidade",
        "Assinatura",
        "Titular",
        "LEI N",
        "7.116",
        "Registro Geral",
        "Polegar Direito",
        

        # Características do RG antigo
        "DOC. ORIGEM",
        "VIA",
        "Data de Expedição",
        "29/08/83",

        # Características do novo RG
        "Emissão",
        "Órgão Expedidor",
        "Name",
        "Personal Number",
        "Nationality",
        "Card Issuer",
        "Nome Social",
        "Social Name",
        "AGOSTO",
    }


def limpar(texto):
    return regex.sub(r"[^\w]+", " ", str(texto).lower()).strip()


@lru_cache(maxsize=32)
def padrao_aproximado(termo_limpo):
    # Termos maiores toleram até dois caracteres faltando, trocados ou extras.
    erros = 2 if len(termo_limpo) > 12 else 1
    return regex.compile(
        rf"(?<!\w)(?:{regex.escape(termo_limpo)}){{e<={erros}}}(?!\w)"
    )


def termo_presente(texto_limpo, termo):
    termo_limpo = limpar(termo)
    if f" {termo_limpo} " in f" {texto_limpo} ":
        return True
    if termo not in TERMOS_APROXIMADOS:
        return False
    return padrao_aproximado(termo_limpo).search(texto_limpo) is not None


def gerar_features_bag_palavras(df, bag_palavras):
    textos = df["texto extraido"].fillna("").map(limpar)

    for palavra in bag_palavras:
        df[palavra] = textos.map(
            lambda texto: int(termo_presente(texto, palavra))
        )

    return df


def gerar_csv(df, nome_arquivo):
    df.to_csv(nome_arquivo, index=False, encoding="utf-8")
    print(f"CSV gerado: {os.path.abspath(nome_arquivo)}")


def main():
    print("Iniciando processamento...")

    pasta_imagens = "Dataset"
    csv_saida = "features04.csv"

    caminhos_imagens = carregar_imagens(pasta_imagens)
    resultados = []

    for caminho, label in caminhos_imagens:
        resultado = processar_imagem(caminho, label)

        if resultado is not None:
            resultados.append(resultado)

    df = pd.DataFrame(
        resultados,
        columns=["arquivo", "texto extraido", "label"]
    )

    bag_palavras = obter_bag_palavras()
    df = gerar_features_bag_palavras(df, bag_palavras)

    df = df.drop(columns=["texto extraido"])

    gerar_csv(df, csv_saida)

    print("\nQuantidade de imagens por classe:")
    print(df["label"].value_counts().sort_index())


if __name__ == "__main__":
    main()
