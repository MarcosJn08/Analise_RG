import cv2
import pytesseract
import os
import pandas as pd
import regex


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


def corrigir_orientacao(img):
    """Escolhe a rotação com mais palavras reconhecidas com confiança pelo OCR."""

    rotacoes = (
        img,
        cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE),
        cv2.rotate(img, cv2.ROTATE_180),
        cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE),
    )
    melhor_imagem = img
    melhor_pontuacao = 0

    for candidata in rotacoes:
        try:
            dados = pytesseract.image_to_data(
                candidata, lang="por+eng", output_type=pytesseract.Output.DICT
            )
        except pytesseract.TesseractError:
            continue

        pontuacao = sum(
            max(float(confianca) - 50, 0)
            for texto, confianca in zip(dados["text"], dados["conf"])
            if texto.strip()
        )
        if pontuacao > melhor_pontuacao:
            melhor_imagem = candidata
            melhor_pontuacao = pontuacao

    return melhor_imagem


def extrair_texto(img, termos=None):
    """Extrai texto; na API, evita testar rotações quando já há termos suficientes."""

    cinza = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    texto_inicial = None
    if termos is not None:
        texto_inicial = pytesseract.image_to_string(cinza, lang="por+eng")
        texto_limpo = f" {limpar(texto_inicial)} "
        encontrados = sum(
            f" {limpar(termo)} " in texto_limpo for termo in termos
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


import regex

def limpar(texto):
    return regex.sub(r"[^\w]+", " ", str(texto).lower()).strip()


def gerar_features_bag_palavras(df, bag_palavras):
    textos = df["texto extraido"].fillna("").map(limpar)

    for palavra in bag_palavras:
        termo = limpar(palavra)
        df[palavra] = textos.map(
            lambda texto: int(f" {termo} " in f" {texto} ")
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
