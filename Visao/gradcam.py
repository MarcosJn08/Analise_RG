import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow import keras

from Visao.dados import CLASSES


def gradcam(modelo, imagem, classe):
    mapas = modelo.get_layer("classificador").input
    modelo_cam = keras.Model(modelo.input, [mapas, modelo.output])
    entrada = tf.convert_to_tensor(imagem[None, ...], dtype=tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(entrada)
        ativacoes, logits = modelo_cam(entrada, training=False)
        pontuacao = logits[0, classe]

    gradientes = tape.gradient(pontuacao, ativacoes)
    pesos = tf.reduce_mean(gradientes, axis=(0, 1, 2))
    calor = tf.nn.relu(tf.reduce_sum(ativacoes[0] * pesos, axis=-1))
    calor = tf.math.divide_no_nan(calor, tf.reduce_max(calor))
    return tf.image.resize(calor[..., None], imagem.shape[:2])[..., 0].numpy()


def exemplos_gradcam(y_real, probs, max_erros=6):
    previstos = probs.argmax(axis=1)
    confiancas = probs.max(axis=1)
    acertos = []
    erros_por_classe = []
    for rotulo in range(len(CLASSES)):
        corretos = np.flatnonzero((y_real == rotulo) & (previstos == rotulo))
        if corretos.size:
            acertos.append(int(corretos[np.argmax(confiancas[corretos])]))
        erros = np.flatnonzero((y_real == rotulo) & (previstos != rotulo))
        if erros.size:
            erros_por_classe.append(int(erros[np.argmax(confiancas[erros])]))
    erros = sorted(np.flatnonzero(y_real != previstos), key=confiancas.__getitem__, reverse=True)
    erros = list(dict.fromkeys([*erros_por_classe, *erros]))[:max_erros]
    return acertos, erros


def regiao_quente(calor):
    if not np.any(calor):
        return "sem ativação positiva"
    linhas = ("topo", "meio", "base")
    colunas = ("esquerda", "centro", "direita")
    blocos = [bloco for faixa in np.array_split(calor, 3, axis=0)
              for bloco in np.array_split(faixa, 3, axis=1)]
    i = int(np.argmax([bloco.mean() for bloco in blocos]))
    return f"{linhas[i // 3]} / {colunas[i % 3]}"


def mostrar_gradcam(modelo, x, y, probs, indices, detalhes=False):
    if not len(indices):
        print("Sem exemplos neste grupo.")
        return []
    fig, eixos = plt.subplots(len(indices), 3, figsize=(9, 2.8 * len(indices)), squeeze=False)
    regioes = []
    for linha, indice in zip(eixos, indices):
        previsto = int(probs[indice].argmax())
        calor = gradcam(modelo, x[indice], previsto)
        imagem = Image.fromarray(x[indice])
        if not detalhes:
            imagem = imagem.resize((16, 16), Image.Resampling.BOX)
            imagem = imagem.resize(calor.shape[::-1], Image.Resampling.NEAREST)
        real = CLASSES[y[indice]]
        predito = CLASSES[previsto]
        regiao = regiao_quente(calor)
        regioes.append({"amostra": int(indice), "real": real, "predito": predito, "regiao": regiao})
        linha[0].imshow(imagem)
        linha[0].set_title(f"Real: {real}")
        linha[1].imshow(calor, cmap="magma", vmin=0, vmax=1)
        linha[1].set_title(f"Mapa: {regiao}")
        linha[2].imshow(imagem)
        linha[2].imshow(calor, cmap="magma", vmin=0, vmax=1, alpha=0.55 * calor)
        linha[2].set_title(f"{predito} ({probs[indice, previsto]:.1%})")
        for eixo in linha:
            eixo.axis("off")
    fig.tight_layout()
    plt.show()
    plt.close(fig)
    return regioes
