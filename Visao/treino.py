import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tensorflow import keras
from tensorflow.keras import layers

from Visao.dados import CLASSES, DATASET, PASTA_MODELOS, carregar_split, separar_dataset


ARQUITETURAS = {
    "MobileNetV2": keras.applications.MobileNetV2,
    "EfficientNetB0": keras.applications.EfficientNetB0,
}
TAMANHO = (160, 160)
META_RECALL = 0.90


def montar_modelo(nome, tamanho):
    base = ARQUITETURAS[nome](
        input_shape=(*tamanho, 3), weights="imagenet", include_top=False
    )
    base = keras.Model(base.input, base.output, name="base_convolucional")
    base.trainable = False

    entrada = keras.Input(shape=(*tamanho, 3))
    pixels = entrada
    if nome == "MobileNetV2":
        pixels = layers.Rescaling(1.0 / 127.5, offset=-1.0)(pixels)
    # No EfficientNetB0, o reescalonamento já está dentro da base.
    mapas = base(pixels, training=False)
    extrator = keras.Model(entrada, mapas)

    cabeca = keras.Sequential([
        keras.Input(shape=base.output_shape[1:]),
        layers.GlobalAveragePooling2D(),
        layers.Dense(96, activation="relu"),
        layers.Dropout(0.25),
        layers.Dense(len(CLASSES)),
    ], name="classificador")

    modelo = keras.Model(entrada, cabeca(mapas), name=nome)
    return modelo, extrator, cabeca, base


def lotes(imagens, rotulos, batch_size, seed=None):
    ds = tf.data.Dataset.from_tensor_slices((imagens, rotulos))
    if seed is not None:
        ds = ds.shuffle(len(imagens), seed=seed)
    opcoes = tf.data.Options()
    opcoes.threading.private_threadpool_size = 2
    return ds.batch(batch_size).with_options(opcoes).prefetch(1)


def extrair_mapas(extrator, imagens, batch_size, aumento=None):
    lotes = []
    for i in range(0, len(imagens), batch_size):
        entrada = imagens[i:i + batch_size]
        if aumento is not None:
            entrada = aumento(entrada, training=True)
        lotes.append(extrator(entrada, training=False).numpy())
    return np.concatenate(lotes)


def compilar(modelo, lr):
    modelo.compile(
        optimizer=keras.optimizers.Adam(lr),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )


def parada():
    return keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=6, restore_best_weights=True
    )


def probabilidades(modelo, imagens, batch_size=16):
    saidas = []
    for i in range(0, len(imagens), batch_size):
        logits = modelo(imagens[i:i + batch_size], training=False)
        saidas.append(tf.nn.softmax(logits, axis=-1).numpy())
    return np.concatenate(saidas)


def metricas(y_real, probs):
    y_pred = probs.argmax(axis=1)
    indices = list(range(len(CLASSES)))
    relatorio = classification_report(
        y_real, y_pred, labels=indices, target_names=CLASSES,
        output_dict=True, zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_real, y_pred)),
        "precision_macro": relatorio["macro avg"]["precision"],
        "recall_macro": relatorio["macro avg"]["recall"],
        "f1_macro": relatorio["macro avg"]["f1-score"],
        "recall_minimo": min(relatorio[classe]["recall"] for classe in CLASSES),
        "classes": {classe: relatorio[classe] for classe in CLASSES},
        "matriz_confusao": confusion_matrix(y_real, y_pred, labels=indices).tolist(),
    }


def ordem_modelo(relatorio):
    return relatorio["recall_minimo"], relatorio["f1_macro"], relatorio["accuracy"]


def selecionar_modelo(resultados):
    return max(resultados, key=lambda nome: (
        ordem_modelo(resultados[nome]["validacao"]), nome == "MobileNetV2"
    ))


def treinar_modelo(nome, treino, validacao, tamanho=TAMANHO, batch_size=16,
                   epocas=30, epocas_ajuste=5, seed=42):
    keras.utils.set_random_seed(seed)
    modelo, extrator, cabeca, base = montar_modelo(nome, tamanho)
    x_treino, y_treino, _ = treino
    x_val, y_val, _ = validacao

    aumento = keras.Sequential([
        layers.RandomRotation(0.025, seed=seed),
        layers.RandomZoom(0.06, seed=seed + 1),
        layers.RandomContrast(0.12, seed=seed + 2),
    ])
    # A base está congelada, então reaproveitamos seus mapas em todas as épocas.
    mapas = extrair_mapas(extrator, x_treino, batch_size)
    mapas_aumento = extrair_mapas(extrator, x_treino, batch_size, aumento)
    mapas_val = extrair_mapas(extrator, x_val, batch_size)
    dados_treino = lotes(
        np.concatenate([mapas, mapas_aumento]), np.tile(y_treino, 2), batch_size, seed
    )
    dados_val = lotes(mapas_val, y_val, batch_size)
    compilar(cabeca, 0.001)
    historico = {"cabeca": cabeca.fit(
        dados_treino, validation_data=dados_val, epochs=epocas,
        callbacks=[parada()], verbose=2,
    ).history}

    relatorio = metricas(y_val, probabilidades(cabeca, mapas_val, batch_size))
    etapa = "cabeca"
    if epocas_ajuste:
        pesos_cabeca = modelo.get_weights()
        base.trainable = True
        for i, camada in enumerate(base.layers):
            camada.trainable = (
                i >= len(base.layers) - 24 and not isinstance(camada, layers.BatchNormalization)
            )
        dados_ajuste = lotes(x_treino, y_treino, batch_size, seed).map(
            lambda x, y: (aumento(x, training=True), y)
        )
        compilar(modelo, 0.00003)
        historico["ajuste"] = modelo.fit(
            dados_ajuste, validation_data=lotes(x_val, y_val, batch_size),
            epochs=epocas_ajuste, callbacks=[parada()], verbose=2,
        ).history
        relatorio_ajuste = metricas(y_val, probabilidades(modelo, x_val, batch_size))
        if ordem_modelo(relatorio_ajuste) > ordem_modelo(relatorio):
            relatorio, etapa = relatorio_ajuste, "ajuste"
        else:
            modelo.set_weights(pesos_cabeca)
    return modelo, historico, relatorio, etapa


def salvar_resultados(destino, divisao, resultados, tamanho, seed):
    destino = Path(destino)
    melhor = selecionar_modelo(resultados)
    relatorio = {
        "classes": list(CLASSES),
        "tamanho": list(tamanho),
        "seed": seed,
        "modelo_selecionado": melhor,
        "recall_minimo_exigido": META_RECALL,
        "atingiu_meta": resultados[melhor]["teste"]["recall_minimo"] >= META_RECALL,
        "modelos": resultados,
    }
    divisao.to_csv(destino / "divisao.csv", index=False)
    (destino / "resultados.json").write_text(
        json.dumps(relatorio, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return relatorio


def main():
    parser = argparse.ArgumentParser(description="Treina e compara os dois modelos de visão.")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--saida", type=Path, default=PASTA_MODELOS)
    parser.add_argument("--epocas", type=int, default=30)
    parser.add_argument("--ajuste", type=int, default=5)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epocas < 1 or args.ajuste < 0 or args.batch < 1:
        parser.error("Use épocas e batch positivos e ajuste maior ou igual a zero.")
    args.saida.mkdir(parents=True, exist_ok=True)

    divisao = separar_dataset(args.dataset, args.seed)
    print(divisao.groupby(["split", "classe"]).size().unstack(), flush=True)
    treino = carregar_split(divisao, args.dataset, "treino", TAMANHO)
    validacao = carregar_split(divisao, args.dataset, "validacao", TAMANHO)
    resultados = {}
    for nome in ARQUITETURAS:
        print(f"\nTreinando {nome}", flush=True)
        modelo, historico, validacao_modelo, etapa = treinar_modelo(
            nome, treino, validacao, TAMANHO, args.batch, args.epocas, args.ajuste, args.seed
        )
        modelo.save(args.saida / f"{nome}.keras")
        resultados[nome] = {"historico": historico, "validacao": validacao_modelo, "etapa": etapa}
        print(f"Recall mínimo na validação de {nome}: {validacao_modelo['recall_minimo']:.3f}")

    x_teste, y_teste, _ = carregar_split(divisao, args.dataset, "teste", TAMANHO)
    for nome in resultados:
        modelo = keras.models.load_model(args.saida / f"{nome}.keras", compile=False)
        resultados[nome]["teste"] = metricas(y_teste, probabilidades(modelo, x_teste, args.batch))
    relatorio = salvar_resultados(args.saida, divisao, resultados, TAMANHO, args.seed)
    print(f"Modelo selecionado: {relatorio['modelo_selecionado']}")
    print(f"Meta de recall no teste alcançada: {relatorio['atingiu_meta']}")


if __name__ == "__main__":
    main()
