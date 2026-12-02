import hashlib
import os
import random
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

from PIL import Image, UnidentifiedImageError


SOURCE_SPLITS = ("train", "validation", "test")
IMAGE_SUFFIXES = {
    ".bmp",
    ".gif",
    ".jpeg",
    ".jpg",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
}
SPLIT_SEED = 42


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def preparar_divisao_sem_duplicatas(pasta_origem):
    pasta_origem = Path(pasta_origem)
    pasta_destino = pasta_origem.with_name(
        f"{pasta_origem.name}_divisao_sem_duplicatas_v1"
    )
    arquivo_pronto = pasta_destino / "_READY"

    if arquivo_pronto.is_file():
        return pasta_destino
    if pasta_destino.exists():
        raise FileExistsError(
            f"A pasta de destino existe sem marcador de conclusão: {pasta_destino}"
        )

    grupos = defaultdict(list)
    classes_por_particao = {}

    for particao in SOURCE_SPLITS:
        pasta_particao = pasta_origem / particao
        if not pasta_particao.is_dir():
            raise FileNotFoundError(f"Partição não encontrada: {pasta_particao}")

        pastas_classe = sorted(
            path for path in pasta_particao.iterdir() if path.is_dir()
        )
        classes_por_particao[particao] = {path.name for path in pastas_classe}

        for pasta_classe in pastas_classe:
            imagens = sorted(
                path
                for path in pasta_classe.rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            )
            for imagem in imagens:
                try:
                    with Image.open(imagem) as arquivo_imagem:
                        arquivo_imagem.verify()
                except (
                    Image.DecompressionBombError,
                    OSError,
                    SyntaxError,
                    UnidentifiedImageError,
                    ValueError,
                ) as error:
                    raise ValueError(f"Imagem inválida: {imagem}") from error

                digest = sha256_file(imagem)
                grupos[digest].append((pasta_classe.name, imagem))

    classes_treino = classes_por_particao["train"]
    for particao in SOURCE_SPLITS[1:]:
        if classes_por_particao[particao] != classes_treino:
            raise ValueError(
                f"As classes de {particao} não correspondem às classes de treino."
            )

    imagens_por_classe = defaultdict(list)
    conflitos = []
    for digest, entradas in grupos.items():
        rotulos = {rotulo for rotulo, _ in entradas}
        if len(rotulos) != 1:
            conflitos.append((digest, entradas))
            continue

        rotulo = next(iter(rotulos))
        arquivo_origem = min(
            (caminho for _, caminho in entradas),
            key=lambda caminho: str(caminho.relative_to(pasta_origem)),
        )
        imagens_por_classe[rotulo].append((digest, arquivo_origem))

    if set(imagens_por_classe) != classes_treino:
        raise ValueError("Uma ou mais classes não têm imagens únicas válidas.")

    for rotulo, imagens in imagens_por_classe.items():
        if len(imagens) < 3:
            raise ValueError(
                f"A classe {rotulo} tem menos de três imagens únicas para dividir."
            )

    contagens = {particao: 0 for particao in SOURCE_SPLITS}
    gerador = random.Random(SPLIT_SEED)

    with tempfile.TemporaryDirectory(
        prefix=f"{pasta_destino.name}_",
        dir=pasta_destino.parent,
    ) as pasta_temporaria:
        raiz_temporaria = Path(pasta_temporaria)

        for rotulo in sorted(imagens_por_classe):
            imagens = sorted(imagens_por_classe[rotulo])
            gerador.shuffle(imagens)

            quantidade_teste = max(1, round(len(imagens) * 0.1))
            quantidade_validacao = max(1, round(len(imagens) * 0.1))
            quantidade_treino = (
                len(imagens) - quantidade_teste - quantidade_validacao
            )
            if quantidade_treino < 1:
                raise ValueError(
                    f"Não há imagens suficientes para dividir a classe {rotulo}."
                )

            faixas = {
                "train": imagens[:quantidade_treino],
                "validation": imagens[
                    quantidade_treino : quantidade_treino + quantidade_validacao
                ],
                "test": imagens[quantidade_treino + quantidade_validacao :],
            }

            for particao, itens in faixas.items():
                pasta_classe_destino = raiz_temporaria / particao / rotulo
                pasta_classe_destino.mkdir(parents=True, exist_ok=True)

                for digest, imagem_origem in itens:
                    nome_arquivo = f"{digest}{imagem_origem.suffix.lower()}"
                    shutil.copy2(
                        imagem_origem,
                        pasta_classe_destino / nome_arquivo,
                    )
                    contagens[particao] += 1

        (raiz_temporaria / "_READY").write_text(
            f"seed={SPLIT_SEED}\n"
            f"grupos_conflitantes_excluidos={len(conflitos)}\n",
            encoding="utf-8",
        )
        os.replace(raiz_temporaria, pasta_destino)

    print(
        f"Divisão sem duplicatas criada em {pasta_destino}. "
        f"Grupos com rótulos conflitantes excluídos: {len(conflitos)}."
    )
    print(
        "Imagens por partição: "
        + ", ".join(f"{nome}={contagens[nome]}" for nome in SOURCE_SPLITS)
    )
    for digest, entradas in conflitos:
        rotulos = sorted({rotulo for rotulo, _ in entradas})
        nomes = sorted({caminho.name for _, caminho in entradas})
        print(
            f"Grupo excluído {digest[:12]}: classes={rotulos}, arquivos={nomes}"
        )

    return pasta_destino
