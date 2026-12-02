import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

import kagglehub
from PIL import Image, UnidentifiedImageError
from preparar_divisao import preparar_divisao_sem_duplicatas


DATASET_ID = "kritikseth/fruit-and-vegetable-image-recognition"
SPLITS = ("train", "validation", "test")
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


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Audita a divisão sem duplicatas, criando-a se ainda não existir.",
    )
    args = parser.parse_args()

    dataset_path = Path(kagglehub.dataset_download(DATASET_ID))
    if args.clean:
        dataset_path = preparar_divisao_sem_duplicatas(dataset_path)

    class_sets = {}
    duplicate_candidates = defaultdict(list)
    corrupt_images = []

    for split in SPLITS:
        split_path = dataset_path / split
        if not split_path.is_dir():
            raise FileNotFoundError(f"Partição não encontrada: {split_path}")

        class_directories = sorted(
            path for path in split_path.iterdir() if path.is_dir()
        )
        class_sets[split] = {path.name for path in class_directories}
        split_total = 0

        print(f"\n{split.upper()}")
        for class_directory in class_directories:
            images = sorted(
                path
                for path in class_directory.rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            )
            split_total += len(images)
            print(f"  {class_directory.name}: {len(images)}")

            for image_path in images:
                try:
                    with Image.open(image_path) as image:
                        image.verify()
                except (
                    Image.DecompressionBombError,
                    OSError,
                    SyntaxError,
                    UnidentifiedImageError,
                    ValueError,
                ) as error:
                    corrupt_images.append((split, image_path, str(error)))

                duplicate_candidates[sha256_file(image_path)].append(
                    (split, class_directory.name, image_path)
                )

        print(f"Total em {split}: {split_total}")

    reference_classes = class_sets["train"]
    for split in SPLITS[1:]:
        missing = sorted(reference_classes - class_sets[split])
        extra = sorted(class_sets[split] - reference_classes)
        if missing or extra:
            print(f"\nClasses diferentes em {split}:")
            print(f"  Ausentes: {missing or 'nenhuma'}")
            print(f"  Extras: {extra or 'nenhuma'}")
        else:
            print(f"\n{split}: mesmas pastas de classe que treino.")

    cross_split_duplicates = [
        entries
        for entries in duplicate_candidates.values()
        if len({split for split, _, _ in entries}) > 1
    ]
    test_duplicate_paths = {
        image_path
        for entries in cross_split_duplicates
        for split, _, image_path in entries
        if split == "test"
    }
    train_test_groups = [
        entries
        for entries in cross_split_duplicates
        if {"train", "test"} <= {split for split, _, _ in entries}
    ]
    validation_test_groups = [
        entries
        for entries in cross_split_duplicates
        if {"validation", "test"} <= {split for split, _, _ in entries}
    ]
    label_mismatch_groups = [
        entries
        for entries in duplicate_candidates.values()
        if len({class_name for _, class_name, _ in entries}) > 1
    ]
    cross_split_label_mismatch_groups = [
        entries
        for entries in cross_split_duplicates
        if len({class_name for _, class_name, _ in entries}) > 1
    ]

    print(
        f"\nGrupos de arquivos idênticos entre partições: "
        f"{len(cross_split_duplicates)}"
    )
    print(
        f"Grupos presentes em treino e teste: {len(train_test_groups)}"
    )
    print(
        f"Grupos presentes em validação e teste: "
        f"{len(validation_test_groups)}"
    )
    print(
        f"Arquivos únicos do teste duplicados em outra partição: "
        f"{len(test_duplicate_paths)}"
    )
    print(
        f"Grupos duplicados com nomes de classe diferentes: "
        f"{len(label_mismatch_groups)}"
    )
    print(
        f"Grupos com rótulos diferentes que cruzam partições: "
        f"{len(cross_split_label_mismatch_groups)}"
    )

    print("\nAté cinco exemplos de duplicatas:")
    for entries in cross_split_duplicates[:5]:
        for split, class_name, image_path in entries:
            print(f"  {split}/{class_name}/{image_path.name}")

    if cross_split_label_mismatch_groups:
        print("\nDuplicatas entre partições com nomes de classe diferentes:")
        for entries in cross_split_label_mismatch_groups:
            for split, class_name, image_path in entries:
                print(f"  {split}/{class_name}/{image_path.name}")

    print(f"\nArquivos de imagem inválidos: {len(corrupt_images)}")
    for split, image_path, error in corrupt_images:
        print(f"  {split}/{image_path.relative_to(dataset_path)}: {error}")

    print(
        "\nA comparação por SHA-256 encontra arquivos byte a byte idênticos; "
        "não identifica imagens visualmente iguais salvas em formatos diferentes."
    )


if __name__ == "__main__":
    main()
