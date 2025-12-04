import os
import argparse
from pathlib import Path

from PIL import Image


def preprocess_image(in_path: Path, out_path: Path,
                     resize_shorter_to: int = 256,
                     crop_size: int = 224):
    """
    Carga una imagen, la reescala manteniendo aspecto para que su lado menor
    sea 'resize_shorter_to' píxeles y luego aplica un center crop de
    'crop_size' x 'crop_size'. Guarda el resultado en out_path.
    """
    # Abrir y asegurar 3 canales RGB
    img = Image.open(in_path).convert("RGB")
    w, h = img.size
    short_side = min(w, h)

    # Escala para que el lado menor quede en 'resize_shorter_to'
    scale = resize_shorter_to / float(short_side)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))

    # Resize manteniendo aspecto
    img = img.resize((new_w, new_h), Image.BICUBIC)

    # Center crop a crop_size x crop_size
    left   = (new_w - crop_size) // 2
    top    = (new_h - crop_size) // 2
    right  = left + crop_size
    bottom = top + crop_size

    img = img.crop((left, top, right, bottom))

    # Crear carpeta destino si no existe
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Guardar como JPEG (manteniendo nombre original pero ya recortado)
    img.save(out_path, format="JPEG", quality=95)


def main():
    parser = argparse.ArgumentParser(
        description="Preprocesa ILSVRC2012_img_val: "
                    "resize (lado menor=256) + center crop 224x224."
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        default="ILSVRC2012_img_val",
        help="Carpeta con las imágenes originales de validación (JPEG)."
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="ILSVRC2012_img_val_224",
        help="Carpeta donde se guardarán las imágenes preprocesadas."
    )
    parser.add_argument(
        "--resize_shorter_to",
        type=int,
        default=256,
        help="Tamaño del lado menor tras el resize (default: 256)."
    )
    parser.add_argument(
        "--crop_size",
        type=int,
        default=224,
        help="Tamaño del recorte cuadrado (default: 224)."
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Si se pasa, sobrescribe imágenes ya procesadas."
    )

    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    if not input_dir.exists():
        raise FileNotFoundError(f"Carpeta de entrada no encontrada: {input_dir}")

    # Extensiones típicas de ImageNet (val viene como .JPEG)
    exts = [".JPEG", ".jpeg", ".JPG", ".jpg", ".PNG", ".png"]

    # Recorremos recursivamente por si hubiera subcarpetas
    all_images = [
        p for p in input_dir.rglob("*")
        if p.is_file() and p.suffix in exts
    ]

    if not all_images:
        print(f"No se encontraron imágenes en {input_dir}")
        return

    print(f"Encontradas {len(all_images)} imágenes en {input_dir}")
    print(f"Guardando preprocesadas en {output_dir}")
    print(f"Resize: lado menor={args.resize_shorter_to}, crop={args.crop_size}x{args.crop_size}\n")

    for i, in_path in enumerate(all_images, start=1):
        # Mantener la misma estructura relativa (por si hay subcarpetas)
        rel_path = in_path.relative_to(input_dir)
        out_path = output_dir / rel_path

        if out_path.exists() and not args.overwrite:
            # Saltar si ya existe y no queremos sobreescribir
            if i % 1000 == 0:
                print(f"[{i}/{len(all_images)}] (skip) {rel_path}")
            continue

        try:
            preprocess_image(
                in_path,
                out_path,
                resize_shorter_to=args.resize_shorter_to,
                crop_size=args.crop_size,
            )
        except Exception as e:
            print(f"[{i}/{len(all_images)}] ERROR procesando {rel_path}: {e}")
            continue

        if i % 1000 == 0 or i == len(all_images):
            print(f"[{i}/{len(all_images)}] Procesada {rel_path}")

    print("\nPreprocesamiento completado.")


if __name__ == "__main__":
    main()
