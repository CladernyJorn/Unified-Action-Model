import argparse
from pathlib import Path
import sys

import torch
from tqdm import tqdm

try:
    from safetensors import safe_open
    from safetensors.torch import save_file
except ImportError:
    print("Error: safetensors library not found. Install with: pip install safetensors")
    sys.exit(1)


def load_safetensors_dict(file_path):
    tensors = {}
    with safe_open(file_path, framework="pt") as f:
        for key in f.keys():
            tensors[key] = f.get_tensor(key)
    return tensors


def bf16_output_path(source_path):
    return source_path.with_name(source_path.stem + "_bf16.safetensors")


def collect_source_files(source_path):
    if source_path.is_file():
        return [source_path]
    return sorted(source_path.glob("**/model.safetensors"))


def convert_one(source_path, output_path, overwrite=False):
    if output_path.exists() and not overwrite:
        print(f"Output file {output_path} already exists. Skipping.")
        return

    tensors = load_safetensors_dict(source_path)
    tensors = {key: value.to(torch.bfloat16) for key, value in tensors.items()}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, output_path)
    print(f"saved bf16 checkpoint: {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Convert safetensors checkpoints to bfloat16.")
    parser.add_argument(
        "source",
        help="A .safetensors file or a directory containing model.safetensors files.",
    )
    parser.add_argument(
        "--output",
        help="Output path. Only valid when source is a single file.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing *_bf16.safetensors files.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    source_path = Path(args.source)
    if not source_path.exists():
        raise FileNotFoundError(source_path)

    source_files = collect_source_files(source_path)
    if args.output and len(source_files) != 1:
        raise ValueError("--output can only be used with a single source file")

    for source_file in tqdm(source_files):
        output_path = Path(args.output) if args.output else bf16_output_path(source_file)
        convert_one(source_file, output_path, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
