import argparse
import json
import subprocess
from pathlib import Path

import numpy as np


def normalize_checkpoint_path(path):
    path = Path(path)
    if path.is_dir():
        bf16_path = path / "model_bf16.safetensors"
        if bf16_path.exists():
            return bf16_path
        return path / "model.safetensors"
    return path


def load_checkpoint_list(path):
    path = Path(path)
    if path.suffix == ".json":
        with open(path, "r") as f:
            data = json.load(f)
        if isinstance(data, dict):
            data = data.get("ckpt_paths", [])
        return data

    with open(path, "r") as f:
        return [line.strip() for line in f if line.strip() and not line.startswith("#")]


def summarize_calvin_results(ckpt_path):
    result_dir = Path(str(Path(ckpt_path).parent) + "-eval")
    if not result_dir.exists():
        raise FileNotFoundError(f"result directory not found: {result_dir}")

    accs = {}
    for result_file in result_dir.glob("*.json"):
        if "rand" not in result_file.name:
            continue
        with open(result_file, "r") as f:
            data = json.load(f)
        for key, value in data["null"]["chain_sr"].items():
            accs.setdefault(key, []).append(value)

    if not accs:
        raise RuntimeError(f"no CALVIN rand result json found in {result_dir}")

    accs = {key: float(np.mean(value)) for key, value in accs.items()}
    accs["all"] = float(np.sum(list(accs.values())))

    output_path = result_dir / "final_results.json"
    with open(output_path, "w") as f:
        json.dump(accs, f, indent=4)

    print(f"summary saved to {output_path}")
    print(accs)
    return accs


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate UAM checkpoints on CALVIN.")
    parser.add_argument(
        "ckpt_paths",
        nargs="*",
        help="Checkpoint paths or checkpoint step directories.",
    )
    parser.add_argument(
        "--ckpt-list",
        help="Text file or JSON file containing checkpoint paths.",
    )
    parser.add_argument(
        "--eval-script",
        default="eval/calvin_ddp.sh",
        help="Evaluation script used for each checkpoint.",
    )
    parser.add_argument(
        "--skip-eval",
        action="store_true",
        help="Only summarize existing evaluation results.",
    )
    parser.add_argument(
        "--skip-summary",
        action="store_true",
        help="Run evaluation but do not aggregate CALVIN result json files.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    ckpt_paths = list(args.ckpt_paths)
    if args.ckpt_list:
        ckpt_paths.extend(load_checkpoint_list(args.ckpt_list))

    if not ckpt_paths:
        raise SystemExit(
            "No checkpoints provided. Example: "
            "python eval/eval_ckpts.py /path/to/step_dir_or_model.safetensors"
        )

    eval_script = args.eval_script
    for raw_path in ckpt_paths:
        ckpt = normalize_checkpoint_path(raw_path)
        if not ckpt.exists():
            print(f"[skip] checkpoint not found: {ckpt}")
            continue

        print(f"evaluating checkpoint: {ckpt}")
        if not args.skip_eval:
            result = subprocess.run(["bash", eval_script, str(ckpt)], check=False)
            if result.returncode != 0:
                print(f"[warn] evaluation failed for {ckpt} with code {result.returncode}")
                continue

        if not args.skip_summary:
            try:
                summarize_calvin_results(ckpt)
            except Exception as exc:
                print(f"[warn] failed to summarize {ckpt}: {exc}")


if __name__ == "__main__":
    main()
