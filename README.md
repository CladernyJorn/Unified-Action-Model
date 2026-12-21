# UAM: Unified-Action-Model

<p>
  <a href="https://scholar.google.com/citations?user=6is33pIAAAAJ&amp;hl=zh-CN" target="_blank" rel="noopener">Jianke Zhang<sup>*1</sup></a>,
  Yuanfei Luo<sup>*2</sup>,
  <a href="https://scholar.google.com/citations?user=WamdPtwAAAAJ&amp;hl=zh-CN" target="_blank" rel="noopener">Yucheng Hu<sup>*1</sup></a>,
  <a href="https://scholar.google.com/citations?user=ziGzPNgAAAAJ&amp;hl=zh-CN" target="_blank" rel="noopener">Xiaoyu Chen<sup>1</sup></a>,
  <a href="https://scholar.google.com/citations?user=rBeZZPMAAAAJ&amp;hl=zh-CN" target="_blank" rel="noopener">Yanjiang Guo<sup>1</sup></a>,
  Ziyang Liu<sup>2</sup>,
  Hongbin Xu<sup>2</sup>,
  Tian Lan<sup>2</sup>,
  Jianyu Chen<sup>1,S</sup>
</p>
<p><sup>1</sup>Tsinghua University &middot; <sup>2</sup>ByteDance Seed</p>

This repository contains the UAM implementation for vision-language-action training and evaluation. Building on top of released Bagel, UAM keeps the pretrained VLM backbone and adds an action-oriented dorsal branch trained with visual dynamics prediction and action flow matching.

Project page: [https://cladernyjorn.github.io/Unified-Action-Model.github.io/](https://cladernyjorn.github.io/Unified-Action-Model.github.io/)

Paper: [UAM: A Dual-Stream Perspective on Forgetting in VLA Training](https://arxiv.org/pdf/2605.15735)

**Code license** · [CC BY-NC 4.0](LICENSE) · UAM contributions are for noncommercial use only. See [License](#license) for third-party terms.

## Paper Overview

UAM studies a common failure mode in VLA fine-tuning: directly adapting a pretrained VLM for robot control can improve action prediction while damaging the model's original semantic and multimodal understanding ability. The paper refers to this as an embodiment tax. UAM addresses it with a bridge-and-decoupling design: the pretrained VLM keeps semantic perception, a dorsal expert learns visual dynamics as an intermediate bridge, and an action expert focuses on control.

<p align="center">
  <img src="media/method-overview-last.png" width="100%" alt="UAM method overview">
</p>

The key idea is to avoid forcing one shared stream to carry semantics, dynamics, and control at the same time. Instead, UAM uses a Mixture-of-Transformers style routing structure to connect:

- `Pretrained VLM`: preserves visual-language semantics and general multimodal understanding.
- `Dorsal Expert`: models visual dynamics and bridges the semantic-control gap.
- `Action Expert`: predicts robot actions from the bridged representation.

This design is intended to make action learning less destructive to the base model's VLM capability while still improving action accuracy and out-of-distribution generalization.

<p align="center">
  <img src="media/exp-repr.png" width="72%" alt="UAM representation comparison">
</p>

The paper also evaluates whether the model retains general VLM ability after action-only training. UAM is trained without freezing the base parameters and still preserves strong multimodal benchmark performance compared with other VLA methods.

<p align="center">
  <img src="media/vqa-score.png" width="72%" alt="UAM VQA and multimodal understanding results">
</p>

## Code Scope

This repository contains the training and evaluation pipelines for UAM. General multimodal language/VQA evaluation is run through [vlmevalkit](https://github.com/open-compass/vlmevalkit) rather than reimplemented here.

The released code path is intentionally narrowed to UAM robot training and testing:

- Model code: `modeling/uam`
- Training entry: `train/train_uam.py`
- Canonical training script: `scripts/train_uam.sh`
- Inference implementation: `inferencer_uam.py`
- Single-step inference: `infz_aloha_act.py`
- Task environment wrappers: `eval/model_wrapper.py`, `eval/aloha_model_wrapper.py`, `eval/robotwin_model_wrapper.py`
- CALVIN checkpoint evaluation: `eval/eval_ckpts.py`
- UAM VLM/VQA capability wrapper: `eval/vqa_model_wrapper.py`


## Dataset Preparation

The public configs are:

- `data/configs/calvin_config.yaml`
- `data/configs/aloha_config.yaml`
- `data/configs/robotwin_config.yaml`

Dataset paths are set manually in [data/dataset_info.py](data/dataset_info.py). Before training/evaluation, edit these constants directly:

```python
CALVIN_TRAIN_DIR = "/path/to/calvin/task_ABC_D/training"
CALVIN_VAL_DIR = "/path/to/calvin/task_ABC_D/validation"
ALOHA_DIR = "/path/to/aloha/task30_1"
ALOHA_JSONL = "/path/to/aloha/task30_1/data_info.jsonl"
ROBOTWIN_DIR = "/path/to/robotwin"
ROBOTWIN_JSONL = "/path/to/robotwin_index.jsonl"
```

### CALVIN

Download the official CALVIN dataset and use the Task ABCD split. Then set:

```python
CALVIN_TRAIN_DIR = "/path/to/calvin/task_ABC_D/training"
CALVIN_VAL_DIR = "/path/to/calvin/task_ABC_D/validation"
```

The CALVIN loader expects the standard official folder layout, including the `lang_clip_resnet50/auto_lang_ann.npy` annotations under the split directory.

### RoboTwin

UAM code supports the official RoboTwin data format directly. The only extra file required by this training code is a content index that lists each episode hdf5 file and its corresponding instruction file.

The index format follows [Robotwin_subset/robotwin_16_subset.jsonl](Robotwin_subset/robotwin_16_subset.jsonl). Despite the `.jsonl` suffix, the loader reads it with `json.load`, so the file should be a JSON list:

```json
[
  {
    "data_path": "/path/to/robotwin/task_name/demo_clean/data/episode0.hdf5",
    "instruction_path": "/path/to/robotwin/task_name/demo_clean/instructions/episode0.json"
  },
  {
    "data_path": "/path/to/robotwin/task_name/demo_clean/data/episode1.hdf5",
    "instruction_path": "/path/to/robotwin/task_name/demo_clean/instructions/episode1.json"
  }
]
```

Then point `ROBOTWIN_JSONL` in `data/dataset_info.py` to that index file. The bundled `Robotwin_subset/robotwin_16_subset.jsonl` contains two example entries. Replace them with paths for your local RoboTwin episodes before training.

## Training

Run the commands below from the repository root. The dataset loaders require `h5py`, and the model imports `flash_attn`. Use a FlashAttention build compatible with your PyTorch and CUDA environment.

```bash
pip install -r requirements.txt
pip install h5py
pip install flash-attn --no-build-isolation
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

Pass the pretrained base model path explicitly, then choose a task:

```bash
scripts/train_uam.sh calvin /path/to/BAGEL-7B-MoT
scripts/train_uam.sh aloha /path/to/BAGEL-7B-MoT
scripts/train_uam.sh robotwin /path/to/BAGEL-7B-MoT
```

Training options such as GPU count, learning rate, freeze settings, output directory, and total steps are defined near the top of `scripts/train_uam.sh`. Edit those values directly for custom runs; the script does not rely on environment variable overrides.

The script forwards to `train/train_uam.py` and writes `model_args.json`, `data_args.json`, and `training_args.json` into the run directory. These files are required by the evaluation wrappers.

### Optional Checkpoint Conversion

Training checkpoints are saved as `model.safetensors`. For inference and evaluation, you can optionally convert them to bfloat16 to reduce checkpoint size:

```bash
python transfer_fp32_bf16.py /path/to/checkpoint/model.safetensors
```

This creates `/path/to/checkpoint/model_bf16.safetensors`. You can also pass a run/checkpoint directory to convert every nested `model.safetensors` found under it, use `--overwrite` if you want to regenerate existing `*_bf16.safetensors` files:

```bash
python transfer_fp32_bf16.py /path/to/run_or_checkpoints_dir --overwrite
```

The single-step inference scripts and evaluation wrappers can use the converted file directly. If you pass `model.safetensors`, they will also try to create/use the matching `model_bf16.safetensors` automatically.


## Single-Step Inference

`infz_aloha_act.py` is kept as the single-step inference demo. By default, it runs Visual-Question-Answering and open-loop action inference and future-image prediction from `samples/VQA-case` and `samples/action-case`:

```bash
python infz_aloha_act.py /path/to/checkpoint/model_bf16.safetensors \
  --basemodel_dir /path/to/BAGEL-7B-MoT
```

Use `--test_sample_dir` to point to another open-loop action case directory. The directory should contain `cot.jsonl` and an `image/` subfolder:

```bash
python infz_aloha_act.py /path/to/checkpoint/model_bf16.safetensors \
  --basemodel_dir /path/to/BAGEL-7B-MoT \
  --test_sample_dir /path/to/action-case
```

VQA runs by default. The current `--vqa` flag skips these checks. To use a different VQA directory, pass `--vqa_json_dir` as shown below.

```bash
python infz_aloha_act.py /path/to/checkpoint/model_bf16.safetensors \
  --basemodel_dir /path/to/BAGEL-7B-MoT \
  --vqa_json_dir /path/to/vqa-case
```

The script loads UAM through `inferencer_uam.py`.

## Action Rollout

### CALVIN ABC-D

Install the official CALVIN benchmark first: [mees/calvin](https://github.com/mees/calvin). The evaluation scripts also import `hydra-core`, `omegaconf`, `termcolor`, and `scikit-image`. After CALVIN and its task data are ready, use `eval/eval_ckpts.py` to batch-evaluate checkpoints on the ABC-D task setting.

Evaluate one or more checkpoints:

```bash
python eval/eval_ckpts.py /path/to/0003200 /path/to/0006400/model.safetensors
```

Evaluate checkpoints listed in a text file:

```bash
python eval/eval_ckpts.py --ckpt-list ckpts.txt
```

`eval/eval_ckpts.py` calls `eval/calvin_ddp.sh` by default and aggregates CALVIN result json files into `final_results.json`.

### RoboTwin and Real-World

For RoboTwin and real-world ALOHA rollout tests, this repository provides complete model-loading and action-inference wrappers:

- RoboTwin: `eval/robotwin_model_wrapper.py`
- ALOHA: `eval/aloha_model_wrapper.py`

These wrappers load trained UAM checkpoint, prepare the interleaved visual-language inputs, and return predicted action chunks. Connect the wrapper to the corresponding simulator or robot-control environment loop, then call its step/action interface during rollout.


## VLM/VQA Evaluation

We use [VLMEvalKit](https://github.com/open-compass/VLMEvalKit) to evaluate UAM's retained multimodal language ability. This repository provides `eval/vqa_model_wrapper.py`, which exposes a `CustomModel` wrapper for connecting a trained UAM checkpoint to VLMEvalKit-style evaluation code.

The wrapper uses `interleave_inference_wo_action`, so it tests multimodal understanding without running the action head.

```python
from eval.vqa_model_wrapper import CustomModel

model = CustomModel(
    ckpt_path="/path/to/checkpoint/model.safetensors",
    basemodel_dir="/path/to/BAGEL-7B-MoT",
)

answer = model.chat(
    question="What is the robot holding?",
    images=["/path/to/image.png"],
    dataset=None,
)
print(answer)
```


## Dataset and Model Paths

- Dataset paths: edit `data/dataset_info.py` directly.
- Checkpoint paths: always pass via command-line arguments (e.g. `ckpt_path`, `--ckpt_path`).
- Base model path: pass explicitly in training/inference commands (`/path/to/BAGEL-7B-MoT`).

## Acknowledgements

UAM is built on top of the released BAGEL model and codebase. We sincerely thank the BAGEL authors for releasing a strong open-source foundation for unified multimodal modeling. We also thank the VLMEvalKit project for providing a convenient evaluation toolkit for multimodal language/VQA benchmarks.

## License

The UAM authors release their original code and their modifications to Apache-licensed code under the [Creative Commons Attribution-NonCommercial 4.0 International License](LICENSE). You may share and adapt these contributions for noncommercial purposes. When sharing, credit the UAM authors, link to [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), retain applicable notices, and indicate any changes. Commercial use requires separate permission from the relevant rights holders.

Third-party material retains its own terms.

- [BAGEL](https://github.com/ByteDance-Seed/Bagel) and other upstream code marked Apache-2.0 remain under the [Apache License 2.0](LICENSES/Apache-2.0.txt). In files with both licenses, CC BY-NC 4.0 applies to the UAM modifications.
- [data/video_utils.py](data/video_utils.py) retains its [MIT license](LICENSES/MIT.txt).
- [modeling_utils.py](modeling/uam/modeling_utils.py) and [refer.py](modeling/uam/refer.py) include code derived from [DiT](https://github.com/facebookresearch/DiT) under [CC BY-NC 4.0](LICENSE).

This release does not change licenses already granted for earlier versions of the repository. External model weights and datasets are subject to their respective terms.

## Citation

If you find this code useful, please cite both UAM and BAGELVLA:

```bibtex
@article{zhang2026uam,
  title   = {UAM: A Dual-Stream Perspective on Forgetting in VLA Training},
  author  = {Zhang, Jianke and Luo, Yuanfei and Hu, Yucheng and Chen, Xiaoyu and Guo, Yanjiang and Liu, Ziyang and Xu, Hongbin and Lan, Tian and Chen, Jianyu},
  journal = {arXiv preprint arXiv:2605.15735},
  year    = {2026}
}

@article{hu2026bagelvla,
  title={Bagelvla: Enhancing long-horizon manipulation via interleaved vision-language-action generation},
  author={Hu, Yucheng and Zhang, Jianke and Luo, Yuanfei and Guo, Yanjiang and Chen, Xiaoyu and Sun, Xinshu and Feng, Kun and Lu, Qingzhou and Chen, Sheng and Zhang, Yangang and others},
  journal={arXiv preprint arXiv:2602.09849},
  year={2026}
}
```
