# PAFCNet

PyTorch implementation of **Parameter-Dynamic Adaptive Fusion and Calibration Network for RGBT Tracking**. [Paper on arXiv](https://arxiv.org/abs/2608.01807)

## Introduction

![PAFCNet architecture showing the RGB and thermal branches, target-conditioned fusion, and temporal calibration](img/architecture.png)

PAFCNet tracks objects in paired RGB and thermal infrared (TIR) sequences. It adapts the fusion and temporal calibration parameters as target appearance and modality reliability change.

- The **Target-Adaptive Hypernetwork (TA-HyperNet)** uses the initial and updated templates to generate target-conditioned parameters.
- The **Target-Aware Parameter-Dynamic Fusion Module (TPDFM)** uses these parameters to adapt RGB and TIR feature fusion in the last three ViT layers.
- The **Dynamic Spatio-Temporal Calibration Module (DSCM)** recalibrates historical tokens in each modality before propagating them to the next frame.

## Attention Evolution

![RGB and thermal attention maps comparing the baseline, TPDFM, and DSCM](img/attention-evolution.jpg)

The top row shows the RGB branch and the bottom row shows the TIR branch. In these examples, TPDFM concentrates attention on the target and DSCM further suppresses distracting responses.

### Models and Results

Download the PAFCNet checkpoints and tracking results from [Baidu Netdisk](https://pan.baidu.com/s/1coyXzoY2YCN9Q5D0kQ5INA?pwd=RGBT). The extraction code is `RGBT`.

| Model | Config | Search crop | Template crop |
| --- | --- | ---: | ---: |
| PAFCNet-256 | [`rgbt`](experiments/bat/rgbt.yaml) | 256 × 256 | 128 × 128 |
| PAFCNet-384 | [`rgbt_192_384`](experiments/bat/rgbt_192_384.yaml) | 384 × 384 | 192 × 192 |

### Installation

For CUDA training on Linux, run the repository installer from the project root.

```bash
conda create -n pafcnet python=3.10
conda activate pafcnet
bash install_bat.sh
```

### Data Preparation and Path Setting

Download [LasHeR](https://github.com/BUGPLEASEOUT/LasHeR) for training. The [RGBT benchmark resources](https://github.com/gzc-tracking/RGBT_Datasets-and-benchmark-code#rgbt-tracking-datasets-and-benchmark-code) also provide GTOT, RGBT210, and RGBT234.

The training and validation loaders both look for sequence folders directly under `lasher_dir`. If the LasHeR archive separates `TrainingSet` and `TestingSet`, make the sequence folders from both splits available under the same root. Each training or validation sequence needs `visible/`, `infrared/`, and `init.txt`. The inference runner uses `visible.txt` and `infrared.txt` for LasHeR and RGBT234.

To generate local settings with `data/LasHeR` as the LasHeR root, run the following from the project root.

```bash
python tracking/create_default_local_file.py --workspace_dir . --data_dir ./data --save_dir ./output
```

Edit [`lib/train/admin/local.py`](lib/train/admin/local.py) to change `lasher_dir` and [`lib/test/evaluation/local.py`](lib/test/evaluation/local.py) to change the checkpoint save root. For inference, `--dataset_root` points directly to the directory containing the benchmark's sequence folders.

### Training

Save the [DropTrack K700-800E-AllData weights](https://drive.google.com/file/d/1l0YSK0QLPGVIGiNXwlaWp5uhIkJawJqh/view?usp=sharing) as `pretrained/DropTrack_k700_800E_alldata.pth.tar`.

```bash
bash train_bat.sh
```

The script selects `rgbt` and uses three GPUs by default. Set `--config rgbt_192_384` in [`train_bat.sh`](train_bat.sh) for PAFCNet-384 and adjust `--nproc_per_node` to match the number of GPUs available.

### Test

For example, run PAFCNet-384 on RGBT234 with a downloaded checkpoint. Replace the paths with your dataset and checkpoint locations.

```bash
python RGBT_workspace/test_rgbt_mgpus.py --dataset_name RGBT234 --yaml_name rgbt_192_384 --dataset_root ./data/RGBT234 --checkpoint ./output/checkpoints/train/bat/rgbt_192_384/BATrack_ep0017.pth.tar
```

Select `GTOT`, `RGBT210`, `RGBT234`, or `LasHeR` with `--dataset_name`. Predictions are saved as one `x y width height` row per paired frame. Use `--results_dir` to set the output directory.

### Evaluation

Install the [RGBT Python evaluation toolkit](https://github.com/Alexadlu/RGBT_toolkit_python) and update `tracker_list` in the corresponding script to point to the downloaded results or the output of your inference run.

```bash
python -m pip install rgbt
python eval_lasher.py
python eval_rgbt234.py
python eval_rgbt210.py
python eval_gtot.py
```

## Results

Scores are percentages from Table 1 of the [PAFCNet paper](https://arxiv.org/pdf/2608.01807#page=6).

| Benchmark | Metrics | PAFCNet-256 | PAFCNet-384 |
| --- | --- | ---: | ---: |
| GTOT | MPR / MSR | 95.0 / 81.1 | 95.3 / 80.2 |
| RGBT210 | PR / SR | 92.4 / 67.2 | 92.6 / 66.8 |
| RGBT234 | MPR / MSR | 94.1 / 70.1 | 94.0 / 69.5 |
| LasHeR | PR / NPR / SR | 79.8 / 75.7 / 63.4 | 80.3 / 76.4 / 63.9 |

![LasHeR attribute-wise success rate comparison across tracking challenges](img/lasher-attributes.png)

## Citation

```bibtex
@article{ding2026pafcnet,
  title   = {Parameter-Dynamic Adaptive Fusion and Calibration Network for RGBT Tracking},
  author  = {Ding, Zhaoding and Li, Chenglong and Jin, Jiandong and Ying, Kewei and Wu, Wentao},
  journal = {arXiv preprint arXiv:2608.01807},
  year    = {2026},
  url     = {https://arxiv.org/abs/2608.01807}
}
```

## Acknowledgments

The codebase builds on [BAT](https://github.com/SparkTempest/BAT) and [OSTrack](https://github.com/botaoye/OSTrack), uses [DropTrack](https://github.com/jimmy-dq/DropTrack) weights for initialization, and uses the [RGBT Python evaluation toolkit](https://github.com/Alexadlu/RGBT_toolkit_python) to score predictions. See the [license](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md).
