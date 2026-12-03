# PAFCNet

PAFCNet tracks objects in paired visible and thermal image sequences. The project includes 256 and 384 search configurations and per-token fusion visualization.

## Downloads

[Download the tracking results and model checkpoints from Baidu Netdisk](https://pan.baidu.com/s/1coyXzoY2YCN9Q5D0kQ5INA?pwd=RGBT)

The extraction code is `RGBT`.

## Usage
### Installation
Create and activate a conda environment:
```
conda create -n bat python=3.7
conda activate bat
```
Install the required packages:
```
bash install_bat.sh
```

### Data Preparation
Download the training datasets, It should look like:
```
$<PATH_of_Datasets>
    -- LasHeR/TrainingSet
        |-- 1boygo
        |-- 1handsth
        ...
    -- VisEvent/train
        |-- 00142_tank_outdoor2
        |-- 00143_tank_outdoor2
        ...
        |-- trainlist.txt
```

### Path Setting
Run the following command to set paths:
```
cd <PATH_of_BAT>
python tracking/create_default_local_file.py --workspace_dir . --data_dir data --save_dir ./output
```
You can also modify paths by these two files:
```
./lib/train/admin/local.py  # paths for training
./lib/test/evaluation/local.py  # paths for testing
```

### Training
Dowmload the pretrained [foundation model](https://pan.baidu.com/s/1JX7xUlr-XutcsDsOeATU1A?pwd=4lvo) (OSTrack) (Baidu Driver: 4lvo) / [foundation model](https://drive.google.com/file/d/1WSkrdJu3OEBekoRz8qnDpnvEXhdr7Oec/view?usp=sharing) (Google Drive)
and put it under ./pretrained/.
```
bash train_bat.sh
```
You can train models with various modalities and variants by modifying ```train_bat.sh```.

### Local inference

Run from the project directory using Python 3.10 and a matching PyTorch and torchvision pair. Create a project-local `.venv` with the setup commands below.

```powershell
.\.venv\Scripts\python.exe .\RGBT_workspace\test_rgbt_mgpus.py --dataset_name RGBT234 --yaml_name rgbt_192_384 --dataset_root "data\RGBT234" --video child1 --max_frames 12
```

`--dataset_root` points to the directory containing sequence folders. Each LasHeR and RGBT234 sequence contains `visible/`, `infrared/`, `visible.txt` and `infrared.txt`. Omit `--video` and `--max_frames` to process the dataset. Use `--results_dir` to write predictions to a specific directory. The default location is `RGBT_workspace/results/<dataset>/<config><epoch>/`. A frame limit adds a suffix to the default result directory. Predictions are saved as one `x y width height` row per paired frame.

| Config | Search and template crops | LasHeR epoch | RGBT234 epoch |
| --- | --- | --- | --- |
| `rgbt` | 256 and 128 | 30 | 20 |
| `rgbt_192_384` | 384 and 192 | 26 | 17 |

The runner selects these checkpoints by default. Use `--epoch` or `--checkpoint` to select another trusted project checkpoint. The 256 weights are under `output/checkpoints/train/bat/rgbt`. The 384 weights are read from the sibling directory `../384x384/checkpoints` when no checkpoint is present under `output/checkpoints/train/bat/rgbt_192_384`. The runner uses CUDA if available and otherwise selects CPU. Pass `--device cpu` to force CPU inference.

The 256 LasHeR setup uses the archived template update settings of 10 frames and a 0.65 score threshold.

To set up a fresh CPU environment, install the matching PyTorch and torchvision builds and the inference dependencies.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.1.2 torchvision==0.16.2
.\.venv\Scripts\python.exe -m pip install -r requirements-inference.txt
```

### Fusion weight visualization

Run from the project root with CUDA and the RGB-T checkpoint placed under `output/checkpoints/train/bat/rgbt/`. This example chooses 50 LasHeR training sequences using the recorded random seed.

```bash
CUDA_VISIBLE_DEVICES=0 python vis/bbox_fusion_weights_l10_l12/visualize_bbox_fusion_weights.py --train-count 50 --seed 20261202 --data-root data/LasHeR --output vis/bbox_fusion_weights_l10_l12/lasher_train50
```

Each valid sampled frame has RGB and TIR bounding-box crops and separate fusion weight maps for layers 10 and 12. The data directory must contain `init.txt`, `visible.txt`, `infrared.txt`, and paired `visible/` and `infrared/` images for each sequence.
