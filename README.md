# MTL Diffu Guide

Neural solvers for Multi-Task Vehicle Routing Problems (VRP) with **Slot Attention**, **Dual-Pointer Decoder**, **Slot Diffusion**, and optional **Mixture-of-Experts (MoE)** on top of POMO/MVMoE.

- **Training tasks (`Train_ALL`)**: 6 VRP variants (`CVRP`, `OVRP`, `VRPB`, `VRPL`, `VRPTW`, `OVRPTW`).
- **Evaluation tasks (`ALL`)**: 16 VRP variants (the 6 above plus `OVRPB`, `OVRPL`, `VRPBL`, `VRPBTW`, `VRPLTW`, `OVRPBL`, `OVRPBTW`, `OVRPLTW`, `VRPBLTW`, `OVRPBLTW`).
- **Datasets (`data/`)**: synthetic `.pkl` datasets and reference solver solutions for the 16 VRP variants.

---

## 1. Setup

Python 3.10+ is recommended. Install PyTorch suitable for your CUDA version, then install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Use `--gpu_id 0` on a single-GPU machine or `--no_cuda` for CPU runs.

---

## 2. Training Commands

Checkpoints (`epoch-<N>.pt`), `config.json`, and `train_log.csv` are saved under `results/<timestamp>/` (or `results/URS/<timestamp>/` for URS).

### 2.1 SlotDiffModel (POMO + Slot Attention + Dual-Pointer + Slot Diffusion)

```bash
python train.py \
  --model_type SlotDiffModel \
  --problem Train_ALL \
  --problem_size 50 \
  --pomo_size 50 \
  --slot_num 16 \
  --slot_iter_num 3 \
  --enable_slot_diffusion \
  --max_timesteps 1000 \
  --denoiser_heads 4 \
  --denoiser_layers 2 \
  --lambda_diffusion 0.1 \
  --lambda_contrastive 0.01 \
  --epochs 5000 \
  --train_episodes 20000 \
  --train_batch_size 128 \
  --gpu_id 0
```

### 2.2 SlotDiffMOEModel (MVMoE + Slot Attention + Dual-Pointer + Slot Diffusion)

```bash
python train.py \
  --model_type SlotDiffMOEModel \
  --problem Train_ALL \
  --problem_size 50 \
  --pomo_size 50 \
  --num_experts 4 \
  --topk 2 \
  --expert_loc Enc0 Enc1 Enc2 Enc3 Enc4 Enc5 Dec \
  --routing_level node \
  --routing_method input_choice \
  --slot_num 16 \
  --slot_iter_num 3 \
  --enable_slot_diffusion \
  --max_timesteps 1000 \
  --denoiser_heads 4 \
  --denoiser_layers 2 \
  --lambda_diffusion 0.1 \
  --lambda_contrastive 0.01 \
  --epochs 5000 \
  --train_episodes 20000 \
  --train_batch_size 128 \
  --gpu_id 0
```

### 2.3 Baselines

#### MTL (POMO Multi-Task)
```bash
python train.py --model_type MTL --problem Train_ALL --epochs 5000 --gpu_id 0
```

#### MOE / MOE_LIGHT (MVMoE)
```bash
python train.py \
  --model_type MOE \
  --problem Train_ALL \
  --num_experts 4 \
  --topk 2 \
  --expert_loc Enc0 Enc1 Enc2 Enc3 Enc4 Enc5 Dec \
  --routing_level node \
  --routing_method input_choice \
  --epochs 5000 \
  --gpu_id 0
```

#### SHIELD
```bash
python train.py --model_type SHIELD --problem Train_ALL --epochs 5000 --gpu_id 0
```

#### URS (500 epochs, AdamW by default)
```bash
python train.py --model_type URS --problem Train_ALL --gpu_id 0
```

### 2.4 Resume Training

```bash
python train.py \
  --model_type SlotDiffMOEModel \
  --problem Train_ALL \
  --enable_slot_diffusion \
  --checkpoint results/<timestamp>/epoch-1000.pt \
  --gpu_id 0
```

---

## 3. Evaluation Commands

Test results are saved to `results/test/<timestamp>/test_results_<PROBLEM>.csv` (or `results/test/URS/<timestamp>/` for URS).

> **Important:** Keep architecture flags (`--model_type`, `--embedding_dim`, `--encoder_layer_num`, `--slot_num`, `--slot_iter_num`, `--enable_slot_diffusion`, MoE flags, etc.) consistent with the training run.

### 3.1 Evaluate SlotDiffModel on all 16 variants

```bash
python test.py \
  --model_type SlotDiffModel \
  --problem ALL \
  --problem_size 50 \
  --pomo_size 50 \
  --slot_num 16 \
  --slot_iter_num 3 \
  --enable_slot_diffusion \
  --checkpoint results/<timestamp>/epoch-5000.pt \
  --test_episodes 1000 \
  --test_batch_size 100 \
  --aug_factor 8 \
  --gpu_id 0
```

### 3.2 Evaluate SlotDiffMOEModel on all 16 variants

```bash
python test.py \
  --model_type SlotDiffMOEModel \
  --problem ALL \
  --problem_size 50 \
  --pomo_size 50 \
  --num_experts 4 \
  --topk 2 \
  --expert_loc Enc0 Enc1 Enc2 Enc3 Enc4 Enc5 Dec \
  --routing_level node \
  --routing_method input_choice \
  --slot_num 16 \
  --slot_iter_num 3 \
  --enable_slot_diffusion \
  --checkpoint results/<timestamp>/epoch-5000.pt \
  --test_episodes 1000 \
  --test_batch_size 100 \
  --aug_factor 8 \
  --gpu_id 0
```

### 3.3 Evaluate Baselines (MTL / MOE / SHIELD / URS)

```bash
# MTL
python test.py --model_type MTL --problem ALL --checkpoint results/<timestamp>/epoch-5000.pt --gpu_id 0

# MOE
python test.py --model_type MOE --problem ALL --num_experts 4 --topk 2 --checkpoint results/<timestamp>/epoch-5000.pt --gpu_id 0

# SHIELD
python test.py --model_type SHIELD --problem ALL --checkpoint results/<timestamp>/epoch-5000.pt --gpu_id 0

# URS
python test.py --model_type URS --problem ALL --checkpoint results/URS/<timestamp>/epoch-500.pt --gpu_id 0
```

To test on a single problem variant, replace `--problem ALL` with e.g. `--problem CVRP`.

---

## 4. Repository Structure

- `train.py` / `Trainer.py`: training entry point and multi-task RL + auxiliary loss loop
- `test.py` / `Tester.py`: evaluation entry point and CSV result export
- `models/`: `SlotDiffModel.py`, `SlotDiffMOEModel.py`, `SlotModel.py`, `MTLModel.py`, `MOEModel.py`, `SHIELDModel.py`, `URSModel.py`, etc.
- `envs/`: PyTorch environments for all 16 VRP variants
- `baselines/`: `urs/` model implementation and classical solvers (`HGS_baseline.py`, `HGS_pyvrp_baseline.py`, `LKH_baseline.py`, `OR-Tools_baseline.py`)
- `data/`: synthetic `.pkl` datasets and optimal/reference solutions for the 16 VRP variants
- `utils.py` / `generate_data.py`: environment/model factories and dataset generation
