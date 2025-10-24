# Instruct Reward Model — Training & Evaluation

This repository contains code and assets to train, test, and analyze an **instruction-conditioned reward model** that combines CLIP and LPIPS signals. It also includes a **pix2pix** baseline used for comparisons.

---

## 🔎 Quick Start (TL;DR)

```bash
# 1) Create and activate the Conda environment
conda create -n irm python=3.10 -y
conda activate irm

# 2) Install Python dependencies
pip install -r requirements.txt

# 3) Download the pix2pix baseline (REQUIRED BEFORE RUNNING TESTS/ANALYSIS)
#    Download from Google Drive and unzip into TactileNetModified/
#    You should end up with: TactileNetModified/pix2pix_baseline/

# 4) Download the Images Dataset (REQUIRED BEFORE RUNNING TESTS/ANALYSIS)
#    Download from Google Drive and save into instruct_reward_model/
#    You should end up with:
#       TactileNetModified/instruct_reward_model/train/  (containing training_dataset/)
#       TactileNetModified/instruct_reward_model/test/   (containing test_dataset/)

```

**Training:**

```bash
cd TactileNetModified/instruct_reward_model/train
python train2.py
```

**Testing:**

```bash
cd TactileNetModified/instruct_reward_model/test
python test2.py
```

**Analyze CLIP score results:**

```bash
cd TactileNetModified/instruct_reward_model/test
python analyzer.py
```

---

## 📁 Repository Layout

```text
TactileNetModified/
├─ instruct_reward_model/
│  ├─ analysis_results/
│  │  ├─ adapter_baseline_test_by_category.csv    # Aggregated metrics by category for the 30‑epoch model (weights: 0.6 CLIP / 0.4 LPIPS)
│  │  └─ adapter_baseline_test_overall.csv        # Run-level/overall metrics for the 30‑epoch model (weights: 0.6 CLIP / 0.4 LPIPS)
│  ├─ test/
│  │  ├─ analyzer.py                              # Parses & summarizes test outputs into CSVs
│  │  ├─ test_dataset/                            # Testing images
│  │  ├─ test_jsonl_readme.txt                    # Notes explaining how the test.jsonl set was selected
│  │  ├─ test.jsonl                               # Test set
│  │  ├─ test.py                                  # Initial testing script for the initial training procedure
│  │  └─ test2.py                                 # Final testing script (unfreezing & including text_encoder)
│  ├─ test_results/
│  │  ├─ 30_epochs_test/                          # Generated images + CLIP scores (30 epochs; weights: 0.6 CLIP / 0.4 LPIPS)
│  │  ├─ 50_epochs_test/                          # Generated images + CLIP scores (50 epochs; weights: 0.6 CLIP / 0.4 LPIPS)
│  │  ├─ 100_epochs_test/                         # Generated images + CLIP scores (100 epochs; weights: 0.6 CLIP / 0.4 LPIPS)
│  │  ├─ more_clip_test/                          # Generated images + CLIP scores (30 epochs; weights: 0.8 CLIP / 0.2 LPIPS)
│  │  └─ more_lpips_test/                         # Generated images + CLIP scores (30 epochs; weights: 0.2 CLIP / 0.8 LPIPS)
│  ├─ train/
│  │  ├─ train.py                                 # Initial training script (text_encoder frozen; not in loop)
│  │  ├─ train2.py                                # Final training script (text_encoder unfrozen; added to loop)
│  │  ├─ training_dataset/                        # Training images (same folder as the testing images)
│  │  ├─ training_dataset.jsonl                   # Training entries: natural image path, tactile image path, feedback, rating
│  │  └─ wandb/                                   # Optional Weights & Biases logs
│  └─ train_results/
│     ├─ 30_epochs_clips+lpips/                   # Adapter for 30‑epoch model (0.6 CLIP / 0.4 LPIPS)
│     ├─ 30_epochs_more_clip_weight/              # Adapter for 30‑epoch model (0.8 CLIP / 0.2 LPIPS)
│     ├─ 30_epochs_more_lpips/                    # Adapter for 30‑epoch model (0.2 CLIP / 0.8 LPIPS)
│     ├─ 50_epochs_clips+lpips/                   # Adapter for 50‑epoch model (0.6 CLIP / 0.4 LPIPS)
│     └─ 100_epochs_clips+lpips/                  # Adapter for 100‑epoch model (0.6 CLIP / 0.4 LPIPS)
├─ pix2pix_baseline/                              -- SHOULD BE DOWNLOADED FIRST --
│  ├─ 10k_steps/                                  # 10k steps baseline tested in experiments
│  └─ 15k_steps/                                  # Final baseline used
└─ requirements.txt                                # Python dependencies
```

---

## 🛠️ Setup

### 1) Create the Conda environment

```bash
conda create -n irm python=3.10 -y
conda activate irm
```

### 2) Install Python dependencies

```bash
pip install -r requirements.txt
```

### 3) Download the pix2pix Baseline (Required)

- Download from Google Drive: <https://drive.google.com/drive/folders/1vcKk6ylmFnn-zmwGwYuzAg9QW7y00zQl>
- Unzip into the repository's `TactileNetModified/` directory so that you have:
  - `TactileNetModified/pix2pix_baseline/`
  - Inside it, the `10k_steps/` and/or `15k_steps/` baselines

> **Note:** The tests and analyses expect this baseline to exist at `TactileNetModified/pix2pix_baseline/`.

### 4) Download the Datasets (Required)

- Download from Google Drive: <https://drive.google.com/drive/folders/1vcKk6ylmFnn-zmwGwYuzAg9QW7y00zQl>
- Save them directly into the repository’s `TactileNetModified/instruct_reward_model/` directory so that you have:
  - `TactileNetModified/instruct_reward_model/train/` → containing the `training_dataset/` folder and its images
  - `TactileNetModified/instruct_reward_model/test/` → containing the `test_dataset/` folder and its images

> **Note:** The training and evaluation scripts expect these datasets to exist at `TactileNetModified/instruct_reward_model/train/` and `TactileNetModified/instruct_reward_model/test/`.

---

## 🚆 Training

There are two training scripts:

- `train.py`: initial procedure with the **text_encoder frozen** and **not** included in the training loop.
- `train2.py`: final procedure with the **text_encoder unfrozen** and **included** in the training loop.

Run the (final) training:

```bash
cd TactileNetModified/instruct_reward_model/train
python train2.py
```

**Inputs**
- `training_dataset/`: training images (mirrors the testing images folder).
- `training_dataset.jsonl`: each line contains the natural image path, tactile image path, feedback, and rating.

**Outputs**
- Artifacts under `TactileNetModified/instruct_reward_model/train_results/` with subfolders per training regime (e.g., `30_epochs_clips+lpips/`, `50_epochs_clips+lpips/`, etc.).

---

## 🧪 Testing

Two test scripts are provided:

- `test.py`: for the initial training procedure.
- `test2.py`: for the final training procedure (text_encoder unfrozen/included).

Run the (final) test:

```bash
cd TactileNetModified/instruct_reward_model/test
python test2.py
```

**Inputs**
- `test_dataset/`: images for evaluation.
- `test.jsonl`: test entries describing the evaluation set.

**Outputs**
- Generated images and CLIP scores under `TactileNetModified/instruct_reward_model/test_results/`:
  - `30_epochs_test/` (0.6 CLIP / 0.4 LPIPS)
  - `50_epochs_test/` (0.6 CLIP / 0.4 LPIPS)
  - `100_epochs_test/` (0.6 CLIP / 0.4 LPIPS)
  - `more_clip_test/` (0.8 CLIP / 0.2 LPIPS)
  - `more_lpips_test/` (0.2 CLIP / 0.8 LPIPS)

---

## 📈 Analysis (CLIP Score Aggregation)

Use the analyzer to parse test outputs and generate CSV summaries:

```bash
cd TactileNetModified/instruct_reward_model/test
python analyzer.py
```

**Outputs**
- `TactileNetModified/instruct_reward_model/analysis_results/` with:
  - `adapter_baseline_test_by_category.csv`: Aggregated metrics by category for the 30‑epoch model (0.6 CLIP / 0.4 LPIPS).
  - `adapter_baseline_test_overall.csv`: Run‑level/overall metrics for the 30‑epoch model (0.6 CLIP / 0.4 LPIPS).

---

## 📦 What Gets Saved Where?

- **Training artifacts:** `TactileNetModified/instruct_reward_model/train_results/…`
- **Generated images & scores:** `TactileNetModified/instruct_reward_model/test_results/…`
- **Aggregated metrics (CSVs):** `TactileNetModified/instruct_reward_model/analysis_results/…`
- **Optional experiment tracking:** `TactileNetModified/instruct_reward_model/train/wandb/`

---

## ✅ Tips

- Ensure `TactileNetModified/pix2pix_baseline/` exists **before** running tests or analysis.
- Use `train2.py` and `test2.py` for the **final** training/testing procedure (unfrozen text encoder).
- Keep the CLIP/LPIPS weighting in mind when comparing results across folders:
  - Balanced: **0.6 CLIP / 0.4 LPIPS**
  - More CLIP: **0.8 CLIP / 0.2 LPIPS**
  - More LPIPS: **0.2 CLIP / 0.8 LPIPS**

---

## 📝 Requirements

Install via:

```bash
pip install -r requirements.txt
```

(See `requirements.txt` for exact versions.)

---

## 📄 License

MIT
