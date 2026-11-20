# RetinaGuard GPU Training Guide (Google Colab T4)

This guide documents the procedure to train RetinaGuard models on Google Colab (NVIDIA T4 GPU), retrieve model checkpoints, evaluate candidates as `v3`, and compare them against `v1` under strict clinical safety rules.

---

## 1. Google Drive Layout

Before launching the training run in Colab, package and upload the artifacts to your Google Drive account under the exact folder structure:

```text
My Drive/
└── RetinaGuard/
    ├── code.zip                      # Packed ml/, configs/, requirements
    ├── cache_512.zip                 # 3,662 512x512 preprocessed images + splits_v2.csv
    └── runs/                         # Output directory created automatically
        └── gpu_b3_512/
            ├── best.pt               # Checkpoint with highest Validation QWK
            ├── last.pt               # Checkpoint from final epoch (resumable)
            ├── metrics.csv           # Epoch-by-epoch loss, QWK, sensitivity, specificity, AUC
            └── gpu_b3_512_artifacts.zip
```

### Creating the Packages Locally
From your local workspace, generate the two archives:
```bash
python ml/scripts/package_for_colab.py
```
This produces:
- `dist_colab/code.zip`: Clean codebase with zero secrets, weights, data, or logs.
- `dist_colab/cache_512.zip`: 3,662 cached APTOS fundus images and `splits_v2.csv`.

Upload both `.zip` files into Google Drive folder `RetinaGuard/`.

---

## 2. Google Colab Execution Steps

1. Open [Google Colab](https://colab.research.google.com).
2. Upload notebook [`ml/notebooks/train_gpu_colab.ipynb`](file:///d:/RetinaGuard/ml/notebooks/train_gpu_colab.ipynb).
3. Switch runtime to GPU:
   - **Runtime** &rarr; **Change runtime type** &rarr; **Hardware accelerator** &rarr; Select **T4 GPU**.
4. Run the notebook cells sequentially:
   - **Cell 1 (Hardware Check)**: Confirms NVIDIA T4 is active and halts if CPU runtime is detected.
   - **Cell 2 (Mount Drive)**: Authorizes Google Drive access at `/content/drive`.
   - **Cell 3 (Fast Local NVMe Extract)**: Unzips `code.zip` and `cache_512.zip` into fast local NVMe `/content/rg`.
   - **Cell 4 (Dependency Setup)**: Installs `timm`, `onnx`, `onnxruntime`, `scikit-learn`, `pyyaml`, `pandas`, and `pillow` without re-installing or modifying torch.
   - **Cell 5 (Dataset Verification)**: Confirms exactly 3,662 images in cache and strictly verifies train (2,551) and val (559) splits. Test split and IDRiD are never touched.
   - **Cell 6 (Training Execution)**: Runs `ml/scripts/train.py` with `configs/gpu_b3_512.yaml`.
   - **Cell 7 (Optional Resume)**: Use this cell if a Colab session disconnects or preempts.
   - **Cell 8 (Metrics Inspection)**: Renders the full `metrics.csv` table and prints the best epoch by VAL QWK.
   - **Cell 9 (Artifact Archive)**: Zips `best.pt`, `last.pt`, and `metrics.csv` directly into `MyDrive/RetinaGuard/runs/gpu_b3_512/`.

---

## 3. Bringing Checkpoint Back to Local Repository

Once training concludes:
1. Download `best.pt` (or `gpu_b3_512_artifacts.zip`) from Google Drive:
   `MyDrive/RetinaGuard/runs/gpu_b3_512/best.pt`.
2. Move it into your local workspace at:
   ```text
   d:/RetinaGuard/ml/runs/gpu_b3_512/best.pt
   ```
3. Verify the checkpoint loads cleanly:
   ```bash
   python -c "import torch; ckpt = torch.load('ml/runs/gpu_b3_512/best.pt', map_location='cpu'); print('Loaded Epoch:', ckpt.get('epoch'), 'Best QWK:', ckpt.get('best_qwk'))"
   ```

---

## 4. Evaluating Candidate as v3

Run the production evaluation pipeline on `best.pt` to compute temperature calibration, out-of-distribution (OOD) feature statistics, abstention bands, ONNX export, and registry registration:

```bash
python ml/scripts/eval_pipeline.py \
    --checkpoint ml/runs/gpu_b3_512/best.pt \
    --version v3 \
    --out-dir ml/evaluation/val_report_v3
```

This will automatically:
- Fit post-hoc temperature scaling ($T^*$) on the validation split.
- Generate calibration reliability diagrams and confusion matrices.
- Compute Mahalanobis OOD feature statistics and save `models/ood_stats_v3.npz`.
- Export the calibrated model to `ml/exports/retinaguard_dr_v3.onnx` with parity testing.
- Append `v3` to `models/registry.json` as **inactive** (`active: false`), leaving `v1` as the active operational model.

---

## 5. Statistical Model Comparison (v1 vs v3)

Compare the active baseline `v1` against candidate `v3` across all validation cohorts:

```bash
python ml/scripts/compare_v1_v2.py --vA v1 --vB v3
```

This performs:
- **Operating-point-free evaluation**: ROC curves, AUC, sensitivity at fixed specificity (0.80, 0.90), and specificity at fixed sensitivity (0.90, 0.95).
- **Paired Bootstrap (1,000 resamples)**: Exact 95% bootstrap confidence intervals for $\Delta \text{AUC} = \text{AUC}_{v3} - \text{AUC}_{v1}$.
- **Over-triage & Escalation Analysis**: False positive triage rates on non-referable cases (ICDR 0-1) and sensitivity on sight-threatening cases (ICDR 3-4).
- Saves full numerical comparison report to `ml/evaluation/comparison_v1_v3/comparison_v1_v3.json`.

---

## 6. Clinical Promotion Rule

`v3` can **only** replace `v1` as the active production model in `models/registry.json` if **all three** of the following conditions are met:

1. **External Generalization Superiority**:
   - The IDRiD cohort ROC-AUC improvement is statistically significant:
     $$\Delta \text{AUC}_{\text{IDRiD}} = \text{AUC}_{v3} - \text{AUC}_{v1} > 0$$
     with a 95% paired bootstrap confidence interval strictly excluding zero ($\text{CI}_{\text{lower}} > 0$).
2. **In-Domain Non-Inferiority**:
   - The validation set ROC-AUC ($\text{AUC}_{\text{VAL}}$) and Quadratic Weighted Kappa ($\text{QWK}_{\text{VAL}}$) must not degrade beyond the lower bound of the 95% confidence interval of `v1`.
3. **Acceptable Over-Triage Burden**:
   - The false positive referral rate on healthy/mild images ($\text{Grade} \le 1$ escalated to PRIORITY/URGENT) does not cause clinical service saturation (over-triage delta $\le +5\%$).
   - Sight-threatening disease sensitivity ($\text{Grade} \ge 3$) at the SOON triage cutoff ($0.05$) remains $\ge 95\%$.

If all criteria pass, `v3` can be promoted to active in `models/registry.json` following clinical review. Until then, `v1` remains the active screening model.
