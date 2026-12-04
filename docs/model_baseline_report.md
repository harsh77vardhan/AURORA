# AURORA Baseline Model Report (Phase 4)

**Experiment Name:** `aurora_mobilenet_v3_large_baseline`  
**Configuration:** `configs/training_config.yaml` (`configs/preprocessing_config.yaml`)  
**Model Package:** `src/aurora/models/`  
**Checkpoints:** `models/checkpoints/best_model.pt`, `models/checkpoints/last_model.pt`, `models/trained/aurora_mobilenet_v3_large_baseline.pt`  
**Evaluation Artifacts:** `reports/model/`  
**Experiment Tracking:** `experiments/aurora_mobilenet_v3_large_baseline/`

---

## 1. Model Choice & Architecture

- **Selected Architecture:** **MobileNetV3-Large** (`torchvision.models.mobilenet_v3_large`, ImageNet pretrained `MobileNet_V3_Large_Weights.DEFAULT`), with built-in priority fallback support for `EfficientNet-B0` and `ResNet18` in `src/aurora/models/model.py`.
- **Rationale:** MobileNetV3-Large is purpose-built for low-latency on-device mobile vision inference, aligning directly with AURORA's smartphone anterior eye screening target while keeping CPU experimentation fast.
- **Parameter Budget:**
  - Total parameters: **4,208,437**
  - Frozen backbone parameters (`model.features`): **2,971,952** (70.62% of total)
  - Trainable classifier parameters (`model.classifier`): **1,236,485** (29.38% of total)
- **Classifier Head Architecture (`model.classifier`):**
  - `model.features` (`2,971,952` parameters) was frozen (`freeze_backbone: true`).
  - `classifier[0]` (`Linear(960, 1280)`, **1,230,080** parameters) and `classifier[1]` (`Hardswish()`, `0` parameters) were **retained** from the pretrained MobileNetV3-Large classifier and remained **trainable**.
  - Only `classifier[2]` (`Dropout(p=0.2, inplace=True)`, `0` parameters) and `classifier[3]` (`Linear(1280, 5)`, **6,405** parameters) were replaced for the 5 ordered classes (`Cataract`, `Conjunctivitis`, `Eyelid`, `Normal`, `Uveitis`), totaling `1,230,080 + 6,405 = 1,236,485` trainable parameters.

---

## 2. Transfer Learning & Training Configuration

- **Transfer Learning Strategy:** Convolutional feature extractor (`model.features`, `2,971,952` params) frozen (`freeze_backbone: true`), while training the full `model.classifier` head (`1,236,485` trainable parameters across the retained `classifier[0]` `Linear(960, 1280)` + `classifier[1]` `Hardswish()` layers and the replaced `classifier[2]` `Dropout(p=0.2)` + `classifier[3]` `Linear(1280, 5)` output layer) initially on CPU.
- **Dataset Splits (`odir_excluded_eye_diseases_clean_v1`):**
  - `train`: **1,321** images (42 batches)
  - `val`: **283** images (9 batches)
  - `test`: **283** images (9 batches)
- **Hyperparameters (`configs/training_config.yaml`):**
  - **Epochs:** `2` (CPU pipeline-verification baseline)
  - **Batch Size:** `32`, **Workers:** `0`, **Device:** `cpu` (`device: "auto"`)
  - **Loss:** `CrossEntropyLoss` (`label_smoothing: 0.0`, unweighted baseline)
  - **Optimizer:** `AdamW` (`learning_rate: 0.001`, `weight_decay: 0.0001`)
  - **Scheduler:** `CosineAnnealingLR` (`t_max: 2`, `eta_min: 1e-5`; `ReduceLROnPlateau` also supported)
  - **Early Stopping:** Enabled (`monitor: "val_loss"`, `patience: 3`, `min_delta: 0.0001`)
  - **Determinism:** `random_seed: 42`, `torch.use_deterministic_algorithms(True, warn_only=True)`
  - **Resume Support:** Supported via `training.resume_from` restoring model, optimizer, scheduler, epoch, best metric, and history.

---

## 3. Training & Validation Progression (2 Epochs, CPU)

| Epoch | LR | Train Loss | Train Acc | Val Loss | Val Acc | Val Macro-F1 | Val ROC-AUC (OvR) | Best |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | 0.001000 | 0.7217 | 0.7373 | 0.7682 | 0.7102 | 0.6461 | 0.9238 | Yes |
| 2 | 0.000505 | 0.4009 | 0.8547 | 0.4934 | 0.8587 | 0.8221 | 0.9588 | Yes |

![Training Curves](../reports/model/training_curves.png)

---

## 4. Test Split Evaluation Metrics (`283` Images, `best_model.pt` at Epoch 2)

> **Clinical Interpretation Warning:** The **85.51% internal test accuracy** below is **NOT diagnostic accuracy** and is **NOT evidence of clinical reliability**. It measures performance on a small (`283`-image), internally partitioned subset of the `odir_excluded_eye_diseases_clean_v1` dataset after a `2`-epoch CPU pipeline-verification run, and remains strongly influenced by resolution and aspect-ratio confounding (especially in `Normal`), uncalibrated probabilities, and lack of external clinical validation.

- **Overall Accuracy:** **0.8551** (85.51%)
- **Macro Precision:** **0.8349**
- **Macro Recall:** **0.8133**
- **Macro F1:** **0.8210**
- **Weighted F1:** **0.8549**
- **Macro ROC-AUC (OvR):** **0.9712**

### Per-Class Test Metrics

| Class | Precision | Recall | F1-Score | ROC-AUC (OvR) | Support |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Cataract` | 0.8913 | 0.7736 | 0.8283 | 0.9824 | 53 |
| `Conjunctivitis` | 0.9500 | 0.8085 | 0.8736 | 0.9791 | 47 |
| `Eyelid` | 0.7353 | 0.8621 | 0.7937 | 0.9567 | 58 |
| `Normal` | 0.9314 | 0.9794 | 0.9548 | 0.9956 | 97 |
| `Uveitis` | 0.6667 | 0.6429 | 0.6545 | 0.9424 | 28 |

![Confusion Matrix](../reports/model/confusion_matrix.png)

![Per-Class Metrics](../reports/model/per_class_metrics.png)

---

## 5. Current Limitations

1. **`85.51%` Internal Accuracy Is Not Clinical Reliability (`Normal` Resolution & Aspect-Ratio Confounding):** `85.51%` internal test accuracy must **not** be interpreted as diagnostic accuracy or clinical readiness. In particular, `Normal`'s high test F1 (`0.9548`) and ROC-AUC (`0.9956`, `95/97` recall) are heavily confounded by dataset acquisition artifacts identified in EDA (`docs/eda_report.md`): **100% of `Normal` images (`649 / 649` raw; `97 / 97` test) are tiny square thumbnails (`41–89 px`, mean `56.2×56.2 px`, median aspect ratio `1.000`, mean `3.60 KB`)**, whereas pathological classes are predominantly larger landscape images (`Cataract` mean `288.0×230.2 px`, median AR `1.252`; `Conjunctivitis` mean `351.6×251.6 px`, median AR `1.387`; `Eyelid` mean `201.6×150.5 px`, median AR `1.341`; `Uveitis` mean `339.4×251.8 px`, median AR `1.412`). Under `224×224` letterbox preprocessing, tiny square `Normal` images undergo heavy upscaling blur with zero padding bars, while larger landscape pathological images retain sharper texture and receive top/bottom black letterbox padding—allowing the model to exploit resolution, upscaling blur, square aspect ratio, and padding geometry rather than true ocular health. Sharp, high-resolution smartphone photos of healthy eyes must be tested explicitly before trusting `Normal` specificity.
2. **Minority-Class Gap (`Uveitis`):** `Uveitis` (`131` train samples) achieved the lowest F1 (`0.6545`, recall `0.6429`), with misclassifications spread toward `Eyelid` (`6`), `Cataract` (`2`), `Conjunctivitis` (`1`), and `Normal` (`1`).
3. **2-Epoch Frozen-Backbone CPU Baseline Horizon:** Only `2` epochs with `model.features` frozen were executed on CPU to verify pipeline integrity; backbone fine-tuning and full convergence experiments remain for Phase 5.
4. **No Probability Calibration or Out-of-Distribution Rejection Yet:** Raw softmax confidences are uncalibrated, and non-eye / poorly lit smartphone inputs are not yet rejected at inference time.

---

## 6. Future Improvements (Phase 5 Recommendations)

1. **Controlled Balancing & Fine-Tuning Experiments:** Compare smoothed/effective-number class weights (`docs/data_balance_strategy.md`), unfreeze the upper MobileNetV3-Large feature blocks with differential learning rates, and train to convergence with early stopping.
2. **Resolution-Shortcut Stress Testing:** Evaluate the trained model on sharp, high-resolution healthy anterior eye photos (and controlled downscale-blur ablations during training) to measure and eliminate thumbnail-resolution shortcuts.
3. **Confidence Calibration & Quality Gates:** Add temperature scaling and an image-quality / out-of-distribution check (blur, brightness, non-eye rejection) prior to clinical screening output.
4. **Mobile Export Readiness:** Benchmark quantized / ONNX / TorchScript latency once model generalization is validated.
