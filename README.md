<div align="center">

### Revisiting Fidelity-Robustness Competition in Communication Representations for Wireless Image Transmission

[Method Motivation](#-method-motivation) · [Architecture](#-network-architecture) · [Installation](#-installation--quick-start) · [Visualization](#-visualization-and-analysis) · [Citation](#-citation)

</div>

---

## 📄 Abstract

Adaptive deep joint source-channel coding is promising for wireless image transmission under varying channel quality and bandwidth constraints. Existing methods often treat SNR and CBR as generic conditioning variables, leaving their distinct roles in communication representation construction under-explored. PANDA-JSCC views latent tokens as competitors for limited reliable channel resources and decomposes representation construction into priority estimation and bottleneck allocation. Its Priority-guided Bottleneck Encoder combines entropy, hierarchical context, reconstruction-related sensitivity, and channel fragility, while its Distribution Calibration Decoder recovers synthesis-compatible representations from selectively transmitted and noisy latents.

---

## 💡 Method Motivation

At a fixed transmission budget, an informative token may still be difficult to recover in a noisy channel. PANDA-JSCC estimates transmission utility and distributes a discrete number of channel dimensions among tokens. SNR conditions reliability-aware priority and JSCC representations, whereas CBR specifies the nominal available budget.

<div align="center">
  <img src="assets/motivation.png" width="60%" alt="Comparison of generic condition control and priority-guided communication representation construction">
  <br>
  <sub><b>Figure 1.</b> Motivation for separating priority estimation from budgeted allocation.</sub>
</div>

---

## 🧠 Network Architecture


<div align="center">
  <img src="assets/system.png" width="96%" alt="Overall PANDA-JSCC architecture">
  <br>
  <sub><b>Figure 2.</b> Paper architecture diagram. Consult the implementation notes below for the switches enabled in each saved run.</sub>
  <br>
</div>

| Path | Purpose |
| :--- | :--- |
| `my_train.py` | Main training, evaluation, and priority-evidence entry point |
| `net/my_impl.py` | Models, transmission-score head, BTA, budget-aware JSCC encoder/decoder |
| `layer/` | Analysis/synthesis transforms, Swin blocks, and original JSCC layers |
| `channel/channel.py` | Memoryless AWGN, Rayleigh fading with implemented equalization, noiseless channel |
| `config.py` | Dataset locations, batch size, rate choices, SNR and CBR settings |
| `data/`, `loss/`, `utils.py` | Loading, distortion metrics, checkpoints, padding/cropping, and PSNR |
| `history/` | Selected checkpoints, logs, cached plotting data, and per-image/summary results |



---

## 🚀 Installation & Quick Start

### 1. Environment

The server uses **Python 3.10.13, PyTorch 2.1.1, and CUDA 11.8**. 

```bash
conda create -n pandajscc python=3.10 -y
conda activate pandajscc
pip install torch==2.1.1 torchvision==0.16.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
pip install timm==0.4.12
pip install "numpy<2" pillow matplotlib scipy pytorch-msssim
pip install torchmetrics torch-fidelity
```


### 2. Datasets

Edit `config.py` before running on another machine:

```python
train_data_dir = ["/path/to/train/set"]
test_data_dir = ["/path/to/test/set"]
```

The training loader reads `.png`, `.jpg`, and `.jpeg` images directly in these folders, converts them to RGB, and takes random `256 × 256` crops. Test images are padded to multiples of 64 and cropped back for image-quality evaluation. 

### 3. Train

Run commands from this directory. The archived entry point permits GPU IDs **2 or 3**; examples below use physical GPU 3. Training must start from the pretrained **non-channel initialization**. 

```bash
CUDA_VISIBLE_DEVICES=3 python my_train.py \
  --phase train --gpu-id 3 --epochs 30 \
  --checkpoint checkpoints/pretrained_non_channel.pth \
  --stage1-epochs 5 --stage2-lr 1e-5 \
  --given-budget 0.0625 --eval-snr-list 1,5,10,15 \
  --name jscc_reproduction --record-iteration
```

Stage 1 freezes the source-coding/hyperprior backbone and trains the JSCC/priority modules. Stage 2 unfreezes the model. **`--stage2-lr` changes the learning rate for all ordinary trainable parameters in Stage 2**, not a separate backbone-only optimizer group; entropy quantiles have their own auxiliary optimizer. The default training CBR choices remain `[0.02, 0.03125, 0.04, 0.05, 0.0625]`; `--given-budget` specifies the evaluation budget unless `--single-cbr-train` is used.


### 4. Evaluate a trained checkpoint

For the model used in the original iter16 rate-index and utility-map visualizations:

```bash
CUDA_VISIBLE_DEVICES=3 python my_train.py \
  --phase test --gpu-id 3 \
  --checkpoint model.pth \
  --given-budget 0.0625 --eval-snr-list 1,5,10,15 \
  --paper-artifacts --save-per-image-stats \
  --name iter16_kodak_reproduction
```

`--paper-artifacts` runs the requested SNR list and writes `metrics_summary.json/csv`. Without it, `--phase test` evaluates the single `--given-snr` condition (default 10 dB).
For Rayleigh testing, use the Rayleigh-trained checkpoint from the table below and add `--channel-type rayleigh`. 

### 5. Grid evidence

```bash
CUDA_VISIBLE_DEVICES=3 python my_train.py \
  --phase priority_evidence --gpu-id 3 \
  --checkpoint model.pth \
  --eval-snr-list 1,4,7,10,13 \
  --evidence-cbr-list 0.0208,0.0417,0.0625,0.0833,0.1042 \
  --name iter16_grid_reproduction
```

---



## 🎨 Visualization and Analysis

### Rate-index distributions (paper Figure 4)

```bash
python plot_rate_index_hist.py \
  --checkpoint model.pth \
  --data-file rate_index_histogram_data.json \
  --output-dir outputs/rate_index
```

With this JSON cache present, inference is skipped. The top panel fixes CBR at 0.0625 and scans SNR `[1,4,7,10,13]`; the bottom panel fixes SNR at 10 dB and scans the five CBRs. 

### Utility and allocation maps (paper Figure 5)

```bash
CUDA_VISIBLE_DEVICES=3 python plot_utility_allocation_map.py \
  --gpu-id 3 \
  --checkpoint model.pth \
  --image-index 0 --output-dir outputs/utility_allocation
```


---

## 📚 Citation

If you found this work useful, please cite it by: 

```bibtex
@article{pandajscc,
  title  = {Revisiting Fidelity-Robustness Competition in Communication Representations for Wireless Image Transmission},
  author = {Li, Bohan and Zhang, Beini and Yang, Xi},
  booktitle={The 41th Annual AAAI Conference on Artificial Intelligence},
  year={2026}
}
```
