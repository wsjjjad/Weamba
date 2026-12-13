# Weamba: Weather-Degraded Remote Sensing Image Restoration with Multi-Router State Space Model

**Shuang Wu, Xin He, Xiang Chen** · *Remote Sensing*, 2025

[Paper](https://doi.org/10.3390/rs17030458) · [PDF](Weamba.pdf)

## 🔍 Method

Weamba combines long-range context with local detail to remove haze and raindrops from remote sensing images.

![Weamba architecture with parallel global and local branches](architecture.png)

*Figure 2. Weamba architecture. Each local-enhanced state space module combines global context with local channel modulation.*

- **[Multi-Router Scanning Block](mrsb.py)** scans patches along Z-shaped, serpentine S and diagonal W routes, then restores their spatial order before fusion.
- **[Local Feature Modulation Block](lfmb.py)** uses pooled features to weight channels and preserve fine textures.
- **[Local-Enhanced State Space Module](weamba.py)** combines both branches in parallel with a residual connection.

![Z-shaped, serpentine S and diagonal W patch sequences](routes.png)

*Figure 3. Three routes through the same patch grid. R1 reads rows in order, R2 reverses alternate rows, and R3 follows diagonals.*

Figures 2 and 3 cropped from [Wu, He and Chen (2025)](https://doi.org/10.3390/rs17030458), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

This module-only reference implementation follows Section 3.3. It shares a Mamba layer across routes and averages the aligned outputs.

## 🛠️ Getting Started

### 1. Environment

Install CUDA-enabled PyTorch, then run on Linux:

~~~bash
pip install causal-conv1d==1.1.3.post1 mamba-ssm==1.2.0
~~~

### 2. Training

Insert the block into a restoration backbone. For a 32-channel feature map:

~~~python
from weamba import LSSM

block = LSSM(channels=32).cuda()
features = block(features)  # [B, 32, H, W] on CUDA
~~~

Train end to end on paired degraded and clean images. The paper uses 128 × 128 crops, batch size 4 and Adam with an initial learning rate of 2e-4.

## 🙏 Citing Weamba


~~~bibtex
@article{wu2025weamba,
  author = {Wu, Shuang and He, Xin and Chen, Xiang},
  title = {{Weamba}: Weather-Degraded Remote Sensing Image Restoration with Multi-Router State Space Model},
  journal = {Remote Sensing},
  year = {2025},
  volume = {17},
  number = {3},
  pages = {458},
  doi = {10.3390/rs17030458}
}
~~~

