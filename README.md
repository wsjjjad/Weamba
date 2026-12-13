![Weamba • Remote Sensing 2025](orbit.svg)

# Weamba: Weather-Degraded Remote Sensing Image Restoration with Multi-Router State Space Model

Shuang Wu, Xin He, Xiang Chen  ·  *Remote Sensing* **17**(3), 458 (2025)

[Read the article](https://doi.org/10.3390/rs17030458)  ·  [Download PDF](Weamba.pdf)  ·  [Citation](#citation)

## Weamba experimental code

[Download source ZIP](Weamba-source.zip) · [Browse the model](mambairunet_arch.py)

The experiment retains the original `MambaIRUNet` class and `MambaIR_RealDN` configuration names. This snapshot includes training and inference scripts. Datasets, compiled wheels and pretrained weights are excluded. The scores below come from the paper and have not been independently reproduced with this snapshot.

1. Extract the ZIP. The original environment notes target Linux x86-64, Python 3.8, PyTorch 2.0 and CUDA 11.8. Install compatible builds of `causal-conv1d==1.1.3.post1` and `mamba-ssm==1.2.0`, then the Python dependencies listed in `environment-notes.txt`.
2. Set the paired input and target directories in `options/train_MambaIR_RealDN.yml`. Run the following from the extracted directory. For inference, replace the example checkpoint path with your own.

~~~bash
python setup.py develop --no_cuda_ext
python basicsr/train.py -opt options/train_MambaIR_RealDN.yml
python test.py --input_dir ./datasets/test/input --weights ./checkpoint.pth
~~~

Acknowledgments: [MambaIR](https://github.com/csguoh/MambaIR), [Restormer](https://github.com/swz30/Restormer) and [BasicSR](https://github.com/XPixelGroup/BasicSR).

## How it works

Haze can hide boundaries across an entire scene, while raindrops obscure small areas. Weamba uses two parallel paths to recover detail. One extracts local features, and the other scans the image along multiple routes to connect distant pixels with linear complexity in the number of pixels.

![Weamba encoder, decoder and multi-router scanning block](architecture.png)

*Figure 2, cropped from Wu, He and Chen (2025). The [paper](Weamba.pdf) and figure are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

## Dehazing results

The authors report these scores in Table 1. Higher values indicate better agreement with the reference image.

| Dataset | PSNR (dB) | SSIM |
| --- | ---: | ---: |
| RS-Haze | 39.86 | 0.9610 |
| SateHaze1k (average) | 25.55 | 0.9151 |

## Citation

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
