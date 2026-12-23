# InnVC and InnSVC

This repository contains the official implementation of the following papers:

- **InnVC**: *High-Fidelity Video Compression Based on Invertible Neural Transform and Implicit Conditioning*,
  Siyue Teng, Ho Man Kwan, Yuxuan Jiang, Fan Zhang, David Bull. [arXiv:2606.13957](https://arxiv.org/abs/2606.13957)
- **InnSVC**: *Towards Fine-Grained Scalable Video Compression*,
  Siyue Teng, Ge Gao, Fan Zhang, David Bull. IEEE VCIP 2026. [arXiv:2612.14173](https://arxiv.org/abs/2612.14173)

InnVC overfits an invertible neural network to each video and entropy-codes the resulting latent, conditioned on
features from an implicit neural field. InnSVC extends InnVC to fine-grained scalable coding: each video is coded into
a single bitstream that can be truncated at 480 points.

The InnSVC model in this repository extends the one in the VCIP paper by coding the latent in five quantization layers
instead of one. The results below are from this extended model. An updated version of the paper will be released on
arXiv.

## Installation

```bash
conda create -n innvc python=3.13.2 -y
conda activate innvc
bash install_env.sh
```

The rANS coder in `entropy_models/rans_ext` is compiled on first use and needs `nvcc` and a C++ compiler.
To build and test it:

```bash
python scripts/test_coder.py
```

## Data

We use the 1080p sequences of [UVG](https://ultravideo.fi/dataset.html) and
[MCL-JCV](https://mcl.usc.edu/mcl-jcv-dataset/) in 8-bit YUV 4:2:0. Name the files as below, or change
`dataset_dir` in `cfgs/exp/`.

```
data/UVG/Jockey_1920x1080_yuv420p.yuv
data/MCL-JCV/videoSRC01_1920x1080_yuv420p.yuv
```

PSNR and MS-SSIM are computed in RGB. The conversion uses a lookup table generated with ffmpeg (we used
the x86 build of version 6.1.1):

```bash
python scripts/make_rgb_lut.py --out data/yuv2rgb_lut.npy
```

## InnVC

<p align="center"><img src="assets/innvc.png" width="95%"></p>

Encoding trains the network on the video and writes the bitstream:

```bash
accelerate launch --num_processes 1 --mixed_precision fp16 --dynamo_backend=inductor main.py \
    --exp-cfg cfgs/exp/uvg.yaml --model-cfg cfgs/model/innvc-m_uvg.yaml --video-name Jockey --lamb 1073.7
```

The bitstream is saved as `output/uvg_innvc-m_uvg/Jockey/lamb1073.7/bitstream.bits`. To decode it:

```bash
accelerate launch --num_processes 1 --mixed_precision fp16 --dynamo_backend=inductor main.py \
    --exp-cfg cfgs/exp/uvg.yaml --model-cfg cfgs/model/innvc-m_uvg.yaml --video-name Jockey --lamb 1073.7 \
    --output-dir output/decode --bitstream output/uvg_innvc-m_uvg/Jockey/lamb1073.7/bitstream.bits
```

Decode with the same environment as for encoding (PyTorch version and GPU). `--save-yuv out.yuv` writes the decoded
video.

| Model config | Experiment config | Dataset | Epochs |
|---|---|---|---|
| `innvc-m_uvg.yaml` | `uvg.yaml` | UVG | 360 |
| `innvc-s_uvg.yaml` | `uvg.yaml` | UVG | 360 |
| `innvc-s_mcl-jcv.yaml` | `mcl-jcv.yaml` | MCL-JCV | 720 |

We use `--lamb` 1.0, 3.2, 10.2, 32.8, 104.9, 335.5, 1073.7 and 2569.3.

## InnSVC

<p align="center"><img src="assets/innsvc.png" width="95%"></p>

The latent has 96 channels, as in InnVC. Each channel is coded in five quantization layers, from coarse to fine.

**1. Train** one model per video:

```bash
accelerate launch --num_processes 1 --mixed_precision fp16 --dynamo_backend=inductor main.py \
    --exp-cfg cfgs/exp/uvg.yaml --model-cfg cfgs/model/innsvc-m_uvg.yaml --video-name Jockey --lamb 700
```

**2. Encode** the video with the trained model. This config spreads the quantization steps over the latent channels,
which improves the quality at decoding points between two layers:

```bash
accelerate launch --num_processes 1 --mixed_precision fp16 --dynamo_backend=inductor main.py \
    --exp-cfg cfgs/exp/uvg.yaml --model-cfg cfgs/model/innsvc-m_uvg_encode.yaml --video-name Jockey --lamb 700 \
    --encode-only --resume output/uvg_innsvc-m_uvg/Jockey/lamb700.0
```

**3. Decode** a truncated bitstream:

```bash
accelerate launch --num_processes 1 --mixed_precision fp16 --dynamo_backend=inductor main.py \
    --exp-cfg cfgs/exp/uvg.yaml --model-cfg cfgs/model/innsvc-m_uvg_encode.yaml --video-name Jockey --lamb 700 \
    --output-dir output/decode --bitstream output/uvg_innsvc-m_uvg_encode/Jockey/lamb700.0/bitstream.bits \
    --position 240 --float-metrics
```

`--position p` with `p = 96 (l - 1) + c` keeps the first `l - 1` layers and the first `c` channels of layer `l`. For
example, `240` keeps the first two layers and the first 48 channels of the third. The bitstream is written in chunks of
64 frames, and the truncation applies to every chunk.

To evaluate many decoding points at once, replace `--position` by `--sweep groups` (the 50 channel-group boundaries) or
`--sweep channels` (all 480 points). The results are written to `sweep.csv`.

### Results on UVG

Average over the seven sequences, one bitstream per sequence (negative values mean bitrate savings):

| BD-rate | vs. JSVM 9.19.15 | vs. SHM 12.4 |
|---|---|---|
| PSNR | -31.4% | -14.8% |
| MS-SSIM | -59.4% | -42.4% |

Decoding speed at 1080p (Jockey, 600 frames, including the time to decode the network parameters):

| GPU | Lowest rate | Highest rate |
|---|---|---|
| RTX 3090 | 20.2 FPS | 11.7 FPS |
| GH200 | 55.3 FPS | 30.3 FPS |

## Code structure

```
main.py             training, encoding and decoding
trainer.py          training loop and evaluation
codec.py            codec: quantization, rate, scheduled masking, prefix supervision, bitstream
inr_models/         conditioning field and invertible network
entropy_models/     entropy models and rANS coders
data.py, color.py   YUV videos and conversion to RGB
losses.py           losses and metrics
cfgs/               experiment and model configs
scripts/            coder tests and RGB lookup table
```

## Citation

```bibtex
@article{teng2026innvc,
  title   = {High-Fidelity Video Compression Based on Invertible Neural Transform and Implicit Conditioning},
  author  = {Teng, Siyue and Kwan, Ho Man and Jiang, Yuxuan and Zhang, Fan and Bull, David},
  journal = {arXiv preprint arXiv:2606.13957},
  year    = {2026}
}

@inproceedings{teng2026innsvc,
  title     = {Towards Fine-Grained Scalable Video Compression},
  author    = {Teng, Siyue and Gao, Ge and Zhang, Fan and Bull, David},
  booktitle = {IEEE International Conference on Visual Communications and Image Processing (VCIP)},
  year      = {2026}
}
```

## Acknowledgements

The code is based on [NVRC](https://github.com/hmkx/NVRC) and uses
[CompressAI](https://github.com/InterDigitalInc/CompressAI) and [ryg_rans](https://github.com/rygorous/ryg_rans).

## License

MIT, see [LICENSE](LICENSE).
