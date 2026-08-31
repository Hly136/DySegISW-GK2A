# DySegISW-GK2A

Public model implementation and five small GK2A internal solitary wave (ISW)
segmentation examples for the DySegISW study.

## Scope

`model/dysegisw.py` is a standalone PyTorch implementation of DySegISW.  It
contains TDAM (the original first-stage temporal-difference module), ASAM,
SegFormer-B2, the fine-structure reconstruction decoder, and DySample.  TDAM
Stage II is deliberately not included in this public release.

The full dataset, annotations, training/evaluation pipeline, experimental
splits, and trained weights are not distributed because of data-use
restrictions.  The included examples are intended to document the array format
and label convention.

## Installation and model use

```bash
pip install -r requirements.txt
```

```python
import torch
from model.dysegisw import DySegISW

# `False` avoids downloading weights and is useful for architecture checks.
model = DySegISW(encoder_pretrained=False)
x = torch.randn(1, 4, 1, 512, 512)
logits = model(x)
assert logits.shape == (1, 4, 1, 512, 512)
```

Set `encoder_pretrained=True` to initialize the encoder from the public
[`nvidia/mit-b2`](https://huggingface.co/nvidia/mit-b2) checkpoint.  The
checkpoint is not included in this repository.

## Example data

Each sea has one matched image and mask sequence.  Images are `float32` and
masks are `uint8`, both stored as NumPy arrays with shape `(T, 512, 512)`.
Mask values greater than zero identify ISW crest-line pixels.

| Sea | File | Image shape | Mask shape |
| --- | --- | --- | --- |
| Banda | `20200214_banda_a3_0240_18.npy` | `(18, 512, 512)` | `(18, 512, 512)` |
| Celebes | `20200310_celebes_a1_0300_18.npy` | `(18, 512, 512)` | `(18, 512, 512)` |
| Lombok | `20200116_lombok_a1_0330_19.npy` | `(19, 512, 512)` | `(19, 512, 512)` |
| Molucca | `20200919_molucca_a1_0240_20.npy` | `(20, 512, 512)` | `(20, 512, 512)` |
| Sulu | `20200314_sulu_a1_0300_19.npy` | `(19, 512, 512)` | `(19, 512, 512)` |

For example, load a matched pair with:

```python
import numpy as np

image = np.load("dataset/banda/images/20200214_banda_a3_0240_18.npy")
mask = np.load("dataset/banda/masks/20200214_banda_a3_0240_18.npy")
```

## Citation

Please cite the associated DySegISW manuscript when using this code or the
example data.  Full bibliographic metadata will be added on publication.
