# DySegISW-GK2A

Codes and of dataset examples for the article "DySegISW: A temporal deep learning framework for the dynamic segmentation of internal solitary waves from geostationary satellite imagery" by Huang et. al published on journal "ISPRS Journal of Photogrammetry and Remote Sensing".

## Scope

`model/dysegisw.py` is a standalone PyTorch implementation of DySegISW.  It
contains TDAM, ASAM, SegFormer-B2, the fine-structure reconstruction decoder, and DySample.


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


For example, load a matched pair with:

```python
import numpy as np

image = np.load("dataset/images/sulu.npy")
mask = np.load("dataset/masks/sulu.npy")
```

## Citation

Please cite the DySegISW when using this code or the
example data.

Huang, L., Han, H., Yang, J., & Chai, Y. (2027). DySegISW: A temporal deep learning framework for the dynamic segmentation of internal solitary waves from geostationary satellite imagery. ISPRS Journal of Photogrammetry and Remote Sensing, 243, 427–447. https://doi.org/10.1016/j.isprsjprs.2026.11.014
