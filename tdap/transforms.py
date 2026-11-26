"""Image-space transforms on 224x224 tensors in [0, 1].

Used by the consistency gate (one random copy per admission check), by the JPEG-all
baseline, and by the adaptive attack (expectation over transformation). JPEG is not
differentiable, so in the attack it passes gradients straight through (BPDA).
"""
import io
import math

import numpy as np
import torch
import torchvision.transforms.v2.functional as TF
from PIL import Image

from .common import CLIP_MEAN, CLIP_STD

JPEG_QUALITY = 75
CROP_SCALE = (0.85, 1.0)      # "small" random resized crop
CROP_RATIO = (0.9, 1.1)
BLUR_KERNEL = 5
BLUR_SIGMA = (0.4, 0.9)       # "light" Gaussian blur


def normalize(x):
    """[B,3,H,W] in [0,1] -> CLIP-normalized."""
    mean = torch.tensor(CLIP_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - mean) / std


def to_uint8(x):
    return (x.detach().clamp(0, 1) * 255).round().to(torch.uint8)


def jpeg(x, quality=JPEG_QUALITY):
    """JPEG round trip with PIL (libjpeg, 4:2:0), per image. Not differentiable."""
    out = []
    for img in to_uint8(x).cpu():
        buf = io.BytesIO()
        Image.fromarray(img.permute(1, 2, 0).numpy()).save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        arr = torch.from_numpy(np.array(Image.open(buf).convert("RGB")))
        out.append(arr.permute(2, 0, 1))
    return torch.stack(out).to(x.device, x.dtype) / 255.0


def jpeg_bpda(x, quality=JPEG_QUALITY):
    """JPEG forward, identity backward."""
    return x + (jpeg(x, quality) - x).detach()


def sample_gate_params(gen, size=224):
    """Random parameters of one gate copy: crop box and blur sigma."""
    area = size * size
    for _ in range(10):
        s = CROP_SCALE[0] + (CROP_SCALE[1] - CROP_SCALE[0]) * torch.rand(1, generator=gen).item()
        logr = math.log(CROP_RATIO[0]) + (math.log(CROP_RATIO[1]) - math.log(CROP_RATIO[0])) * torch.rand(1, generator=gen).item()
        r = math.exp(logr)
        w = int(round(math.sqrt(s * area * r)))
        h = int(round(math.sqrt(s * area / r)))
        if 0 < w <= size and 0 < h <= size:
            top = int(torch.randint(0, size - h + 1, (1,), generator=gen).item())
            left = int(torch.randint(0, size - w + 1, (1,), generator=gen).item())
            break
    else:
        top, left, h, w = 0, 0, size, size
    sigma = BLUR_SIGMA[0] + (BLUR_SIGMA[1] - BLUR_SIGMA[0]) * torch.rand(1, generator=gen).item()
    return dict(top=top, left=left, h=h, w=w, sigma=sigma)


def gate_copy(x, params, differentiable=False):
    """JPEG q75 -> small random resized crop -> light blur. x: [B,3,224,224] in [0,1]."""
    size = x.shape[-1]
    x = jpeg_bpda(x) if differentiable else jpeg(x)
    x = TF.resized_crop(x, params["top"], params["left"], params["h"], params["w"], [size, size],
                        interpolation=TF.InterpolationMode.BILINEAR, antialias=True)
    s = params["sigma"]
    x = TF.gaussian_blur(x, kernel_size=[BLUR_KERNEL, BLUR_KERNEL], sigma=[s, s])
    return x.clamp(0, 1)


def random_view(x, gen, scale=(0.25, 1.0)):
    """Random resized crop and horizontal flip, like the pre-augmentation of TDA's AugMix views."""
    size = x.shape[-1]
    area = size * size
    s = scale[0] + (scale[1] - scale[0]) * torch.rand(1, generator=gen).item()
    logr = math.log(3 / 4) + (math.log(4 / 3) - math.log(3 / 4)) * torch.rand(1, generator=gen).item()
    r = math.exp(logr)
    w = min(size, int(round(math.sqrt(s * area * r))))
    h = min(size, int(round(math.sqrt(s * area / r))))
    top = int(torch.randint(0, size - h + 1, (1,), generator=gen).item())
    left = int(torch.randint(0, size - w + 1, (1,), generator=gen).item())
    v = TF.resized_crop(x, top, left, h, w, [size, size], interpolation=TF.InterpolationMode.BILINEAR, antialias=True)
    if torch.rand(1, generator=gen).item() < 0.5:
        v = v.flip(-1)
    return v


def gate_generator(seed):
    g = torch.Generator()
    g.manual_seed(int(seed))
    return g
