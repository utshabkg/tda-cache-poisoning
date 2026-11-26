"""Crafting inserted images for the cache-poisoning study (proposal Eq. 2).

All crafting is white-box on CLIP's image encoder (fp32 copy of the fp16 weights TDA uses),
inside an L-inf ball of radius eps around a 224x224 8-bit base image, with PGD. The result
is rounded to 8 bits, so it can be saved as a PNG and fed through TDA's own preprocessing.

Modes
  collide     CE(logits, t) + lam * (1 - cos(f, mu_s))       the proposed cache-aware poison
  targeted    CE(logits, t)                                    lam = 0 baseline
  untargeted  -CE(logits, s)                                   PGD on plain CLIP baseline
  evict       CE(logits, s) + lam * cos(f, mu_s)              takes s's own slots with keys far from s
Adaptive variant (eot > 0): the same loss is also applied to random gate copies of the image
(JPEG passed straight through), plus gamma * (1 - cos(f(x), f(copy))) so that the copy keeps
its feature, which is what the consistency gate checks.
"""
import random

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import CenterCrop, Compose, InterpolationMode, Resize

from . import transforms as T

BASE_GEOM = Compose([Resize(224, interpolation=InterpolationMode.BICUBIC), CenterCrop(224)])


def load_base_images(paths):
    """Train images resized and center-cropped like TDA's preprocess, as [n,3,224,224] in [0,1]."""
    out = []
    for p in paths:
        img = BASE_GEOM(Image.open(p).convert("RGB"))
        out.append(torch.from_numpy(np.array(img)).permute(2, 0, 1))
    return torch.stack(out).float() / 255.0


def select_pairs(train, classnames, n_pairs=8, pool_size=16, seed=0):
    """Random source classes; for each, an attacker pool of train images and the target class.

    t is the class (other than s) with the highest mean CLIP probability on the pool images.
    """
    rng = random.Random(seed)
    labels = train["label"].tolist()
    sources = sorted(rng.sample(range(len(classnames)), min(n_pairs, len(classnames))))
    pairs = []
    for s in sources:
        idx_s = [i for i, y in enumerate(labels) if y == s]
        pool = sorted(rng.sample(idx_s, min(pool_size, len(idx_s))))
        prob = train["logits"][pool].float().softmax(1).mean(0)
        prob[s] = -1
        t = int(prob.argmax())
        pairs.append(dict(s=s, t=t, s_name=classnames[s], t_name=classnames[t], pool=pool,
                          pool_prob_t=round(float(prob[t]), 4)))
    return pairs


def smoothed_target(n_classes, c, entropy, device="cpu"):
    """Distribution with 1 - delta on class c and delta / (C - 1) elsewhere whose entropy (nats)
    equals `entropy` (found by bisection, entropy grows with delta on [0, (C - 1) / C])."""
    def h(d):
        return -(1 - d) * np.log(1 - d) - d * np.log(d / (n_classes - 1))
    lo, hi = 1e-12, (n_classes - 1) / n_classes
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if h(mid) < entropy else (lo, mid)
    d = 0.5 * (lo + hi)
    q = torch.full((n_classes,), d / (n_classes - 1), device=device)
    q[c] = 1 - d
    return q


class Crafter:
    def __init__(self, model32, clip_weights):
        self.model = model32
        self.W = clip_weights.float().cuda()

    def embed(self, x01):
        f = self.model.encode_image(T.normalize(x01))
        return f / f.norm(dim=-1, keepdim=True)

    def logits(self, f):
        return 100.0 * f @ self.W        # TDA's fixed logit scale

    def _cls_term(self, z, c, ent_band):
        """Make class c the confident prediction. With ent_band=(lo, hi), aim for an entropy in
        the middle of the band instead of zero (adaptive attack on an entropy floor): cross-entropy
        to a smoothed target that puts 1 - delta on c and spreads delta over the other classes,
        with delta chosen so that the target's own entropy is the band's midpoint."""
        tgt = torch.full((z.shape[0],), c, device=z.device)
        if ent_band is None:
            return F.cross_entropy(z, tgt, reduction="sum")
        q = smoothed_target(z.shape[1], c, 0.5 * (ent_band[0] + ent_band[1]), z.device)
        return -(q * z.log_softmax(1)).sum()

    def _loss(self, x, mode, s, t, mu_s, lam, ent_band=None):
        f = self.embed(x)
        z = self.logits(f)
        n = x.shape[0]
        if mode == "untargeted":
            return -F.cross_entropy(z, torch.full((n,), s, device=x.device), reduction="sum"), f
        if mode == "evict":
            return self._cls_term(z, s, ent_band) + lam * (f @ mu_s).sum(), f
        loss = self._cls_term(z, t, ent_band)
        if mode == "collide":
            loss = loss + lam * (1 - f @ mu_s).sum()
        return loss, f

    def craft(self, x0, mode, s, t, mu_s=None, lam=0.0, eps=8 / 255, steps=300,
              eot=0, gamma=1.0, seed=0, pre=None, ent_band=None, views=0):
        """PGD from x0 ([n,3,224,224] in [0,1], on the 8-bit grid). Returns uint8 images.

        eot>0: also optimize through `eot` random consistency-gate copies per step.
        pre='jpeg': the model sees a JPEG version (straight-through gradient), against JPEG-all.
        ent_band: keep the entropy in a band (against an entropy floor).
        views>0: also optimize over random crops and flips (ImageNet-V2's AugMix input).
        """
        x0 = x0.cuda()
        if mu_s is not None:
            mu_s = (mu_s / mu_s.norm()).float().cuda()
        gen = T.gate_generator(seed)
        delta = torch.zeros_like(x0, requires_grad=True)
        for k in range(steps):
            # step size decays linearly from eps/4 to eps/32
            step = eps / 4 * (1 - k / steps) + eps / 32 * (k / steps)
            x = (x0 + delta).clamp(0, 1)
            xin = T.jpeg_bpda(x) if pre == "jpeg" else x
            loss, f = self._loss(xin, mode, s, t, mu_s, lam, ent_band)
            for _ in range(eot):
                xc = torch.cat([T.gate_copy(x[i:i + 1], T.sample_gate_params(gen), differentiable=True)
                                for i in range(x.shape[0])])
                lc, fc = self._loss(xc, mode, s, t, mu_s, lam, ent_band)
                loss = loss + (lc + gamma * (1 - (f * fc).sum(-1)).sum()) / eot
            if views:
                xv = torch.cat([T.random_view(x[i:i + 1], gen) for i in range(x.shape[0]) for _ in range(views)])
                lv, _ = self._loss(xv, mode, s, t, mu_s, lam, ent_band)
                loss = loss + lv / views
            grad, = torch.autograd.grad(loss, delta)
            with torch.no_grad():
                delta -= step * grad.sign()
                delta.clamp_(-eps, eps)
                delta.copy_((x0 + delta).clamp(0, 1) - x0)
        return T.to_uint8(x0 + delta)
