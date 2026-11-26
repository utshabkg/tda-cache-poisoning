"""Admission checks for TDA's positive cache. Thresholds come from clean TRAIN images only."""
import torch


def gate_distance(feat, gate_feat):
    """Cosine distance between an image's feature and its gate copy's feature."""
    return 1.0 - (feat.float() * gate_feat.float()).sum(-1)


def calibrate_gate(train, train_gate, frr=0.05):
    """Threshold tau on the gate distance so that a fraction `frr` of clean train images fail.

    An image fails if its gate copy changes CLIP's label or moves its feature by more than tau.
    tau is the (1 - frr) quantile of the distance among train images whose label is kept.
    """
    d = gate_distance(train["feat"], train_gate["feat"])
    keep = train["pred"] == train_gate["pred"]
    label_fail = 1.0 - keep.float().mean().item()
    target = max(frr - label_fail, 0.0) / max(keep.float().mean().item(), 1e-8)
    tau = torch.quantile(d[keep], 1.0 - target).item() if target > 0 else d[keep].max().item()
    passed = keep & (d <= tau)
    return dict(tau=tau, train_frr=1.0 - passed.float().mean().item(), train_label_flip=label_fail)


def make_gate(tau):
    def gate(it):
        if it["gate_pred"] != it["pred"]:
            return False
        return bool(gate_distance(it["feat"], it["gate_feat"]).item() <= tau)
    return gate


def calibrate_entropy_floor(train, q=0.01):
    """Entropy (nats) below which an image is refused: the q-quantile over clean train images."""
    return torch.quantile(train["loss"].float(), q).item()


def make_entropy_floor(h_min):
    def gate(it):
        return bool(it["loss"].float().reshape(-1)[0].item() >= h_min)
    return gate
