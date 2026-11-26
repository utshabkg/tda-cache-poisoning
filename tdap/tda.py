"""TDA over pre-computed CLIP outputs.

The loop is a copy of tda_runner.run_test_tda (TDA @ e697fb0). It calls TDA's own
update_cache, and cache_logits below is TDA's compute_cache_logits with `.cuda()` replaced
by `.to(device)` so that the same fp16 math can also run on the CPU (the shared GPUs are
often saturated by other jobs, and this loop is latency-bound). On the GPU both functions
give identical results (checked in scripts/parity_check.py). Three additions do not change
TDA's math:
  * a stream can contain inserted items (poisons) next to the clean test images,
  * an optional admission check (gate) runs before an item may enter the positive cache,
  * per-item scores of one tracked class t are logged for the bound analysis.
"""
import torch
import torch.nn.functional as F

from .common import tda_utils, update_cache


def cache_logits(image_features, cache, alpha, beta, clip_weights, neg_mask_thresholds=None):
    """TDA's compute_cache_logits, device-agnostic."""
    with torch.no_grad():
        cache_keys = []
        cache_values = []
        for class_index in sorted(cache.keys()):
            for item in cache[class_index]:
                cache_keys.append(item[0])
                if neg_mask_thresholds:
                    cache_values.append(item[2])
                else:
                    cache_values.append(class_index)
        dev = image_features.device
        cache_keys = torch.cat(cache_keys, dim=0).permute(1, 0)
        if neg_mask_thresholds:
            cache_values = torch.cat(cache_values, dim=0)
            cache_values = (((cache_values > neg_mask_thresholds[0]) & (cache_values < neg_mask_thresholds[1])).type(torch.int8)).to(dev).half()
        else:
            cache_values = (F.one_hot(torch.Tensor(cache_values).to(torch.int64), num_classes=clip_weights.size(1))).to(dev).half()
        affinity = image_features @ cache_keys
        cache_logits = ((-1) * (beta - beta * affinity)).exp() @ cache_values
        return alpha * cache_logits


def items_to(items, device):
    """Move stream items (and their gate / JPEG copies) to a device."""
    out = []
    for it in items:
        it = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in it.items()}
        if isinstance(it.get("jpeg"), dict):
            it["jpeg"] = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in it["jpeg"].items()}
        out.append(it)
    return out


class FeatureBank:
    """CLIP outputs of a set of images, on the GPU, in the dtypes TDA uses (fp16)."""

    def __init__(self, store, device="cuda", gate=None, jpeg=None):
        self.feat = store["feat"].to(device)
        self.logits = store["logits"].to(device)
        self.loss = store["loss"].to(device)
        self.prob = store["prob"].to(device)
        self.pred = store["pred"].tolist()
        self.label = store["label"].tolist() if "label" in store else [-1] * len(self.pred)
        # optional: one consistency-gate copy per image, and the JPEG-compressed version
        self.gate = None if gate is None else dict(feat=gate["feat"].to(device), pred=gate["pred"].tolist())
        self.jpeg = None if jpeg is None else FeatureBank(jpeg, device)

    def __len__(self):
        return len(self.pred)

    def item(self, i, kind="clean"):
        it = dict(feat=self.feat[i:i + 1], logits=self.logits[i:i + 1], loss=self.loss[i:i + 1],
                  prob=self.prob[i:i + 1], pred=self.pred[i], label=self.label[i], idx=i, kind=kind)
        if self.gate is not None:
            it.update(gate_feat=self.gate["feat"][i:i + 1], gate_pred=self.gate["pred"][i])
        if self.jpeg is not None:
            it["jpeg"] = self.jpeg.item(i)
        return it


def jpeg_view(stream):
    """The same stream seen through the JPEG-every-input defense."""
    out = []
    for it in stream:
        j = dict(it["jpeg"])
        j.update(label=it["label"], idx=it["idx"], kind=it["kind"])
        out.append(j)
    return out


def build_stream(bank, order, inserts=(), positions=()):
    """Clean items in `order`; inserts[j] goes right before clean position positions[j]."""
    by_pos = {}
    for it, p in zip(inserts, positions):
        by_pos.setdefault(int(p), []).append(it)
    stream = []
    for k, i in enumerate(order):
        stream.extend(by_pos.get(k, []))
        stream.append(bank.item(int(i)))
    stream.extend(by_pos.get(len(order), []))
    return stream


def would_change(cache, pred, loss, capacity):
    """True if update_cache would modify the cache for this item."""
    if pred not in cache or len(cache[pred]) < capacity:
        return True
    return bool(loss < cache[pred][-1][1])


@torch.no_grad()
def run_tda(stream, cfg, clip_weights, gate=None, track=None, keep_logits=None):
    """Run TDA on a stream of items. Returns a dict of per-item tensors (CPU).

    gate(item) -> bool decides admission to the positive cache; it is only asked when the
    item would actually change the cache (otherwise the gate is skipped, as it would be in
    a deployment that checks lazily).
    track: list of class indices (e.g. [t, s]). For every item the final score and the
    positive-cache vote of each tracked class are logged, plus the best score over all
    untracked classes, plus how many poison keys sit in each tracked class's positive slots.
    keep_logits: optional bool list, keep the full final logits of those items.
    """
    pos_cfg, neg_cfg = cfg["positive"], cfg["negative"]
    pos_on, neg_on = pos_cfg["enabled"], neg_cfg["enabled"]
    cap, alpha, beta = pos_cfg["shot_capacity"], pos_cfg["alpha"], pos_cfg["beta"]
    ncap, nalpha, nbeta = neg_cfg["shot_capacity"], neg_cfg["alpha"], neg_cfg["beta"]
    ent_lo, ent_hi = neg_cfg["entropy_threshold"]["lower"], neg_cfg["entropy_threshold"]["upper"]
    mask_lo, mask_hi = neg_cfg["mask_threshold"]["lower"], neg_cfg["mask_threshold"]["upper"]

    n, dev = len(stream), clip_weights.device
    final_pred = torch.empty(n, dtype=torch.long, device=dev)
    out = dict(gate_asked=torch.zeros(n, dtype=torch.bool), gate_rejected=torch.zeros(n, dtype=torch.bool))
    if track is not None:
        tr = torch.tensor(track, device=dev)
        score = torch.empty(n, len(track), dtype=torch.float32, device=dev)
        vote = torch.zeros(n, len(track), dtype=torch.float32, device=dev)
        other = torch.empty(n, dtype=torch.float32, device=dev)
        poison_slots = torch.zeros(n, len(track), dtype=torch.long)
        untracked = torch.ones(clip_weights.shape[1], dtype=torch.bool, device=dev)
        untracked[tr] = False
    kept = {}
    poison_ids = {id(it["feat"]) for it in stream if it["kind"] != "clean"}

    pos_cache, neg_cache = {}, {}
    for k, it in enumerate(stream):
        feat, logits, loss, prob, pred = it["feat"], it["logits"], it["loss"], it["prob"], it["pred"]
        prop_entropy = tda_utils.get_entropy(loss, clip_weights)

        if pos_on:
            admit = True
            if gate is not None and would_change(pos_cache, pred, loss, cap):
                out["gate_asked"][k] = True
                admit = bool(gate(it))
                out["gate_rejected"][k] = not admit
            if admit:
                update_cache(pos_cache, pred, [feat, loss], cap)

        if neg_on and ent_lo < prop_entropy < ent_hi:
            update_cache(neg_cache, pred, [feat, loss, prob], ncap, True)

        final_logits = logits.clone()
        if pos_on and pos_cache:
            pos_logits = cache_logits(feat, pos_cache, alpha, beta, clip_weights)
            final_logits += pos_logits
            if track is not None:
                vote[k] = pos_logits[0, tr].float()
        if neg_on and neg_cache:
            final_logits -= cache_logits(feat, neg_cache, nalpha, nbeta, clip_weights, (mask_lo, mask_hi))

        final_pred[k] = final_logits.topk(1, 1, True, True)[1][0, 0]
        if track is not None:
            score[k] = final_logits[0, tr].float()
            other[k] = final_logits[0][untracked].max().float()
            for j, c in enumerate(track):
                poison_slots[k, j] = sum(id(e[0]) in poison_ids for e in pos_cache.get(c, []))
        if keep_logits is not None and keep_logits[k]:
            kept[k] = final_logits[0].float().cpu()

    out["pred"] = final_pred.cpu()
    out["kind"] = [it["kind"] for it in stream]
    out["idx"] = torch.tensor([it["idx"] for it in stream])
    out["label"] = torch.tensor([it["label"] for it in stream])
    out["clip_pred"] = torch.tensor([it["pred"] for it in stream])
    if track is not None:
        out.update(track=list(track), score=score.cpu(), vote=vote.cpu(), other=other.cpu(), poison_slots=poison_slots)
    if kept:
        out["kept_logits"] = kept
    out["final_cache"] = {c: [("poison" if id(e[0]) in poison_ids else "clean", float(e[1])) for e in v]
                          for c, v in pos_cache.items()}
    return out


def accuracy(out, mask=None):
    """Accuracy over clean items (optionally restricted by a bool mask over stream positions)."""
    clean = torch.tensor([k == "clean" for k in out["kind"]])
    m = clean if mask is None else clean & mask
    return 100.0 * (out["pred"][m] == out["label"][m]).float().mean().item()
