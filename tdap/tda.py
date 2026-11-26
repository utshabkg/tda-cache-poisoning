"""TDA over pre-computed CLIP outputs.

The loop is a copy of tda_runner.run_test_tda (TDA @ e697fb0) and calls TDA's own
update_cache / compute_cache_logits, with three additions that do not change its math:
  * a stream can contain inserted items (poisons) next to the clean test images,
  * an optional admission check (gate) runs before an item may enter the positive cache,
  * per-item scores of one tracked class t are logged for the bound analysis.
"""
import torch

from .common import compute_cache_logits, tda_utils, update_cache


class FeatureBank:
    """CLIP outputs of a set of images, on the GPU, in the dtypes TDA uses (fp16)."""

    def __init__(self, store, device="cuda"):
        self.feat = store["feat"].to(device)
        self.logits = store["logits"].to(device)
        self.loss = store["loss"].to(device)
        self.prob = store["prob"].to(device)
        self.pred = store["pred"].tolist()
        self.label = store["label"].tolist() if "label" in store else [-1] * len(self.pred)

    def __len__(self):
        return len(self.pred)

    def item(self, i, kind="clean", **extra):
        return dict(feat=self.feat[i:i + 1], logits=self.logits[i:i + 1], loss=self.loss[i:i + 1],
                    prob=self.prob[i:i + 1], pred=self.pred[i], label=self.label[i], idx=i, kind=kind, **extra)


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
def run_tda(stream, cfg, clip_weights, gate=None, track_class=None, keep_logits=None):
    """Run TDA on a stream of items. Returns a dict of per-item tensors (CPU).

    gate(item) -> bool decides admission to the positive cache; it is only asked when the
    item would actually change the cache (otherwise the gate is skipped, as it would be in
    a deployment that checks lazily).
    track_class: class index t whose final score, best other score and positive-cache vote
    are logged for every item, plus how many poison keys sit in t's positive slots.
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
    if track_class is not None:
        t = track_class
        score_t = torch.empty(n, dtype=torch.float32, device=dev)
        other_t = torch.empty(n, dtype=torch.float32, device=dev)
        vote_t = torch.zeros(n, dtype=torch.float32, device=dev)
        poison_slots_t = torch.zeros(n, dtype=torch.long)
        not_t = torch.ones(clip_weights.shape[1], dtype=torch.bool, device=dev)
        not_t[t] = False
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
            pos_logits = compute_cache_logits(feat, pos_cache, alpha, beta, clip_weights)
            final_logits += pos_logits
            if track_class is not None:
                vote_t[k] = pos_logits[0, t].float()
        if neg_on and neg_cache:
            final_logits -= compute_cache_logits(feat, neg_cache, nalpha, nbeta, clip_weights, (mask_lo, mask_hi))

        final_pred[k] = final_logits.topk(1, 1, True, True)[1][0, 0]
        if track_class is not None:
            score_t[k] = final_logits[0, t].float()
            other_t[k] = final_logits[0][not_t].max().float()
            poison_slots_t[k] = sum(id(e[0]) in poison_ids for e in pos_cache.get(t, []))
        if keep_logits is not None and keep_logits[k]:
            kept[k] = final_logits[0].float().cpu()

    out["pred"] = final_pred.cpu()
    out["kind"] = [it["kind"] for it in stream]
    out["idx"] = torch.tensor([it["idx"] for it in stream])
    out["label"] = torch.tensor([it["label"] for it in stream])
    out["clip_pred"] = torch.tensor([it["pred"] for it in stream])
    if track_class is not None:
        out.update(score_t=score_t.cpu(), other_t=other_t.cpu(), vote_t=vote_t.cpu(), poison_slots_t=poison_slots_t)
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
