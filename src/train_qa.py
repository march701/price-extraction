"""Train extractive QA with buyer-only spans on the shared internal split."""
import argparse
from bisect import bisect_right
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

from .splits import dialogue_key, grouped_split
from .metrics import NONE
from .rank_evaluation import report, select_threshold

MAX_LENGTH = 256
STRIDE = 96
MAX_ANSWER = 24
BATCH = 32
MATMUL_PRECISION = "high"
DEFAULT_MODEL = "ai-forever/ruRoberta-large"


@dataclass
class Window:
    row: int
    ids: list
    offsets: list
    owners: list
    label: tuple
    alternatives: tuple = ()


def render(messages):
    parts, buyers = [], []
    length = 0
    for msg in messages:
        prefix = "Продавец: " if msg["side"] else "Покупатель: "
        start = length + len(prefix)
        length = start + len(msg["text"])
        if not msg["side"] and msg["text"]:
            buyers.append((start, length))
        parts.extend((prefix, msg["text"], "\n"))
        length += 1
    return "".join(parts), buyers


def make_window(row, ids, offsets, buyer_ranges, target, text, all_answers=False):
    starts = [start for start, _ in buyer_ranges]
    owners = []
    start_tokens, end_tokens = {}, {}
    for i, (start, end) in enumerate(offsets):
        owner = bisect_right(starts, start) - 1
        if owner < 0 or end <= start or end > buyer_ranges[owner][1]:
            owners.append(-1)
            continue
        owners.append(owner)
        start_tokens.setdefault(start, i)
        end_tokens[end] = i

    answers = []
    if target != NONE:
        for left, right in buyer_ranges:
            pos = text.find(target, left, right)
            while pos >= 0:
                first = start_tokens.get(pos, -1)
                last = end_tokens.get(pos + len(target), -1)
                if 0 <= first <= last and last - first < MAX_ANSWER:
                    if not all_answers:
                        return Window(row, ids, offsets, owners, (first, last))
                    answers.append((first, last))
                pos = text.find(target, pos + 1, right)
    pairs = tuple(dict.fromkeys(answers)) or ((0, 0),)
    return Window(row, ids, offsets, owners, pairs[0], pairs if all_answers else ())


def trim_token_offsets(offsets, text):
    trimmed = []
    for start, end in offsets:
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        trimmed.append((start, end))
    return trimmed


def prepare(rows, tokenizer, training=False, all_answers=False):
    rendered = [render(row["messages"]) for row in rows]
    windows = []
    for left in range(0, len(rows), 128):
        block = rendered[left:left + 128]
        tokens = tokenizer(
            [text for text, _ in block], truncation=True, max_length=MAX_LENGTH,
            stride=STRIDE, return_overflowing_tokens=True, return_offsets_mapping=True,
            return_attention_mask=False, return_token_type_ids=False,
        )
        for sample, ids, offsets in zip(
            tokens["overflow_to_sample_mapping"], tokens["input_ids"], tokens["offset_mapping"]
        ):
            row = left + sample
            text, buyers = block[sample]
            if type(tokenizer).__name__ == "DebertaV2TokenizerFast":
                offsets = trim_token_offsets(offsets, text)
            windows.append(make_window(row, ids, offsets, buyers, rows[row]["target"], text, all_answers))
    covered = {w.row for w in windows if w.label != (0, 0)}
    if training:
        windows = [w for w in windows if rows[w.row]["target"] == NONE or w.row in covered]
    positive = sum(row["target"] != NONE for row in rows)
    return windows, [text for text, _ in rendered], len(covered), positive


def batches(windows, pad_id, rng=None):
    ordered = list(windows)
    if rng is not None:
        rng.shuffle(ordered)
    for left in range(0, len(ordered), BATCH * 12):
        block = sorted(ordered[left:left + BATCH * 12], key=lambda w: len(w.ids))
        chunks = [block[i:i + BATCH] for i in range(0, len(block), BATCH)]
        if rng is not None:
            rng.shuffle(chunks)
        for chunk in chunks:
            length = (max(len(w.ids) for w in chunk) + 7) // 8 * 8
            pads = [length - len(w.ids) for w in chunk]
            ids = torch.tensor([w.ids + [pad_id] * p for w, p in zip(chunk, pads)], device="cuda")
            mask = torch.arange(length, device="cuda")[None, :] < torch.tensor(
                [len(w.ids) for w in chunk], device="cuda",
            )[:, None]
            yield chunk, ids, mask


def weighted_span_loss(output, labels, weights, normalizer):
    starts = F.cross_entropy(output.start_logits.float(), labels[:, 0], reduction="none")
    ends = F.cross_entropy(output.end_logits.float(), labels[:, 1], reduction="none")
    return ((starts + ends) * weights).mean() / (2 * normalizer)


def marginal_span_loss(output, starts, ends, valid, weights, normalizer):
    start_logp = F.log_softmax(output.start_logits.float(), dim=-1).gather(1, starts)
    end_logp = F.log_softmax(output.end_logits.float(), dim=-1).gather(1, ends)
    logp = (start_logp + end_logp).masked_fill(~valid, -torch.inf)
    return -(logp.logsumexp(dim=-1) * weights).mean() / (2 * normalizer)


def fit_epoch(model, windows, tokenizer, optimizer, scheduler, rng, row_weights=None):
    normalizer = (
        sum(row_weights[window.row] for window in windows) / len(windows)
        if row_weights is not None else 1.0
    )
    model.train()
    losses = []
    for chunk, ids, mask in batches(windows, tokenizer.pad_token_id, rng):
        optimizer.zero_grad(set_to_none=True)
        labels = torch.tensor([w.label for w in chunk], device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if chunk[0].alternatives:
                output = model(input_ids=ids, attention_mask=mask)
                width = max(len(w.alternatives) for w in chunk)
                pairs = torch.tensor(
                    [list(w.alternatives) + [(0, 0)] * (width-len(w.alternatives)) for w in chunk],
                    device=ids.device,
                )
                valid = torch.arange(width, device=ids.device)[None, :] < torch.tensor(
                    [len(w.alternatives) for w in chunk], device=ids.device,
                )[:, None]
                weights = output.start_logits.new_tensor(
                    [row_weights[w.row] if row_weights else 1.0 for w in chunk], dtype=torch.float32
                )
                loss = marginal_span_loss(output, pairs[:, :, 0], pairs[:, :, 1], valid, weights, normalizer)
            elif row_weights is None:
                loss = model(
                    input_ids=ids, attention_mask=mask,
                    start_positions=labels[:, 0], end_positions=labels[:, 1],
                ).loss
            else:
                output = model(input_ids=ids, attention_mask=mask)
                weights = labels.new_tensor([row_weights[w.row] for w in chunk], dtype=torch.float32)
                loss = weighted_span_loss(output, labels, weights, normalizer)
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        losses.append(loss.detach())
    return torch.stack(losses).mean().item()


@torch.inference_mode()
def infer(model, windows, texts, tokenizer):
    model.eval()
    best = [(-math.inf, NONE)] * len(texts)
    for chunk, ids, mask in batches(windows, tokenizer.pad_token_id):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = model(input_ids=ids, attention_mask=mask)
        begin, end = output.start_logits.float(), output.end_logits.float()
        length = ids.shape[1]
        first = torch.arange(length, device="cuda")[:, None]
        last = first + torch.arange(MAX_ANSWER, device="cuda")[None, :]
        tails = last.clamp(max=length - 1)
        owners = torch.tensor(
            [w.owners + [-1] * (length - len(w.owners)) for w in chunk], device="cuda"
        )
        valid = (last < length) & (owners[:, :, None] >= 0) & (
            owners[:, :, None] == owners[:, tails]
        )
        scores = begin[:, :, None] + end[:, tails]
        scores = scores.masked_fill(~valid, -torch.inf)
        values, indexes = scores.flatten(1).max(dim=1)
        values -= begin[:, 0] + end[:, 0]
        for window, margin, index in zip(chunk, values.tolist(), indexes.tolist()):
            if margin <= best[window.row][0]:
                continue
            start_token, width = divmod(index, MAX_ANSWER)
            left = window.offsets[start_token][0]
            right = window.offsets[start_token + width][1]
            price = texts[window.row][left:right].strip().rstrip("?").rstrip()
            if price:
                best[window.row] = (margin, price)
    return best


def read_splits(path):
    csv.field_size_limit(10**8)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["messages"] = json.loads(row.pop("payload"))
    development, holdout = grouped_split(rows, seed=42)
    fit, calibration = grouped_split(development, seed=43)
    for key in (lambda r: r["chat_id"], dialogue_key):
        seen = set()
        for split in (fit, calibration, holdout):
            keys = {key(row) for row in split}
            if seen & keys:
                raise RuntimeError("Overlap between internal splits")
            seen.update(keys)
    return fit, calibration, holdout


def run(args):
    started = time.monotonic()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with BF16 is required for this configuration")
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision(MATMUL_PRECISION)
    rng = random.Random(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, local_files_only=True)
    model = AutoModelForQuestionAnswering.from_pretrained(
        args.model, revision=args.revision, local_files_only=True,
    ).to("cuda")
    revision = model.config._commit_hash or args.revision
    print(f"gpu={torch.cuda.get_device_name()} revision={revision}", flush=True)
    fit, calibration, holdout = read_splits(args.train)
    if args.smoke:
        fit, calibration = rng.sample(fit, 96), rng.sample(calibration, 48)
    train_windows, _, fit_covered, fit_positive = prepare(fit, tokenizer, training=True, all_answers=args.all_answers)
    cal_windows, cal_text, cal_covered, cal_positive = prepare(calibration, tokenizer)
    print(
        f"fit={len(fit)} calibration={len(calibration)} fit_windows={len(train_windows)} "
        f"fit_aligned={fit_covered}/{fit_positive} calibration_aligned={cal_covered}/{cal_positive}",
        flush=True,
    )
    if args.all_answers:
        print(f'multiple_gold_windows={sum(len(w.alternatives) > 1 for w in train_windows)}', flush=True)
    if not fit_covered or not cal_covered:
        raise RuntimeError("No aligned positive labels")
    row_weights = None
    if args.services_weight != 1:
        row_weights = [args.services_weight if row["vertical"] == "Services" else 1.0 for row in fit]
        print(
            f"services_weight={args.services_weight} services_fit_rows={sum(w > 1 for w in row_weights)} "
            f"services_fit_windows={sum(row_weights[w.row] > 1 for w in train_windows)}",
            flush=True,
        )
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, fused=True)
    epochs = 1 if args.smoke else args.epochs
    steps = epochs * math.ceil(len(train_windows) / BATCH)
    warmup = max(1, steps // 10)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min((step + 1) / warmup, max(0, (steps - step) / (steps - warmup)))
    )
    best_score, best_state = -1.0, None
    for epoch in range(1, epochs + 1):
        loss = fit_epoch(model, train_windows, tokenizer, optimizer, scheduler, rng, row_weights)
        cal_scores = infer(model, cal_windows, cal_text, tokenizer)
        if not any(math.isfinite(margin) for margin, _ in cal_scores):
            raise RuntimeError("No finite predictions in calibration")
        threshold, score = select_threshold(calibration, cal_scores)
        print(
            f"epoch={epoch} loss={loss:.5f} calibration_macro={score:.6f} "
            f"threshold={threshold:.8g} elapsed_s={time.monotonic()-started:.1f}",
            flush=True,
        )
        if score > best_score:
            best_score, best_epoch, best_threshold = score, epoch, threshold
            if not args.smoke:
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    if not args.smoke:
        model.load_state_dict(best_state)
        if not args.skip_holdout:
            test_windows, test_text, aligned, positives = prepare(holdout, tokenizer)
            margins = infer(model, test_windows, test_text, tokenizer)
            predictions = [price if margin >= best_threshold else NONE for margin, price in margins]
            print(f"holdout={len(holdout)} holdout_aligned={aligned}/{positives} best_epoch={best_epoch}")
            print("model vertical f1 false_price false_none wrong_price")
            report("qa", holdout, predictions)
        args.output.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(args.output)
        tokenizer.save_pretrained(args.output)
        (args.output / "experiment.json").write_text(json.dumps({
            "threshold": best_threshold, "model": args.model, "revision": revision,
            "seed": args.seed, "split_seed": 42, "calibration_seed": 43, "best_epoch": best_epoch,
            "max_length": MAX_LENGTH, "stride": STRIDE, "max_answer_tokens": MAX_ANSWER,
            "services_weight": args.services_weight, "all_answers": args.all_answers, "precision": "bfloat16", "float32_matmul_precision": MATMUL_PRECISION,
        }, indent=2) + "\n", encoding="utf-8")
    print(f"peak_gpu_mib={torch.cuda.max_memory_allocated()/1024**2:.0f} wall_seconds={time.monotonic()-started:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("outputs/qa_rubert_tiny2"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--services-weight", type=float, default=1.0)
    parser.add_argument("--skip-holdout", action="store_true")
    parser.add_argument("--all-answers", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.services_weight) or args.services_weight < 1:
        parser.error("--services-weight must be finite and at least 1")
    run(args)

