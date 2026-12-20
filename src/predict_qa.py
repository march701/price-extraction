"""Generate and validate a submission from the frozen RuBERT-base checkpoint."""
import argparse
import csv
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

from .train_qa import infer, prepare
from .metrics import NONE, validate_submission

HEADER = ["chat_id", "target_price"]


def score(model, tokenizer, rows):
    windows, texts, _, _ = prepare(rows, tokenizer)
    return infer(model, windows, texts, tokenizer)


def apply_threshold(scores, threshold):
    return [price if margin >= threshold else NONE for margin, price in scores]


def read_submission(path):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != HEADER:
            raise ValueError("Unexpected submission header")
        pairs = []
        for row in reader:
            if len(row) != len(HEADER):
                raise ValueError("Unexpected number of submission columns")
            pairs.append(tuple(row))
    return pairs


def write_submission(path, expected_ids, pairs):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
    ) as stream:
        temporary_path = Path(stream.name)
        try:
            writer = csv.writer(stream)
            writer.writerow(HEADER)
            writer.writerows(pairs)
            stream.flush()
            persisted = read_submission(temporary_path)
            validate_submission(expected_ids, persisted)
            if persisted != pairs:
                raise ValueError("Submission changed during CSV round trip")
        except BaseException:
            temporary_path.unlink(missing_ok=True)
            raise
    temporary_path.replace(path)


def run(data, checkpoint, output):
    settings = json.loads((checkpoint / "experiment.json").read_text(encoding="utf-8"))
    threshold = settings["threshold"]
    if not math.isfinite(threshold):
        raise ValueError("Expected a finite saved global threshold")

    csv.field_size_limit(10**8)
    with data.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if len(reader.fieldnames or []) != 3 or set(reader.fieldnames) != {"chat_id", "vertical", "payload"}:
            raise ValueError("Unexpected test header")
        rows = []
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError("Malformed test row")
            row["messages"] = json.loads(row.pop("payload"))
            row["target"] = NONE  # Placeholder for the shared inference window builder.
            rows.append(row)

    ids = [row["chat_id"] for row in rows]
    if any(not ident.strip() for ident in ids) or len(set(ids)) != len(ids):
        raise ValueError("Test IDs must be nonempty and unique")

    torch.set_float32_matmul_precision(settings["float32_matmul_precision"])
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForQuestionAnswering.from_pretrained(checkpoint, local_files_only=True).to("cuda")
    margins = score(model, tokenizer, rows)
    pairs = []
    for row, prediction in zip(rows, apply_threshold(margins, threshold), strict=True):
        if prediction != NONE and not any(
            prediction in message["text"] for message in row["messages"] if not message["side"]
        ):
            raise ValueError("Prediction does not match a source buyer span")
        pairs.append((row["chat_id"], prediction))
    validate_submission(ids, pairs)
    write_submission(output, ids, pairs)
    print(f"output={output.resolve()}")
    print(f"threshold={threshold} format=UTF-8 header={','.join(HEADER)}")
    print(f"test_ids={len(ids)} rows={len(pairs)} unique_ids={len({ident for ident, _ in pairs})}")
    print("missing_ids=0 extra_ids=0 duplicate_ids=0 empty_predictions=0 invalid_buyer_spans=0")
    print(f"none={sum(price == NONE for _, price in pairs)} prices={sum(price != NONE for _, price in pairs)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/test.csv"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoint"))
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    args = parser.parse_args()
    run(args.data, args.checkpoint, args.output)
