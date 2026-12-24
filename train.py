"""Training script for overfitting SpeechToTextModel on 10 real audio samples using CTC loss."""

import argparse
import csv
import time
from pathlib import Path
from typing import Dict, List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import SpeechDataset, ctc_collate_fn
from decoder import greedy_decode
from evaluate import evaluate_model, format_evaluation_report, levenshtein_distance
from model import SpeechToTextModel
from tokenizer import CharTokenizer


def min_ctc_input_length(target_seq: torch.Tensor) -> int:
    """Compute minimum CTC input length required for a target sequence.

    Adjacent identical tokens require at least one blank token between them.
    """
    seq = target_seq.tolist()
    if not seq:
        return 0
    repeats = sum(1 for i in range(1, len(seq)) if seq[i] == seq[i - 1])
    return len(seq) + repeats


def validate_ctc_lengths(
    output_lengths: torch.Tensor,
    flat_targets: torch.Tensor,
    target_lengths: torch.Tensor,
) -> None:
    """Validate that every sample has sufficient output timesteps for CTC alignment."""
    offset = 0
    for i in range(target_lengths.size(0)):
        t_len = int(target_lengths[i].item())
        o_len = int(output_lengths[i].item())
        target_slice = flat_targets[offset : offset + t_len]
        offset += t_len

        min_req = min_ctc_input_length(target_slice)
        if o_len < min_req:
            raise ValueError(
                f"Sample {i} has insufficient CTC output length: "
                f"output_length={o_len} < min_required={min_req} "
                f"(target_len={t_len}, adjacent_repeats={min_req - t_len})."
            )


def save_loss_curve(history: List[Dict[str, float]], out_path: Path) -> None:
    """Plot and save actual CTC training loss curve."""
    epochs = [row["epoch"] for row in history]
    losses = [row["loss"] for row in history]

    plt.figure(figsize=(8, 4.5))
    plt.plot(epochs, losses, color="#1f77b4", linewidth=2, label="CTC Loss")
    plt.xlabel("Epoch")
    plt.ylabel("CTC Loss")
    plt.title("CTC Loss Curve (10-Sample Overfit Run)")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def train(
    data_dir: Path = Path("data"),
    output_dir: Path = Path("outputs"),
    max_epochs: int = 400,
    lr: float = 0.003,
    seed: int = 42,
) -> Dict[str, object]:
    """Run full-batch CTC overfit training on 10 real audio samples."""
    torch.manual_seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = CharTokenizer()
    dataset = SpeechDataset(data_dir=data_dir, tokenizer=tokenizer, num_samples=10)
    dataloader = DataLoader(
        dataset,
        batch_size=len(dataset),
        shuffle=False,
        collate_fn=ctc_collate_fn,
    )

    model = SpeechToTextModel(vocab_size=tokenizer.vocab_size).to(device)
    ctc_loss_fn = nn.CTCLoss(blank=tokenizer.BLANK_IDX, zero_infinity=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=40, min_lr=1e-4
    )

    # Fetch the single full-batch cached tensor tuple once
    features, feat_lengths, flat_targets, target_lengths, sample_ids, transcripts = next(iter(dataloader))
    features = features.to(device)
    feat_lengths = feat_lengths.to(device)
    flat_targets_dev = flat_targets.to(device)
    target_lengths_cpu = target_lengths.cpu()

    log_lines: List[str] = []

    def log_msg(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    log_msg(f"Device: {device} | Samples: {len(dataset)} | Vocab size: {tokenizer.vocab_size}")
    log_msg(f"Features shape: {tuple(features.shape)} | Targets shape: {tuple(flat_targets.shape)}")

    # Pre-validate CTC alignment lengths before training
    with torch.no_grad():
        init_out_lengths = model.get_output_lengths(feat_lengths).cpu()
        validate_ctc_lengths(init_out_lengths, flat_targets.cpu(), target_lengths_cpu)
    log_msg("CTC alignment length validation passed for all 10 samples.")

    history: List[Dict[str, float]] = []
    best_loss = float("inf")
    best_matches = -1
    best_ckpt_path = output_dir / "best_model.pt"
    start_time = time.time()

    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad()

        # logits: [time_out, batch, vocab_size]
        logits, output_lengths = model(features, feat_lengths)
        # log_probs: [time_out, batch, vocab_size]
        log_probs = F.log_softmax(logits, dim=-1)

        validate_ctc_lengths(output_lengths.cpu(), flat_targets.cpu(), target_lengths_cpu)
        loss = ctc_loss_fn(log_probs, flat_targets_dev, output_lengths.cpu(), target_lengths_cpu)

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite CTC loss encountered at epoch {epoch}: {loss.item()}")

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        loss_val = float(loss.item())
        scheduler.step(loss_val)
        elapsed = time.time() - start_time

        # Decode current predictions for monitoring
        with torch.no_grad():
            preds = greedy_decode(log_probs, output_lengths, tokenizer)
            char_edits = sum(levenshtein_distance(list(gt), list(p)) for gt, p in zip(transcripts, preds))
            total_chars = sum(len(gt) for gt in transcripts)
            cer = char_edits / max(total_chars, 1)
            exact_matches = sum(1 for gt, p in zip(transcripts, preds) if gt == p)

        history.append(
            {
                "epoch": epoch,
                "loss": loss_val,
                "cer": cer,
                "exact_matches": exact_matches,
                "elapsed_sec": elapsed,
            }
        )

        # Save best checkpoint
        improved = (exact_matches > best_matches) or (
            exact_matches == best_matches and loss_val < best_loss
        )
        if improved:
            best_matches = exact_matches
            best_loss = loss_val
            torch.save(
                {
                    "epoch": epoch,
                    "loss": loss_val,
                    "cer": cer,
                    "exact_matches": exact_matches,
                    "model_state_dict": model.state_dict(),
                },
                best_ckpt_path,
            )

        if epoch == 1 or epoch % 10 == 0 or (exact_matches == len(dataset) and loss_val < 0.01):
            log_msg(
                f"Epoch {epoch:03d}/{max_epochs} | "
                f"CTC Loss: {loss_val:.6f} | "
                f"CER: {cer:.4f} | "
                f"Exact Matches: {exact_matches}/{len(dataset)} | "
                f"Elapsed: {elapsed:.2f}s"
            )

        if exact_matches == len(dataset) and loss_val < 0.01:
            log_msg(f"Early stopping at epoch {epoch}: all {len(dataset)} samples matched with loss {loss_val:.6f}.")
            break

    # Save training history CSV
    history_csv_path = output_dir / "training_history.csv"
    with open(history_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "loss", "cer", "exact_matches", "elapsed_sec"])
        writer.writeheader()
        writer.writerows(history)

    # Save loss curve plot
    save_loss_curve(history, output_dir / "loss_curve.png")

    # Load best checkpoint and run final evaluation
    best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"])
    metrics = evaluate_model(model, dataloader, tokenizer, ctc_loss_fn, device)
    report = format_evaluation_report(metrics)

    predictions_path = output_dir / "predictions.txt"
    predictions_path.write_text(report, encoding="utf-8")

    log_msg("\n" + report)
    (output_dir / "training_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    return {
        "history": history,
        "metrics": metrics,
        "best_epoch": best_ckpt["epoch"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SpeechToTextModel on 10 real audio samples.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--max-epochs", type=int, default=400)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        max_epochs=args.max_epochs,
        lr=args.lr,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
