"""Evaluation metrics (CER, WER, exact match) and checkpoint evaluation script."""

import argparse
from pathlib import Path
from typing import Dict, List, Sequence, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import SpeechDataset, ctc_collate_fn
from decoder import greedy_decode
from model import SpeechToTextModel
from tokenizer import CharTokenizer


def levenshtein_distance(ref: Sequence[str], hyp: Sequence[str]) -> int:
    """Compute Levenshtein edit distance between two sequences."""
    n, m = len(ref), len(hyp)
    if n == 0:
        return m
    if m == 0:
        return n

    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            temp = dp[j]
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = temp
    return dp[m]


def compute_cer(reference: str, hypothesis: str) -> float:
    """Compute Character Error Rate (CER)."""
    if len(reference) == 0:
        return 0.0 if len(hypothesis) == 0 else 1.0
    return levenshtein_distance(list(reference), list(hypothesis)) / len(reference)


def compute_wer(reference: str, hypothesis: str) -> float:
    """Compute Word Error Rate (WER)."""
    ref_words = reference.split()
    hyp_words = hypothesis.split()
    if len(ref_words) == 0:
        return 0.0 if len(hyp_words) == 0 else 1.0
    return levenshtein_distance(ref_words, hyp_words) / len(ref_words)


def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    tokenizer: CharTokenizer,
    ctc_loss_fn: nn.CTCLoss,
    device: torch.device,
) -> Dict[str, object]:
    """Evaluate model on the dataset and return metrics + per-sample predictions."""
    model.eval()
    total_char_edits = 0
    total_chars = 0
    total_word_edits = 0
    total_words = 0
    exact_matches = 0
    total_samples = 0
    total_loss = 0.0
    num_batches = 0
    results: List[Dict[str, object]] = []

    with torch.no_grad():
        for features, feat_lengths, flat_targets, target_lengths, sample_ids, transcripts in dataloader:
            features = features.to(device)
            feat_lengths = feat_lengths.to(device)
            flat_targets = flat_targets.to(device)
            target_lengths = target_lengths.to(device)

            # logits: [time_out, batch, vocab_size]
            logits, output_lengths = model(features, feat_lengths)
            log_probs = F.log_softmax(logits, dim=-1)

            loss = ctc_loss_fn(log_probs, flat_targets, output_lengths.cpu(), target_lengths.cpu())
            total_loss += float(loss.item())
            num_batches += 1

            predictions = greedy_decode(log_probs, output_lengths, tokenizer)

            for sid, gt, pred in zip(sample_ids, transcripts, predictions):
                c_edits = levenshtein_distance(list(gt), list(pred))
                w_edits = levenshtein_distance(gt.split(), pred.split())
                total_char_edits += c_edits
                total_chars += len(gt)
                total_word_edits += w_edits
                total_words += len(gt.split())
                is_match = gt == pred
                exact_matches += int(is_match)
                total_samples += 1

                results.append(
                    {
                        "sample_id": sid,
                        "ground_truth": gt,
                        "predicted_text": pred,
                        "cer": c_edits / max(len(gt), 1),
                        "wer": w_edits / max(len(gt.split()), 1),
                        "exact_match": is_match,
                    }
                )

    overall_cer = total_char_edits / max(total_chars, 1)
    overall_wer = total_word_edits / max(total_words, 1)
    avg_loss = total_loss / max(num_batches, 1)

    return {
        "loss": avg_loss,
        "cer": overall_cer,
        "wer": overall_wer,
        "exact_matches": exact_matches,
        "total_samples": total_samples,
        "samples": results,
    }


def format_evaluation_report(metrics: Dict[str, object]) -> str:
    """Format per-sample and summary evaluation report."""
    lines: List[str] = []
    for item in metrics["samples"]:  # type: ignore[index]
        lines.append(f"Sample ID: {item['sample_id']}")
        lines.append(f"Ground Truth: {item['ground_truth']}")
        lines.append(f"Predicted Text: {item['predicted_text']}")
        lines.append(f"CER: {item['cer']:.4f}")
        lines.append(f"Exact Match: {item['exact_match']}")
        lines.append("-" * 60)

    lines.append("Evaluation Summary (Overfit Test — Not a Generalization Benchmark):")
    lines.append(f"Final CTC Loss: {metrics['loss']:.6f}")
    lines.append(f"Overall CER: {metrics['cer']:.4f}")
    lines.append(f"Overall WER: {metrics['wer']:.4f}")
    lines.append(
        f"Exact Matches: {metrics['exact_matches']} / {metrics['total_samples']}"
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained SpeechToTextModel.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/best_model.pt"))
    parser.add_argument("--output-file", type=Path, default=Path("outputs/predictions.txt"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = CharTokenizer()
    dataset = SpeechDataset(args.data_dir, tokenizer=tokenizer, num_samples=10)
    dataloader = DataLoader(dataset, batch_size=len(dataset), shuffle=False, collate_fn=ctc_collate_fn)

    model = SpeechToTextModel(vocab_size=tokenizer.vocab_size).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])

    ctc_loss_fn = nn.CTCLoss(blank=tokenizer.BLANK_IDX, zero_infinity=False)
    metrics = evaluate_model(model, dataloader, tokenizer, ctc_loss_fn, device)
    report = format_evaluation_report(metrics)
    print(report)

    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    args.output_file.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
