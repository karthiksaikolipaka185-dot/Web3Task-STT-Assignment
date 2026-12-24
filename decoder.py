"""Manual Greedy CTC Decoder implementation."""

from typing import List, Sequence, Union
import torch

from tokenizer import CharTokenizer


def greedy_decode_sequence(
    token_ids: Sequence[int],
    tokenizer: CharTokenizer,
    blank_idx: int = CharTokenizer.BLANK_IDX,
) -> str:
    """Collapse consecutive repeats and remove blank tokens from a 1D token ID sequence.

    Repeated characters separated by a blank token (e.g., [c, blank, c]) are preserved as 'cc'.
    """
    collapsed: List[int] = []
    prev_idx: Union[int, None] = None

    for raw_idx in token_ids:
        idx = int(raw_idx)
        if idx != prev_idx:
            if idx != blank_idx:
                collapsed.append(idx)
            prev_idx = idx

    return tokenizer.decode(collapsed)


def greedy_decode(
    log_probs: torch.Tensor,
    input_lengths: torch.Tensor,
    tokenizer: CharTokenizer,
    blank_idx: int = CharTokenizer.BLANK_IDX,
) -> List[str]:
    """Perform greedy CTC decoding on a batch of log probabilities.

    Args:
        log_probs: Tensor of shape [time, batch, vocab_size].
        input_lengths: Tensor of shape [batch] with valid output lengths per sample.
        tokenizer: CharTokenizer instance.
        blank_idx: Index of the CTC blank token (default 0).

    Returns:
        List of decoded strings of length `batch`.
    """
    # Argmax over vocabulary dimension -> [time, batch]
    pred_ids = torch.argmax(log_probs, dim=-1)
    batch_size = pred_ids.size(1)
    decoded_texts: List[str] = []

    for b in range(batch_size):
        valid_len = int(input_lengths[b].item())
        # Restrict to valid output length for this sample -> [valid_len]
        sample_ids = pred_ids[:valid_len, b].tolist()
        decoded_texts.append(
            greedy_decode_sequence(sample_ids, tokenizer=tokenizer, blank_idx=blank_idx)
        )

    return decoded_texts
