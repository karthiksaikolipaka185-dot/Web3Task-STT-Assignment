"""Unit and integration tests for the Speech-to-Text pipeline."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from dataset import ctc_collate_fn
from decoder import greedy_decode, greedy_decode_sequence
from model import SpeechToTextModel, compute_conv_output_length
from tokenizer import CharTokenizer
from train import min_ctc_input_length, validate_ctc_lengths


def test_tokenizer_vocab_and_encoding():
    tok = CharTokenizer()
    assert tok.vocab_size == 29
    assert tok.BLANK_IDX == 0
    assert tok.idx_to_char[0] == "<blank>"

    text = "Hello, World! It's 2026."
    encoded = tok.encode(text)
    assert CharTokenizer.BLANK_IDX not in encoded
    decoded = tok.decode(encoded)
    assert decoded == "hello world it's"


def test_tokenizer_blank_handling():
    tok = CharTokenizer()
    a_idx = tok.char_to_idx["a"]
    b_idx = tok.char_to_idx["b"]
    # Blank tokens should be skipped by tokenizer.decode
    assert tok.decode([0, a_idx, 0, b_idx, 0]) == "ab"


def test_ctc_collate_fn_padding_and_lengths():
    tok = CharTokenizer()
    f1 = torch.randn(50, 80)
    f2 = torch.randn(35, 80)
    t1 = torch.tensor(tok.encode("abc"), dtype=torch.long)
    t2 = torch.tensor(tok.encode("de"), dtype=torch.long)

    batch = [
        (f1, t1, "s1", "abc"),
        (f2, t2, "s2", "de"),
    ]
    padded_feats, feat_lengths, flat_targets, target_lengths, sids, transcripts = ctc_collate_fn(batch)

    assert padded_feats.shape == (2, 50, 80)
    assert feat_lengths.tolist() == [50, 35]
    assert flat_targets.shape == (5,)
    assert target_lengths.tolist() == [3, 2]
    assert torch.all(padded_feats[1, 35:, :] == 0)
    assert sids == ["s1", "s2"]
    assert transcripts == ["abc", "de"]


def test_conv_output_length_formula():
    # Conv1: kernel=5, stride=2, padding=2 -> floor((L_in + 1) / 2)
    for l_in in [10, 11, 100, 101, 255]:
        expected = (l_in + 1) // 2
        actual = compute_conv_output_length(l_in, kernel_size=5, stride=2, padding=2)
        assert actual == expected


def test_model_output_shape_and_forward_backward():
    tok = CharTokenizer()
    model = SpeechToTextModel(vocab_size=tok.vocab_size)
    ctc_loss_fn = nn.CTCLoss(blank=tok.BLANK_IDX, zero_infinity=False)

    features = torch.randn(2, 120, 80)
    feat_lengths = torch.tensor([120, 90], dtype=torch.long)
    t1 = torch.tensor(tok.encode("hello world"), dtype=torch.long)
    t2 = torch.tensor(tok.encode("speech"), dtype=torch.long)
    flat_targets = torch.cat([t1, t2], dim=0)
    target_lengths = torch.tensor([len(t1), len(t2)], dtype=torch.long)

    logits, output_lengths = model(features, feat_lengths)
    expected_t_out = compute_conv_output_length(120, 5, 2, 2)
    assert logits.shape == (expected_t_out, 2, 29)
    assert output_lengths.tolist() == [
        compute_conv_output_length(120, 5, 2, 2),
        compute_conv_output_length(90, 5, 2, 2),
    ]

    validate_ctc_lengths(output_lengths, flat_targets, target_lengths)
    log_probs = F.log_softmax(logits, dim=-1)
    loss = ctc_loss_fn(log_probs, flat_targets, output_lengths, target_lengths)
    assert torch.isfinite(loss)

    loss.backward()
    grad_norms = [p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) > 0 and sum(grad_norms) > 0


def test_ctc_alignment_feasibility_check():
    tok = CharTokenizer()
    # "book" has adjacent 'o' -> min required length is 4 + 1 = 5
    t = torch.tensor(tok.encode("book"), dtype=torch.long)
    assert min_ctc_input_length(t) == 5


def test_greedy_decoder_repeated_chars_and_blanks():
    tok = CharTokenizer()
    b = tok.char_to_idx["b"]
    o = tok.char_to_idx["o"]
    k = tok.char_to_idx["k"]
    blank = tok.BLANK_IDX

    # Consecutive repeats without blank collapse to single char; separated by blank -> preserved
    seq = [b, b, blank, o, o, blank, o, k, blank, k]
    # Note: [b, b, blank, o, o, blank, o, k, blank, k] -> "bookk"
    assert greedy_decode_sequence(seq, tok) == "bookk"

    # Standard "book" with blank between repeated 'o'
    book_seq = [b, b, blank, o, blank, o, o, k, k]
    assert greedy_decode_sequence(book_seq, tok) == "book"

    # Batch decoding with valid length truncation
    log_probs = torch.full((6, 1, 29), -10.0)
    # Valid len = 4 -> [b, o, 0, o], padded timesteps 4..5 have 'k' which must be ignored
    log_probs[0, 0, b] = 0.0
    log_probs[1, 0, o] = 0.0
    log_probs[2, 0, blank] = 0.0
    log_probs[3, 0, o] = 0.0
    log_probs[4, 0, k] = 0.0
    log_probs[5, 0, k] = 0.0

    decoded = greedy_decode(log_probs, torch.tensor([4]), tok)
    assert decoded == ["boo"]
