# Design Document — Custom PyTorch Speech-to-Text (CTC)

**Candidate:** Karthik Sai Kolipaka | **Company:** Web3Task | **Role:** AI/ML Engineering Intern

## 1. Project Objective
Build a complete Speech-to-Text (STT) pipeline from scratch in PyTorch without pretrained weights or external ASR frameworks (no Whisper, Wav2Vec, DeepSpeech, SpeechBrain, NeMo, or Hugging Face pipelines), and verify architectural correctness by overfitting 10 real audio samples from LibriSpeech `dev-clean` to exact transcription match.

## 2. Why CNN + BiGRU Was Selected
Speech frames at 10 ms resolution have strong local spectral-temporal correlations and high sequence length. A lightweight 1D Convolutional front-end (`Conv1d -> ReLU -> Conv1d -> ReLU`) extracts local acoustic features and halves the temporal resolution, reducing sequence length and speeding up recurrent processing. A 2-layer Bidirectional GRU (`hidden_size=128`, output dim `256`) then models both past and future acoustic context across the entire utterance, which is essential for character-level CTC alignment where acoustic cues span multiple frames.

## 3. Feature Extraction & Character-Level Tokenization
- **Mel-Spectrograms:** Raw audio is converted to mono and resampled to 16,000 Hz. Using `torchaudio.transforms.MelSpectrogram` (`n_mels=80`, `n_fft=400`, `win_length=400`, `hop_length=160`), waveforms are converted into log-compressed (`log(clamp(mel, min=1e-6))`), per-utterance mean-variance normalized tensors of shape `[time, 80]`.
- **Tokenizer (`CharTokenizer`):** A 29-token vocabulary: index `0` is the CTC `<blank>` token (never present in training targets), indices `1–26` are `a–z`, index `27` is space (`' '`), and index `28` is apostrophe (`"'"`). Transcripts are lowercased and stripped of unsupported characters.

## 4. Temporal Downsampling, Padding & CTC Lengths
- **Downsampling Factor & Formula:** The first `Conv1d` (`kernel=5, stride=2, padding=2, dilation=1`) downsamples time by ~2x using the exact formula:
  $$L_{\text{out}} = \left\lfloor \frac{L_{\text{in}} + 2P - D(K - 1) - 1}{S} + 1 \right\rfloor = \left\lfloor \frac{L_{\text{in}} + 1}{2} \right\rfloor$$
  The second `Conv1d` (`kernel=3, stride=1, padding=1`) preserves $L_{\text{out}}$.
- **Variable-Length Padding & Packing:** `ctc_collate_fn` zero-pads features to `[batch, max_time, 80]` while preserving true unpadded `feature_lengths [batch]`. Inside `SpeechToTextModel`, `pack_padded_sequence` and `pad_packed_sequence` ensure padded timesteps never contaminate BiGRU hidden states.
- **CTC Alignment Validation & Tensor Shapes:** Before computing `nn.CTCLoss(blank=0, zero_infinity=False)`, every sample is checked to satisfy $L_{\text{out}} \ge |y| + \text{adjacent\_repeats}(y)$ so CTC blank insertion for repeated characters is feasible. Required `CTCLoss` shapes: `log_probs` `[time_out, batch, 29]`, `targets` `[total_target_characters]`, `input_lengths` `[batch]`, and `target_lengths` `[batch]`.

## 5. Greedy CTC Decoding
`greedy_decode` takes `argmax` over the vocabulary dimension, slices each sample to its valid `output_length`, collapses consecutive identical token IDs, and removes blank tokens (`0`). Repeated characters separated by a blank token (e.g., `[o, 0, o]`) are preserved as `"oo"`.

## 6. Actual Training Results
Executed in Google Colab on an NVIDIA Tesla T4 GPU (`torch 2.14.1+cu130`, `Adam` at `lr=0.003` with `ReduceLROnPlateau` and gradient clipping `max_norm=5.0`, 602,653 parameters):
- **Initial CTC Loss (Epoch 1):** `10.033973`
- **Final CTC Loss (Epoch 400 / Best Checkpoint):** `0.011998` (train) / `0.011880` (eval)
- **Training Time:** `18.96s` for 400 epochs
- **Final CER / WER:** `0.0000` / `0.0000`
- **Exact Matches:** `10 / 10`

## 7. Limitations and Next Steps
- **Overfit Benchmark Only:** Training and evaluation use the same 10 utterances; this validates pipeline correctness, not generalization to unseen speakers or noise.
- **Local Artifacts Note:** `training_history.csv` and `best_model.pt` were generated inside the Colab runtime; `speech_to_text.ipynb` (with full outputs), `training_log.txt`, `predictions.txt`, and `loss_curve.png` are preserved locally.
- **Next Steps:** Train on full LibriSpeech (`train-clean-100`), add SpecAugment and dropout, evaluate on held-out `dev-clean`/`test-clean`, and integrate beam-search + LM decoding.
