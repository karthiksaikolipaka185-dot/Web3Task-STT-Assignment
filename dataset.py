"""Dataset downloading, audio preprocessing, Mel-spectrogram extraction, and CTC collate function."""

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple
import requests
import soundfile as sf
import torch
import torchaudio
from torch.utils.data import Dataset

from tokenizer import CharTokenizer

SAMPLE_RATE = 16000
N_MELS = 80
N_FFT = 400
WIN_LENGTH = 400
HOP_LENGTH = 160


def extract_mel_spectrogram(waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
    """Convert raw audio waveform to normalized log Mel-spectrogram of shape [time, 80].

    Args:
        waveform: Tensor of shape [channels, num_samples] or [num_samples].
        sample_rate: Original sample rate in Hz.

    Returns:
        Log-compressed, normalized Mel-spectrogram of shape [time, 80].
    """
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)

    # Convert to mono if multi-channel: [channels, samples] -> [1, samples]
    if waveform.size(0) > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # Resample to 16,000 Hz if necessary
    if sample_rate != SAMPLE_RATE:
        waveform = torchaudio.functional.resample(waveform, orig_freq=sample_rate, new_freq=SAMPLE_RATE)

    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=SAMPLE_RATE,
        n_fft=N_FFT,
        win_length=WIN_LENGTH,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
    )
    # [1, n_mels, time] -> [n_mels, time]
    mel_spec = mel_transform(waveform).squeeze(0)

    # Log compression
    log_mel = torch.log(torch.clamp(mel_spec, min=1e-6))

    # Transpose to [time, features] -> [time, 80]
    log_mel = log_mel.transpose(0, 1)

    # Per-utterance mean-variance normalization across time for each Mel bin
    mean = log_mel.mean(dim=0, keepdim=True)
    std = log_mel.std(dim=0, keepdim=True) + 1e-5
    normalized_mel = (log_mel - mean) / std
    return normalized_mel


def load_audio(path: Path) -> Tuple[torch.Tensor, int]:
    """Load an audio file using soundfile (supports wav, flac, ogg) as float32 tensor."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    # soundfile returns [samples, channels] -> transpose to [channels, samples]
    waveform = torch.from_numpy(data.T.copy())
    return waveform, int(sr)


def download_librispeech_samples(
    data_dir: Path, num_samples: int = 10, max_duration_sec: float = 4.5
) -> List[Dict[str, Any]]:
    """Download and cache `num_samples` real short LibriSpeech dev-clean samples with transcripts."""
    data_dir = Path(data_dir)
    audio_dir = data_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = data_dir / "metadata.json"

    if metadata_path.exists():
        with open(metadata_path, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if len(cached) == num_samples and all((data_dir / item["audio_file"]).exists() for item in cached):
            return cached

    tokenizer = CharTokenizer()
    candidates: List[Dict[str, Any]] = []

    # Primary source: Hugging Face datasets-server for LibriSpeech dev-clean (validation split)
    sources = [
        {
            "name": "LibriSpeech dev-clean (openslr/librispeech_asr, validation)",
            "url": "https://datasets-server.huggingface.co/rows?dataset=openslr%2Flibrispeech_asr&config=clean&split=validation&offset=0&length=80",
        },
        {
            "name": "LibriSpeech dev-clean dummy (hf-internal-testing/librispeech_asr_dummy, validation)",
            "url": "https://datasets-server.huggingface.co/rows?dataset=hf-internal-testing%2Flibrispeech_asr_dummy&config=clean&split=validation&offset=0&length=73",
        },
    ]

    for src in sources:
        try:
            resp = requests.get(src["url"], timeout=30)
            resp.raise_for_status()
            payload = resp.json()
            rows = payload.get("rows", [])
            for item in rows:
                row = item.get("row", {})
                text = row.get("text", "")
                audio_list = row.get("audio", [])
                if not text or not audio_list:
                    continue
                audio_info = audio_list[0] if isinstance(audio_list, list) else audio_list
                audio_url = audio_info.get("src")
                if not audio_url:
                    continue
                norm_text = tokenizer.normalize_text(text)
                if len(norm_text) < 5:
                    continue
                candidates.append(
                    {
                        "sample_id": str(row.get("id", f"sample_{len(candidates)}")),
                        "speaker_id": row.get("speaker_id"),
                        "chapter_id": row.get("chapter_id"),
                        "original_transcript": text,
                        "normalized_transcript": norm_text,
                        "audio_url": audio_url,
                        "source": src["name"],
                    }
                )
            if len(candidates) >= num_samples:
                break
        except Exception as exc:
            print(f"Warning: Failed fetching from {src['name']}: {exc}")

    if len(candidates) < num_samples:
        raise RuntimeError(f"Could not fetch {num_samples} LibriSpeech samples; only found {len(candidates)}.")

    # Download candidates until we have `num_samples` short audio clips
    selected: List[Dict[str, Any]] = []
    # Sort by transcript length ascending so we download shorter clips first
    candidates.sort(key=lambda x: len(x["normalized_transcript"]))

    for cand in candidates:
        if len(selected) >= num_samples:
            break
        ext = ".wav" if ".wav" in cand["audio_url"].lower() else ".flac"
        rel_path = f"audio/{cand['sample_id']}{ext}"
        out_path = data_dir / rel_path
        if not out_path.exists():
            r = requests.get(cand["audio_url"], timeout=30)
            r.raise_for_status()
            with open(out_path, "wb") as f:
                f.write(r.content)

        waveform, sr = load_audio(out_path)
        duration_sec = waveform.size(1) / float(sr)
        if duration_sec > max_duration_sec and len(candidates) - candidates.index(cand) > (num_samples - len(selected)):
            continue

        selected.append(
            {
                "sample_id": cand["sample_id"],
                "speaker_id": cand["speaker_id"],
                "chapter_id": cand["chapter_id"],
                "source": cand["source"],
                "original_transcript": cand["original_transcript"],
                "normalized_transcript": cand["normalized_transcript"],
                "audio_file": rel_path,
                "sample_rate": sr,
                "duration_sec": round(duration_sec, 3),
            }
        )

    if len(selected) < num_samples:
        raise RuntimeError(f"Only collected {len(selected)} valid samples out of {num_samples} required.")

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(selected, f, indent=2)

    return selected


class SpeechDataset(Dataset):
    """In-memory cached PyTorch Dataset of Mel-spectrograms and encoded character targets."""

    def __init__(self, data_dir: Path, tokenizer: CharTokenizer, num_samples: int = 10) -> None:
        self.data_dir = Path(data_dir)
        self.tokenizer = tokenizer
        self.metadata = download_librispeech_samples(self.data_dir, num_samples=num_samples)
        self.cached_items: List[Tuple[torch.Tensor, torch.Tensor, str, str]] = []

        for entry in self.metadata:
            audio_path = self.data_dir / entry["audio_file"]
            waveform, sr = load_audio(audio_path)
            # features: [time, 80]
            features = extract_mel_spectrogram(waveform, sr)
            # targets: [target_len]
            target_ids = self.tokenizer.encode(entry["original_transcript"])
            targets = torch.tensor(target_ids, dtype=torch.long)
            self.cached_items.append(
                (features, targets, entry["sample_id"], entry["normalized_transcript"])
            )

    def __len__(self) -> int:
        return len(self.cached_items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str, str]:
        return self.cached_items[idx]


def ctc_collate_fn(
    batch: List[Tuple[torch.Tensor, torch.Tensor, str, str]],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[str], List[str]]:
    """Pad variable-length Mel-spectrograms and flatten targets for CTC training.

    Returns:
        padded_features: [batch, max_time, 80]
        feature_lengths: [batch] (original unpadded frame counts)
        flat_targets: [total_target_characters] (concatenated 1D targets)
        target_lengths: [batch] (individual target lengths)
        sample_ids: List[str] of length batch
        transcripts: List[str] of length batch
    """
    batch_size = len(batch)
    feat_dim = batch[0][0].size(1)
    feature_lengths = torch.tensor([item[0].size(0) for item in batch], dtype=torch.long)
    max_time = int(feature_lengths.max().item())

    # [batch, max_time, feat_dim]
    padded_features = torch.zeros(batch_size, max_time, feat_dim, dtype=torch.float32)
    target_list: List[torch.Tensor] = []
    target_lengths_list: List[int] = []
    sample_ids: List[str] = []
    transcripts: List[str] = []

    for i, (feats, targets, sample_id, transcript) in enumerate(batch):
        t_len = feats.size(0)
        padded_features[i, :t_len, :] = feats
        target_list.append(targets)
        target_lengths_list.append(int(targets.size(0)))
        sample_ids.append(sample_id)
        transcripts.append(transcript)

    # [total_target_characters]
    flat_targets = torch.cat(target_list, dim=0)
    # [batch]
    target_lengths = torch.tensor(target_lengths_list, dtype=torch.long)

    return padded_features, feature_lengths, flat_targets, target_lengths, sample_ids, transcripts
