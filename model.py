"""Custom CNN + BiGRU Speech-to-Text model for CTC training."""

from typing import Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_conv_output_length(
    input_length: Union[int, torch.Tensor],
    kernel_size: int,
    stride: int,
    padding: int,
    dilation: int = 1,
) -> Union[int, torch.Tensor]:
    """Compute exact 1D convolution output length:
    L_out = floor((L_in + 2P - D(K - 1) - 1) / S + 1)
    """
    if isinstance(input_length, torch.Tensor):
        return torch.div(
            input_length + 2 * padding - dilation * (kernel_size - 1) - 1,
            stride,
            rounding_mode="floor",
        ) + 1
    return (input_length + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1


class SpeechToTextModel(nn.Module):
    """Lightweight CNN + Bidirectional GRU acoustic model with CTC output head.

    Architecture:
        Input Mel-spectrogram [batch, time, 80]
        -> Conv1D(80 -> 128, k=5, s=2, p=2) -> ReLU
        -> Conv1D(128 -> 128, k=3, s=1, p=1) -> ReLU
        -> Packed Bidirectional GRU (hidden=128, layers=2)
        -> Linear(256 -> 29)
        -> Logits [time_out, batch, 29]
    """

    def __init__(
        self,
        input_dim: int = 80,
        conv_channels: int = 128,
        gru_hidden_size: int = 128,
        gru_layers: int = 2,
        vocab_size: int = 29,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(
            in_channels=input_dim,
            out_channels=conv_channels,
            kernel_size=5,
            stride=2,
            padding=2,
        )
        self.conv2 = nn.Conv1d(
            in_channels=conv_channels,
            out_channels=conv_channels,
            kernel_size=3,
            stride=1,
            padding=1,
        )
        self.gru = nn.GRU(
            input_size=conv_channels,
            hidden_size=gru_hidden_size,
            num_layers=gru_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.classifier = nn.Linear(gru_hidden_size * 2, vocab_size)

    def get_output_lengths(self, input_lengths: torch.Tensor) -> torch.Tensor:
        """Compute valid temporal output lengths after both Conv1D layers."""
        l1 = compute_conv_output_length(
            input_lengths,
            kernel_size=self.conv1.kernel_size[0],
            stride=self.conv1.stride[0],
            padding=self.conv1.padding[0],
            dilation=self.conv1.dilation[0],
        )
        l2 = compute_conv_output_length(
            l1,
            kernel_size=self.conv2.kernel_size[0],
            stride=self.conv2.stride[0],
            padding=self.conv2.padding[0],
            dilation=self.conv2.dilation[0],
        )
        return l2

    def forward(
        self, features: torch.Tensor, input_lengths: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            features: Mel-spectrogram tensor of shape [batch, time, input_dim].
            input_lengths: Valid frame counts of shape [batch].

        Returns:
            logits: Character logits of shape [time_out, batch, vocab_size].
            output_lengths: Valid output frame counts of shape [batch].
        """
        # [batch, time, input_dim] -> [batch, input_dim, time]
        x = features.transpose(1, 2)
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))

        # [batch, conv_channels, time_out] -> [batch, time_out, conv_channels]
        x = x.transpose(1, 2)
        output_lengths = self.get_output_lengths(input_lengths)
        max_time_out = x.size(1)

        # Pack padded sequences so padded timesteps do not contaminate BiGRU states
        packed_x = nn.utils.rnn.pack_padded_sequence(
            x,
            output_lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_out, _ = self.gru(packed_x)
        # Unpack back to [batch, time_out, 2 * gru_hidden_size]
        x, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out,
            batch_first=True,
            total_length=max_time_out,
        )

        # [batch, time_out, vocab_size] -> [time_out, batch, vocab_size]
        logits = self.classifier(x).transpose(0, 1)
        return logits, output_lengths
