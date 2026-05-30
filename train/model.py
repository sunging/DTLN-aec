from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class CompactDTLNAEC(nn.Module):
    """Two-stage DTLN-AEC style model with half the 128-unit TFLite hidden size.

    The shipped `dtln_aec_128` TFLite pair exposes two recurrent stages with
    state tensors shaped `[1, 2, 128, 2]`. This PyTorch model keeps the same
    streaming frame geometry and two-stage design, but uses 64 recurrent units.
    """

    def __init__(
        self,
        hidden_size: int = 64,
        num_layers: int = 2,
        block_len: int = 512,
        block_shift: int = 128,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.block_len = block_len
        self.block_shift = block_shift
        self.freq_bins = block_len // 2 + 1

        self.stage1 = nn.LSTM(
            input_size=self.freq_bins * 2,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.mask = nn.Sequential(
            nn.Linear(hidden_size, self.freq_bins),
            nn.Sigmoid(),
        )

        self.stage2 = nn.LSTM(
            input_size=block_len * 2,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.frame_mask = nn.Sequential(
            nn.Linear(hidden_size, block_len),
            nn.Sigmoid(),
        )
        nn.init.constant_(self.frame_mask[0].bias, 2.0)

    def forward(self, mic: torch.Tensor, lpb: torch.Tensor) -> torch.Tensor:
        """Enhance a batch of waveforms.

        Args:
            mic: Microphone mixture, `[batch, samples]`.
            lpb: Far-end loopback/reference, `[batch, samples]`.

        Returns:
            Enhanced near-end estimate, `[batch, samples]`.
        """
        if mic.ndim == 1:
            mic = mic.unsqueeze(0)
        if lpb.ndim == 1:
            lpb = lpb.unsqueeze(0)
        if mic.shape != lpb.shape:
            min_len = min(mic.shape[-1], lpb.shape[-1])
            mic = mic[..., :min_len]
            lpb = lpb[..., :min_len]

        original_len = mic.shape[-1]
        pad = self.block_len - self.block_shift
        mic_pad = F.pad(mic, (pad, pad))
        lpb_pad = F.pad(lpb, (pad, pad))

        mic_frames = mic_pad.unfold(-1, self.block_len, self.block_shift)
        lpb_frames = lpb_pad.unfold(-1, self.block_len, self.block_shift)

        mic_fft = torch.fft.rfft(mic_frames, n=self.block_len)
        lpb_fft = torch.fft.rfft(lpb_frames, n=self.block_len)
        stage1_in = torch.cat((mic_fft.abs(), lpb_fft.abs()), dim=-1)
        mask, _ = self.stage1(stage1_in)
        mask = self.mask(mask)
        estimated_frames = torch.fft.irfft(mic_fft * mask, n=self.block_len)

        stage2_in = torch.cat((estimated_frames, lpb_frames), dim=-1)
        decoded, _ = self.stage2(stage2_in)
        out_frames = estimated_frames * self.frame_mask(decoded)

        out = F.fold(
            out_frames.transpose(1, 2),
            output_size=(1, mic_pad.shape[-1]),
            kernel_size=(1, self.block_len),
            stride=(1, self.block_shift),
        ).squeeze(2).squeeze(1)

        norm = F.fold(
            torch.ones_like(out_frames).transpose(1, 2),
            output_size=(1, mic_pad.shape[-1]),
            kernel_size=(1, self.block_len),
            stride=(1, self.block_shift),
        ).squeeze(2).squeeze(1)
        out = out / norm.clamp_min(1.0)
        return out[..., pad : pad + original_len].clamp(-1.0, 1.0)


class LegacyCompactDTLNAEC(CompactDTLNAEC):
    """Compatibility loader for checkpoints trained before the time-mask stage."""

    def __init__(
        self,
        hidden_size: int = 64,
        num_layers: int = 2,
        block_len: int = 512,
        block_shift: int = 128,
    ) -> None:
        super().__init__(hidden_size, num_layers, block_len, block_shift)
        del self.frame_mask
        self.frame_decoder = nn.Linear(hidden_size, block_len)

    def forward(self, mic: torch.Tensor, lpb: torch.Tensor) -> torch.Tensor:
        if mic.ndim == 1:
            mic = mic.unsqueeze(0)
        if lpb.ndim == 1:
            lpb = lpb.unsqueeze(0)
        if mic.shape != lpb.shape:
            min_len = min(mic.shape[-1], lpb.shape[-1])
            mic = mic[..., :min_len]
            lpb = lpb[..., :min_len]

        original_len = mic.shape[-1]
        pad = self.block_len - self.block_shift
        mic_pad = F.pad(mic, (pad, pad))
        lpb_pad = F.pad(lpb, (pad, pad))
        mic_frames = mic_pad.unfold(-1, self.block_len, self.block_shift)
        lpb_frames = lpb_pad.unfold(-1, self.block_len, self.block_shift)
        mic_fft = torch.fft.rfft(mic_frames, n=self.block_len)
        lpb_fft = torch.fft.rfft(lpb_frames, n=self.block_len)
        stage1_in = torch.cat((mic_fft.abs(), lpb_fft.abs()), dim=-1)
        mask, _ = self.stage1(stage1_in)
        estimated_frames = torch.fft.irfft(mic_fft * self.mask(mask), n=self.block_len)
        decoded, _ = self.stage2(torch.cat((estimated_frames, lpb_frames), dim=-1))
        out_frames = self.frame_decoder(decoded)
        return self._overlap_add(out_frames, mic_pad.shape[-1], pad, original_len)

    def _overlap_add(self, out_frames: torch.Tensor, padded_len: int, pad: int, original_len: int) -> torch.Tensor:
        out = F.fold(
            out_frames.transpose(1, 2),
            output_size=(1, padded_len),
            kernel_size=(1, self.block_len),
            stride=(1, self.block_shift),
        ).squeeze(2).squeeze(1)
        norm = F.fold(
            torch.ones_like(out_frames).transpose(1, 2),
            output_size=(1, padded_len),
            kernel_size=(1, self.block_len),
            stride=(1, self.block_shift),
        ).squeeze(2).squeeze(1)
        return (out / norm.clamp_min(1.0))[..., pad : pad + original_len].clamp(-1.0, 1.0)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
