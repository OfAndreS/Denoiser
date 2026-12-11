"""Modelo U-Net 2D no domínio STFT para Audio Denoising."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ConvBlock(nn.Module):
    """Bloco convolucional duplo com GroupNorm e SiLU."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        groups = min(8, out_ch)
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class STFTUNetDenoiser(nn.Module):
    """U-Net 2D que estima uma máscara suave (IRM) sobre a magnitude da STFT."""

    def __init__(
        self,
        n_fft: int = 512,
        hop_length: int = 128,
        win_length: int = 512,
        base_channels: int = 32,
        depth: int = 4,
    ) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.depth = depth
        self.register_buffer("window", torch.hann_window(win_length))

        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()
        in_ch = 1
        channels: list[int] = []
        for i in range(depth):
            out_ch = base_channels * (2**i)
            self.encoders.append(_ConvBlock(in_ch, out_ch))
            self.pools.append(nn.MaxPool2d(kernel_size=2, stride=2))
            channels.append(out_ch)
            in_ch = out_ch

        self.bottleneck = _ConvBlock(in_ch, in_ch * 2)

        self.upconvs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        cur_ch = in_ch * 2
        for skip_ch in reversed(channels):
            self.upconvs.append(
                nn.ConvTranspose2d(cur_ch, skip_ch, kernel_size=2, stride=2)
            )
            self.decoders.append(_ConvBlock(skip_ch * 2, skip_ch))
            cur_ch = skip_ch

        self.mask_head = nn.Sequential(
            nn.Conv2d(cur_ch, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def _compute_stft(self, wav: torch.Tensor) -> torch.Tensor:
        # Force float32 para estabilidade numérica quando usado com torch.amp
        return torch.stft(
            wav.float(),
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window.float(),
            return_complex=True,
            center=True,
        )

    def _compute_istft(self, stft_tensor: torch.Tensor, length: int) -> torch.Tensor:
        return torch.istft(
            stft_tensor,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window.float(),
            length=length,
            center=True,
        )

    def _predict_mask(self, log_mag: torch.Tensor) -> torch.Tensor:
        # log_mag: (B, 1, F, T) -> garante divisibilidade por 2**depth
        factor = 2**self.depth
        _, _, freq_bins, time_frames = log_mag.shape
        pad_f = (factor - freq_bins % factor) % factor
        pad_t = (factor - time_frames % factor) % factor
        x = F.pad(log_mag, (0, pad_t, 0, pad_f), mode="reflect")

        skips: list[torch.Tensor] = []
        for enc, pool in zip(self.encoders, self.pools):
            x = enc(x)
            skips.append(x)
            x = pool(x)

        x = self.bottleneck(x)

        for up, dec, skip in zip(self.upconvs, self.decoders, reversed(skips)):
            x = up(x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = dec(torch.cat([x, skip], dim=1))

        mask = self.mask_head(x)
        return mask[:, :, :freq_bins, :time_frames]

    def forward_with_details(self, noisy_wav: torch.Tensor) -> dict[str, torch.Tensor]:
        """Executa o forward completo retornando áudio limpo, máscara e magnitudes."""
        orig_len = noisy_wav.shape[-1]
        stft_noisy = self._compute_stft(noisy_wav)
        noisy_mag = stft_noisy.abs()
        phase = stft_noisy / noisy_mag.clamp_min(1e-8)

        log_mag = torch.log1p(noisy_mag).unsqueeze(1)
        mask = self._predict_mask(log_mag).squeeze(1)

        est_mag = mask * noisy_mag
        est_stft = est_mag * phase
        denoised_wav = self._compute_istft(est_stft, length=orig_len)

        return {
            "denoised": denoised_wav,
            "mask": mask,
            "noisy_mag": noisy_mag,
            "est_mag": est_mag,
        }

    def forward(self, noisy_wav: torch.Tensor) -> torch.Tensor:
        """Retorna o tensor de áudio filtrado `(B, T)`."""
        return self.forward_with_details(noisy_wav)["denoised"]
