"""Funções de perda para Audio Denoising (Waveform L1, Multi-Resolution STFT e SI-SDR)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def si_sdr(est: torch.Tensor, ref: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Calcula o Scale-Invariant Signal-to-Distortion Ratio (dB) por amostra."""
    est_zm = est - est.mean(dim=-1, keepdim=True)
    ref_zm = ref - ref.mean(dim=-1, keepdim=True)

    dot = (est_zm * ref_zm).sum(dim=-1, keepdim=True)
    ref_energy = (ref_zm**2).sum(dim=-1, keepdim=True).clamp_min(eps)
    proj = (dot / ref_energy) * ref_zm
    noise = est_zm - proj

    ratio = (proj**2).sum(dim=-1).clamp_min(eps) / (noise**2).sum(dim=-1).clamp_min(eps)
    return 10.0 * torch.log10(ratio)


class MultiResolutionSTFTLoss(nn.Module):
    """Combina Spectral Convergence e Log-Magnitude L1 em múltiplas resoluções STFT."""

    def __init__(
        self,
        fft_sizes: tuple[int, ...] = (256, 512, 1024),
        hop_sizes: tuple[int, ...] = (64, 128, 256),
        win_lengths: tuple[int, ...] = (256, 512, 1024),
    ) -> None:
        super().__init__()
        self.fft_sizes = fft_sizes
        self.hop_sizes = hop_sizes
        self.win_lengths = win_lengths
        for i, win_len in enumerate(win_lengths):
            self.register_buffer(f"window_{i}", torch.hann_window(win_len))

    def forward(self, est: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        total = est.new_tensor(0.0)
        for i, (n_fft, hop, win_len) in enumerate(
            zip(self.fft_sizes, self.hop_sizes, self.win_lengths)
        ):
            win = getattr(self, f"window_{i}").float()
            est_mag = torch.stft(
                est.float(), n_fft=n_fft, hop_length=hop, win_length=win_len, window=win, return_complex=True
            ).abs()
            ref_mag = torch.stft(
                ref.float(), n_fft=n_fft, hop_length=hop, win_length=win_len, window=win, return_complex=True
            ).abs()

            sc_loss = torch.linalg.norm(ref_mag - est_mag, dim=(-2, -1)) / (
                torch.linalg.norm(ref_mag, dim=(-2, -1)).clamp_min(1e-7)
            )
            log_loss = F.l1_loss(
                torch.log(est_mag.clamp_min(1e-7)),
                torch.log(ref_mag.clamp_min(1e-7)),
            )
            total = total + sc_loss.mean() + log_loss

        return total / float(len(self.fft_sizes))


class DenoiserLoss(nn.Module):
    """Perda composta: L1 no tempo + Multi-Resolution STFT + SI-SDR negativo."""

    def __init__(
        self,
        wav_weight: float = 10.0,
        stft_weight: float = 1.0,
        sisdr_weight: float = 0.05,
    ) -> None:
        super().__init__()
        self.wav_weight = wav_weight
        self.stft_weight = stft_weight
        self.sisdr_weight = sisdr_weight
        self.mr_stft = MultiResolutionSTFTLoss()

    def forward(
        self, est: torch.Tensor, ref: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, float]]:
        wav_l1 = F.l1_loss(est.float(), ref.float())
        stft_l = self.mr_stft(est, ref)
        sisdr_val = si_sdr(est.float(), ref.float()).mean()
        sisdr_loss = -sisdr_val

        total = (
            self.wav_weight * wav_l1
            + self.stft_weight * stft_l
            + self.sisdr_weight * sisdr_loss
        )
        details = {
            "total": float(total.item()),
            "wav_l1": float(wav_l1.item()),
            "mr_stft": float(stft_l.item()),
            "sisdr": float(sisdr_val.item()),
        }
        return total, details
