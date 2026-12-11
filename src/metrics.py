"""Métricas objetivas e perceptuais para avaliação de Audio Denoising."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from .losses import si_sdr

try:
    from pystoi import stoi as _pystoi_fn
except ImportError:
    _pystoi_fn = None

try:
    from pesq import pesq as _pesq_fn
except ImportError:
    _pesq_fn = None


def check_optional_metrics() -> dict[str, bool]:
    """Informa se bibliotecas opcionais (pystoi, pesq) estão instaladas."""
    return {
        "stoi": _pystoi_fn is not None,
        "pesq": _pesq_fn is not None,
    }


def compute_snr(est: torch.Tensor, ref: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Calcula SNR em dB entre sinal estimado e sinal de referência."""
    noise = est - ref
    sig_pow = (ref**2).sum(dim=-1).clamp_min(eps)
    noise_pow = (noise**2).sum(dim=-1).clamp_min(eps)
    return 10.0 * torch.log10(sig_pow / noise_pow)


def compute_lsd(
    est: torch.Tensor,
    ref: torch.Tensor,
    n_fft: int = 512,
    hop_length: int = 128,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Calcula a Log-Spectral Distance (LSD) em dB (menor é melhor)."""
    win = torch.hann_window(n_fft, device=est.device, dtype=torch.float32)
    est_stft = torch.stft(
        est.float(), n_fft=n_fft, hop_length=hop_length, win_length=n_fft, window=win, return_complex=True
    )
    ref_stft = torch.stft(
        ref.float(), n_fft=n_fft, hop_length=hop_length, win_length=n_fft, window=win, return_complex=True
    )

    est_log = torch.log10(est_stft.abs().pow(2).clamp_min(eps))
    ref_log = torch.log10(ref_stft.abs().pow(2).clamp_min(eps))
    freq_rms = torch.sqrt(((ref_log - est_log) ** 2).mean(dim=-2).clamp_min(eps))
    return freq_rms.mean(dim=-1)


def _safe_stoi(ref_np: np.ndarray, est_np: np.ndarray, sr: int) -> float | None:
    if _pystoi_fn is None:
        return None
    try:
        return float(_pystoi_fn(ref_np, est_np, sr, extended=False))
    except Exception:
        return None


def _safe_pesq(ref_np: np.ndarray, est_np: np.ndarray, sr: int) -> float | None:
    if _pesq_fn is None:
        return None
    try:
        return float(_pesq_fn(sr, ref_np, est_np, "wb"))
    except Exception:
        return None


def evaluate_batch_metrics(
    denoised: torch.Tensor,
    noisy: torch.Tensor,
    clean: torch.Tensor,
    lengths: torch.Tensor | None = None,
    meta: dict[str, Any] | None = None,
    sample_rate: int = 16000,
    compute_perceptual: bool = True,
) -> list[dict[str, Any]]:
    """Calcula métricas Antes (noisy) e Depois (denoised) para cada amostra do batch."""
    batch_size = clean.shape[0]
    records: list[dict[str, Any]] = []

    for i in range(batch_size):
        length = int(lengths[i].item()) if lengths is not None else clean.shape[-1]
        c = clean[i, :length].detach().cpu().float()
        n = noisy[i, :length].detach().cpu().float()
        d = denoised[i, :length].detach().cpu().float()

        snr_in = float(compute_snr(n, c).item())
        snr_out = float(compute_snr(d, c).item())
        sisdr_in = float(si_sdr(n, c).item())
        sisdr_out = float(si_sdr(d, c).item())
        lsd_in = float(compute_lsd(n.unsqueeze(0), c.unsqueeze(0)).item())
        lsd_out = float(compute_lsd(d.unsqueeze(0), c.unsqueeze(0)).item())

        row: dict[str, Any] = {
            "snr_in": snr_in,
            "snr_out": snr_out,
            "delta_snr": snr_out - snr_in,
            "sisdr_in": sisdr_in,
            "sisdr_out": sisdr_out,
            "delta_sisdr": sisdr_out - sisdr_in,
            "lsd_in": lsd_in,
            "lsd_out": lsd_out,
            "delta_lsd": lsd_out - lsd_in,
        }

        if compute_perceptual:
            c_np = c.numpy()
            n_np = n.numpy()
            d_np = d.numpy()
            stoi_in = _safe_stoi(c_np, n_np, sample_rate)
            stoi_out = _safe_stoi(c_np, d_np, sample_rate)
            pesq_in = _safe_pesq(c_np, n_np, sample_rate)
            pesq_out = _safe_pesq(c_np, d_np, sample_rate)
            if stoi_in is not None and stoi_out is not None:
                row["stoi_in"] = stoi_in
                row["stoi_out"] = stoi_out
                row["delta_stoi"] = stoi_out - stoi_in
            if pesq_in is not None and pesq_out is not None:
                row["pesq_in"] = pesq_in
                row["pesq_out"] = pesq_out
                row["delta_pesq"] = pesq_out - pesq_in

        if meta is not None:
            for key in ("snr_db", "noise_type", "speaker", "speaker_id", "gender", "wav_name"):
                if key in meta:
                    row[key] = meta[key][i]

        records.append(row)

    return records
