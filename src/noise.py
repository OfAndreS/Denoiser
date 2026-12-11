"""Geradores de ruído sintético e mistura controlada por SNR."""

from __future__ import annotations

import torch

NOISE_TYPES: tuple[str, ...] = ("white", "pink", "brown", "hum")


def _colored_noise(
    length: int,
    exponent: float,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Gera ruído colorido com densidade espectral proporcional a 1 / f^exponent."""
    white = torch.randn(length, generator=generator)
    spectrum = torch.fft.rfft(white)
    freqs = torch.fft.rfftfreq(length, d=1.0 / 16000.0)
    scale = torch.ones_like(freqs)
    scale[1:] = freqs[1:].pow(-exponent / 2.0)
    scale[0] = 0.0
    colored = torch.fft.irfft(spectrum * scale, n=length)
    std = colored.std().clamp_min(1e-8)
    return colored / std


def generate_noise(
    length: int,
    noise_type: str = "white",
    sample_rate: int = 16000,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Gera um sinal de ruído 1D de comprimento `length` e desvio padrão unitário."""
    if noise_type == "white":
        noise = torch.randn(length, generator=generator)
    elif noise_type == "pink":
        noise = _colored_noise(length, exponent=1.0, generator=generator)
    elif noise_type == "brown":
        noise = _colored_noise(length, exponent=2.0, generator=generator)
    elif noise_type == "hum":
        t = torch.arange(length, dtype=torch.float32) / float(sample_rate)
        phase = float(torch.rand(1, generator=generator).item() * 2.0 * torch.pi)
        base_freq = 60.0
        hum = (
            torch.sin(2.0 * torch.pi * base_freq * t + phase)
            + 0.5 * torch.sin(2.0 * torch.pi * 2.0 * base_freq * t + phase)
            + 0.25 * torch.sin(2.0 * torch.pi * 3.0 * base_freq * t + phase)
        )
        background = 0.35 * torch.randn(length, generator=generator)
        noise = hum + background
    else:
        valid = ", ".join(NOISE_TYPES)
        raise ValueError(f"Tipo de ruído inválido '{noise_type}'. Use um de: {valid}.")

    noise = noise - noise.mean()
    return noise / noise.std().clamp_min(1e-8)


def mix_at_snr(
    clean: torch.Tensor,
    noise: torch.Tensor,
    snr_db: float,
    max_peak: float = 0.99,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mistura sinal limpo e ruído no SNR desejado, evitando clipping.

    Retorna `(noisy, clean_scaled)` na mesma escala relativa.
    """
    clean_rms = clean.pow(2).mean().sqrt().clamp_min(1e-8)
    noise_rms = noise.pow(2).mean().sqrt().clamp_min(1e-8)
    target_noise_rms = clean_rms / (10.0 ** (snr_db / 20.0))
    scaled_noise = noise * (target_noise_rms / noise_rms)
    noisy = clean + scaled_noise

    peak = max(float(noisy.abs().max().item()), float(clean.abs().max().item()))
    if peak > max_peak:
        factor = max_peak / peak
        noisy = noisy * factor
        clean = clean * factor

    return noisy, clean
