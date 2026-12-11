"""Funções de visualização para EDA, acompanhamento de treino e avaliação."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch


def _save_if_needed(fig: plt.Figure, save_path: str | Path | None) -> None:
    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")


def plot_eda_overview(
    metadata_records: list[dict[str, Any]],
    sample_clean: torch.Tensor,
    noisy_examples: dict[str, torch.Tensor],
    sample_rate: int = 16000,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plota distribuição de durações por split, gênero e PSD dos tipos de ruído."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    # 1. Histograma de durações por split
    ax = axes[0]
    for split, color in (("train", "#2563eb"), ("dev", "#16a34a"), ("test", "#ea580c")):
        durs = [r["duration_s"] for r in metadata_records if r["split"] == split]
        if durs:
            ax.hist(durs, bins=25, alpha=0.55, label=f"{split} (n={len(durs)})", color=color)
    ax.set_title("Distribuição de Duração dos Áudios")
    ax.set_xlabel("Duração (s)")
    ax.set_ylabel("Quantidade")
    ax.legend()
    ax.grid(alpha=0.25)

    # 2. Contagem por gênero e split
    ax = axes[1]
    splits = [s for s in ("train", "dev", "test") if any(r["split"] == s for r in metadata_records)]
    x = np.arange(len(splits))
    f_counts = [sum(1 for r in metadata_records if r["split"] == s and r["gender"] == "F") for s in splits]
    m_counts = [sum(1 for r in metadata_records if r["split"] == s and r["gender"] == "M") for s in splits]
    width = 0.35
    ax.bar(x - width / 2, f_counts, width, label="Feminino (F)", color="#db2777")
    ax.bar(x + width / 2, m_counts, width, label="Masculino (M)", color="#0284c7")
    ax.set_xticks(x)
    ax.set_xticklabels(splits)
    ax.set_title("Amostras por Split e Gênero")
    ax.set_ylabel("Áudios")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    # 3. Espectro médio (PSD) da fala limpa vs ruídos misturados
    ax = axes[2]
    freqs = np.fft.rfftfreq(sample_clean.numel(), d=1.0 / sample_rate)
    clean_psd = 20.0 * np.log10(np.abs(np.fft.rfft(sample_clean.numpy())) + 1e-6)
    ax.plot(freqs, clean_psd, label="Limpo (fala)", alpha=0.85, linewidth=1.2, color="#111827")
    for ntype, sig in noisy_examples.items():
        diff = (sig - sample_clean).numpy()
        psd = 20.0 * np.log10(np.abs(np.fft.rfft(diff)) + 1e-6)
        ax.plot(freqs, psd, label=f"Ruído: {ntype}", alpha=0.65, linewidth=0.9)
    ax.set_xlim(0, sample_rate / 2)
    ax.set_title("Espectro de Frequência (Fala vs Ruídos)")
    ax.set_xlabel("Frequência (Hz)")
    ax.set_ylabel("Magnitude (dB)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    _save_if_needed(fig, save_path)
    return fig


def plot_training_curves(
    history: list[dict[str, float]],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plota evolução de Loss (total e componentes) e métricas de validação por época."""
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    # 1. Train vs Val Total Loss
    ax = axes[0]
    ax.plot(epochs, [h["train_loss"] for h in history], marker="o", label="Train Loss")
    ax.plot(epochs, [h["val_loss"] for h in history], marker="s", label="Val Loss")
    ax.set_title("Loss Total por Época")
    ax.set_xlabel("Época")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(alpha=0.3)

    # 2. Componentes da Loss (Validação)
    ax = axes[1]
    ax.plot(epochs, [h["val_wav_l1"] for h in history], marker="o", label="Wav L1")
    ax.plot(epochs, [h["val_mr_stft"] for h in history], marker="s", label="Multi-Res STFT")
    ax.set_title("Componentes da Loss (Val)")
    ax.set_xlabel("Época")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(alpha=0.3)

    # 3. Métricas de Validação (ΔSI-SDR e ΔSNR)
    ax = axes[2]
    ax.plot(epochs, [h["val_delta_sisdr"] for h in history], marker="o", label="ΔSI-SDR (dB)")
    ax.plot(epochs, [h["val_delta_snr"] for h in history], marker="s", label="ΔSNR (dB)")
    ax.set_title("Ganho de Qualidade na Validação")
    ax.set_xlabel("Época")
    ax.set_ylabel("Ganho (dB)")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    _save_if_needed(fig, save_path)
    return fig


def plot_snr_sweep(
    sweep_summary: list[dict[str, float]],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Compara Ruidoso vs Denoised em diferentes níveis fixos de SNR de entrada."""
    snrs = [r["target_snr"] for r in sweep_summary]
    has_stoi = "stoi_out" in sweep_summary[0]
    has_pesq = "pesq_out" in sweep_summary[0]

    n_cols = 2 + int(has_stoi) + int(has_pesq)
    fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 4.3))

    def _plot_pair(ax: plt.Axes, key_in: str, key_out: str, title: str, ylabel: str) -> None:
        ax.plot(snrs, [r[key_in] for r in sweep_summary], "--o", label="Ruidoso (Antes)", color="#dc2626")
        ax.plot(snrs, [r[key_out] for r in sweep_summary], "-s", label="Denoised (Depois)", color="#16a34a")
        ax.set_title(title)
        ax.set_xlabel("SNR de Entrada (dB)")
        ax.set_ylabel(ylabel)
        ax.set_xticks(snrs)
        ax.legend()
        ax.grid(alpha=0.3)

    idx = 0
    _plot_pair(axes[idx], "sisdr_in", "sisdr_out", "SI-SDR vs SNR de Entrada", "SI-SDR (dB)")
    idx += 1
    _plot_pair(axes[idx], "lsd_in", "lsd_out", "Log-Spectral Distance (menor = melhor)", "LSD (dB)")
    idx += 1
    if has_stoi:
        _plot_pair(axes[idx], "stoi_in", "stoi_out", "STOI (Inteligibilidade)", "STOI")
        idx += 1
    if has_pesq:
        _plot_pair(axes[idx], "pesq_in", "pesq_out", "PESQ (Qualidade Perceptual)", "PESQ")

    fig.tight_layout()
    _save_if_needed(fig, save_path)
    return fig


def plot_noise_type_comparison(
    records: list[dict[str, Any]],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Gráfico de barras com ganho médio ΔSI-SDR e ΔSNR por tipo de ruído."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        grouped[str(r.get("noise_type", "desconhecido"))].append(r)

    noise_names = sorted(grouped.keys())
    delta_sisdr = [np.mean([x["delta_sisdr"] for x in grouped[k]]) for k in noise_names]
    delta_snr = [np.mean([x["delta_snr"] for x in grouped[k]]) for k in noise_names]

    x = np.arange(len(noise_names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars1 = ax.bar(x - width / 2, delta_sisdr, width, label="ΔSI-SDR (dB)", color="#2563eb")
    bars2 = ax.bar(x + width / 2, delta_snr, width, label="ΔSNR (dB)", color="#16a34a")

    ax.bar_label(bars1, fmt="%.2f", padding=3, fontsize=9)
    ax.bar_label(bars2, fmt="%.2f", padding=3, fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(noise_names)
    ax.set_title("Ganho Médio por Tipo de Ruído (Test)")
    ax.set_ylabel("Melhoria (dB)")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    _save_if_needed(fig, save_path)
    return fig


def plot_gender_boxplot(
    records: list[dict[str, Any]],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Boxplot de ΔSI-SDR separado por gênero do locutor (F vs M)."""
    f_vals = [r["delta_sisdr"] for r in records if r.get("gender") == "F"]
    m_vals = [r["delta_sisdr"] for r in records if r.get("gender") == "M"]

    data = []
    labels = []
    if f_vals:
        data.append(f_vals)
        labels.append(f"Feminino (F, n={len(f_vals)})")
    if m_vals:
        data.append(m_vals)
        labels.append(f"Masculino (M, n={len(m_vals)})")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.boxplot(data, patch_artist=True)
    ax.set_xticklabels(labels)
    ax.set_title("Distribuição de ΔSI-SDR por Gênero do Locutor (Test)")
    ax.set_ylabel("ΔSI-SDR (dB)")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    _save_if_needed(fig, save_path)
    return fig


def _spec_db(wav: torch.Tensor, n_fft: int = 512, hop_length: int = 128) -> np.ndarray:
    win = torch.hann_window(n_fft)
    stft = torch.stft(wav.cpu().float(), n_fft=n_fft, hop_length=hop_length, win_length=n_fft, window=win, return_complex=True)
    return 20.0 * np.log10(stft.abs().numpy() + 1e-6)


def plot_audio_triplet(
    clean: torch.Tensor,
    noisy: torch.Tensor,
    denoised: torch.Tensor,
    mask: torch.Tensor | None = None,
    sample_rate: int = 16000,
    title_prefix: str = "",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plota waveforms, espectrogramas (Limpo, Ruidoso, Denoised) e erro/máscara."""
    clean_np = clean.detach().cpu().numpy()
    noisy_np = noisy.detach().cpu().numpy()
    denoised_np = denoised.detach().cpu().numpy()
    t_axis = np.arange(clean_np.shape[0]) / float(sample_rate)

    spec_clean = _spec_db(clean)
    spec_noisy = _spec_db(noisy)
    spec_denoised = _spec_db(denoised)
    spec_err = np.abs(spec_clean - spec_denoised)

    n_cols = 4 if mask is not None else 4
    fig, axes = plt.subplots(2, n_cols, figsize=(18, 7.5))

    # Linha 1: Waveforms
    pairs = [
        (clean_np, f"{title_prefix}Limpo (Referência)", "#16a34a"),
        (noisy_np, f"{title_prefix}Ruidoso (Entrada)", "#dc2626"),
        (denoised_np, f"{title_prefix}Denoised (Saída)", "#2563eb"),
        (clean_np - denoised_np, "Erro Residual (Limpo - Denoised)", "#6b7280"),
    ]
    for col, (sig, title, color) in enumerate(pairs):
        axes[0, col].plot(t_axis, sig, linewidth=0.6, color=color)
        axes[0, col].set_title(title)
        axes[0, col].set_xlabel("Tempo (s)")
        axes[0, col].set_ylim(-1.05, 1.05)
        axes[0, col].grid(alpha=0.25)
    axes[0, 0].set_ylabel("Amplitude")

    # Linha 2: Espectrogramas (dB) e Máscara (ou Erro)
    vmin = min(spec_clean.min(), spec_noisy.min())
    vmax = max(spec_clean.max(), spec_noisy.max())
    specs = [
        (spec_clean, "Espectrograma Limpo (dB)", "magma", vmin, vmax),
        (spec_noisy, "Espectrograma Ruidoso (dB)", "magma", vmin, vmax),
        (spec_denoised, "Espectrograma Denoised (dB)", "magma", vmin, vmax),
    ]
    for col, (sp, title, cmap, lo, hi) in enumerate(specs):
        im = axes[1, col].imshow(
            sp, origin="lower", aspect="auto", cmap=cmap, vmin=lo, vmax=hi,
            extent=[0, t_axis[-1], 0, sample_rate / 2000.0]
        )
        axes[1, col].set_title(title)
        axes[1, col].set_xlabel("Tempo (s)")
        fig.colorbar(im, ax=axes[1, col], fraction=0.046, pad=0.04)
    axes[1, 0].set_ylabel("Frequência (kHz)")

    if mask is not None:
        mask_np = mask.detach().cpu().numpy()
        im4 = axes[1, 3].imshow(
            mask_np, origin="lower", aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0,
            extent=[0, t_axis[-1], 0, sample_rate / 2000.0]
        )
        axes[1, 3].set_title("Máscara Predita pela U-Net")
    else:
        im4 = axes[1, 3].imshow(
            spec_err, origin="lower", aspect="auto", cmap="inferno",
            extent=[0, t_axis[-1], 0, sample_rate / 2000.0]
        )
        axes[1, 3].set_title("Erro Espectral Absoluto (dB)")
    axes[1, 3].set_xlabel("Tempo (s)")
    fig.colorbar(im4, ax=axes[1, 3], fraction=0.046, pad=0.04)

    fig.tight_layout()
    _save_if_needed(fig, save_path)
    return fig


def plot_sisdr_scatter(
    records: list[dict[str, Any]],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Dispersão de SI-SDR de entrada vs. saída colorido por tipo de ruído."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        grouped[str(r.get("noise_type", "desconhecido"))].append(r)

    palette = {
        "brown": "#b45309",
        "hum": "#7c3aed",
        "pink": "#db2777",
        "white": "#0284c7",
    }

    all_x = [float(r["sisdr_in"]) for r in records]
    all_y = [float(r["sisdr_out"]) for r in records]
    all_d = [float(r["delta_sisdr"]) for r in records]

    x_min = min(all_x) - 1.5
    x_max = max(all_x) + 1.5
    y_min = min(min(all_x), min(all_y)) - 1.5
    y_max = max(all_y) + 2.0

    fig, ax = plt.subplots(figsize=(8.5, 6.0))
    ax.fill_between(
        [x_min, x_max],
        y_min,
        [x_min, x_max],
        color="#ef4444",
        alpha=0.05,
        zorder=0,
    )

    for nt in sorted(grouped.keys()):
        sub = grouped[nt]
        xs = [float(r["sisdr_in"]) for r in sub]
        ys = [float(r["sisdr_out"]) for r in sub]
        mean_d = float(np.mean([float(r["delta_sisdr"]) for r in sub]))
        ax.scatter(
            xs,
            ys,
            s=18,
            alpha=0.55,
            edgecolors="none",
            color=palette.get(nt, "#475569"),
            label=f"{nt} (Δ = {mean_d:+.2f} dB)",
            zorder=2,
        )

    ax.plot(
        [x_min, x_max],
        [x_min, x_max],
        linestyle="--",
        color="#111827",
        linewidth=1.5,
        alpha=0.85,
        label="Sem ganho (y = x)",
        zorder=3,
    )

    n_total = len(all_d)
    n_improved = sum(1 for d in all_d if d > 0.0)
    pct_improved = 100.0 * n_improved / max(1, n_total)
    mean_delta = float(np.mean(all_d))
    stats_text = (
        f"Amostras melhoradas: {n_improved}/{n_total} ({pct_improved:.1f}%)\n"
        f"ΔSI-SDR médio: {mean_delta:+.2f} dB"
    )
    ax.text(
        0.97,
        0.05,
        stats_text,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9.5,
        bbox={
            "boxstyle": "round,pad=0.45",
            "facecolor": "#ffffff",
            "edgecolor": "#cbd5e1",
            "alpha": 0.95,
        },
        zorder=4,
    )

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_title("SI-SDR de Entrada vs. Saída no Conjunto de Teste", fontsize=12, fontweight="bold")
    ax.set_xlabel("SI-SDR de Entrada — Ruidoso (dB)")
    ax.set_ylabel("SI-SDR de Saída — Denoised (dB)")
    ax.legend(loc="upper left", frameon=True, fontsize=9)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    _save_if_needed(fig, save_path)
    return fig


def plot_architecture_diagram(
    n_fft: int = 512,
    hop_length: int = 128,
    base_channels: int = 32,
    depth: int = 4,
    n_params: int | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Gera um diagrama limpo da arquitetura STFTUNetDenoiser para slides e relatório."""
    fig, ax = plt.subplots(figsize=(16, 7.6))
    ax.set_xlim(0.0, 20.2)
    ax.set_ylim(0.0, 10.2)
    ax.axis("off")

    def _box(
        x: float,
        y: float,
        w: float,
        h: float,
        text: str,
        fc: str,
        ec: str,
        fontsize: float = 9.0,
        bold: bool = False,
        lw: float = 1.6,
    ) -> None:
        patch = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            zorder=3,
        )
        ax.add_patch(patch)
        ax.text(
            x + w / 2.0,
            y + h / 2.0,
            text,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight="bold" if bold else "normal",
            color="#0f172a",
            zorder=4,
        )

    def _arrow(
        p0: tuple[float, float],
        p1: tuple[float, float],
        color: str = "#334155",
        ls: str = "-",
        lw: float = 1.6,
    ) -> None:
        ax.annotate(
            "",
            xy=p1,
            xytext=p0,
            arrowprops={
                "arrowstyle": "-|>,head_length=0.55,head_width=0.32",
                "color": color,
                "lw": lw,
                "linestyle": ls,
                "shrinkA": 0,
                "shrinkB": 0,
            },
            zorder=2,
        )

    def _polyline_arrow(
        pts: list[tuple[float, float]],
        color: str = "#334155",
        ls: str = "-",
        lw: float = 1.5,
    ) -> None:
        xs = [p[0] for p in pts[:-1]]
        ys = [p[1] for p in pts[:-1]]
        if len(pts) >= 2:
            ax.plot(xs, ys, color=color, linestyle=ls, linewidth=lw, zorder=2)
            _arrow(pts[-2], pts[-1], color=color, ls=ls, lw=lw)

    # Título e subtítulo
    ax.text(
        10.1,
        9.75,
        "Arquitetura STFTUNetDenoiser — U-Net 2D no Domínio STFT",
        ha="center",
        va="center",
        fontsize=15,
        fontweight="bold",
        color="#0f172a",
    )
    params_str = f"  •  {n_params:,} parâmetros".replace(",", ".") if n_params is not None else ""
    ax.text(
        10.1,
        9.25,
        f"STFT (n_fft={n_fft}, hop={hop_length}, Hann)  •  base_channels={base_channels}, depth={depth}{params_str}",
        ha="center",
        va="center",
        fontsize=10,
        color="#475569",
    )

    # Entrada e STFT
    _box(0.25, 4.65, 2.0, 1.25, "Áudio Ruidoso\n(1D, 16 kHz)\n(B, T)", "#fef2f2", "#dc2626", bold=True)
    _arrow((2.25, 5.275), (2.75, 5.275))
    _box(2.75, 4.65, 1.65, 1.25, "STFT\n(Complexa)\n(B, F, K)", "#f1f5f9", "#475569", bold=True)

    # Ramo superior: Magnitude -> log1p -> U-Net
    _polyline_arrow([(3.575, 5.90), (3.575, 7.74), (4.65, 7.74)], color="#2563eb")
    ax.text(3.75, 6.85, "|X|", fontsize=9.5, fontweight="bold", color="#2563eb", ha="left")
    _box(4.65, 7.19, 1.65, 1.10, "Magnitude\nlog(1 + |X|)\n(B, 1, F, K)", "#eff6ff", "#2563eb")
    _arrow((6.30, 7.74), (7.00, 7.74), color="#2563eb")

    # Container U-Net 2D
    unet_bg = mpatches.FancyBboxPatch(
        (6.70, 2.05),
        7.60,
        6.75,
        boxstyle="round,pad=0.06,rounding_size=0.18",
        facecolor="#f8fafc",
        edgecolor="#94a3b8",
        linestyle="--",
        linewidth=1.4,
        zorder=1,
    )
    ax.add_patch(unet_bg)
    ax.text(
        10.50,
        8.50,
        "U-Net 2D (Encoder – Bottleneck – Decoder)",
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color="#1e293b",
        zorder=2,
    )

    # Blocos Encoder e Decoder (4 níveis)
    level_ys = [7.35, 6.15, 4.95, 3.75]
    channels = [base_channels * (2**i) for i in range(4)]
    for idx, (y_pos, ch) in enumerate(zip(level_ys, channels), start=1):
        _box(7.00, y_pos, 2.00, 0.78, f"Enc {idx} ({ch} ch)\nConvBlock", "#dbeafe", "#2563eb", fontsize=8.8)
        _box(12.00, y_pos, 2.00, 0.78, f"Dec {idx} ({ch} ch)\nConvBlock", "#dcfce7", "#16a34a", fontsize=8.8)

        # Skip connection
        cy = y_pos + 0.39
        _arrow((9.00, cy), (12.00, cy), color="#0284c7", ls="--", lw=1.35)
        if idx == 1:
            ax.text(10.50, cy + 0.16, "skip (concat)", ha="center", va="bottom", fontsize=8.2, color="#0369a1")

        # Setas entre níveis
        if idx < 4:
            next_top = level_ys[idx] + 0.78
            _arrow((8.00, y_pos), (8.00, next_top), color="#2563eb", lw=1.4)
            ax.text(8.16, (y_pos + next_top) / 2.0, "↓2×", ha="left", va="center", fontsize=8.0, color="#1d4ed8")
            _arrow((13.00, next_top), (13.00, y_pos), color="#16a34a", lw=1.4)
            ax.text(13.16, (y_pos + next_top) / 2.0, "↑2×", ha="left", va="center", fontsize=8.0, color="#15803d")

    # Bottleneck
    bn_ch = base_channels * (2**depth)
    _box(9.45, 2.30, 2.10, 0.82, f"Bottleneck ({bn_ch} ch)\nConvBlock", "#e0e7ff", "#4f46e5", fontsize=8.8, bold=True)
    _polyline_arrow([(8.00, 3.75), (8.00, 2.71), (9.45, 2.71)], color="#4f46e5", lw=1.5)
    ax.text(8.16, 3.30, "↓2×", ha="left", va="center", fontsize=8.0, color="#4338ca")
    _polyline_arrow([(11.55, 2.71), (13.00, 2.71), (13.00, 3.75)], color="#16a34a", lw=1.5)
    ax.text(13.16, 3.30, "↑2×", ha="left", va="center", fontsize=8.0, color="#15803d")

    # Cabeça de máscara e reconstrução
    _arrow((14.00, 7.74), (14.70, 7.74), color="#7c3aed")
    _box(14.70, 7.19, 1.75, 1.10, "Conv 1×1\n+ Sigmoid\nMáscara M ∈ [0,1]", "#f5f3ff", "#7c3aed", fontsize=8.6)
    _arrow((15.575, 7.19), (15.575, 5.87), color="#7c3aed")
    ax.text(15.72, 6.55, "M", fontsize=9.5, fontweight="bold", color="#7c3aed", ha="left")

    _box(14.70, 4.65, 1.75, 1.22, "Aplicar Máscara\n" + r"$|\hat{X}| = M \cdot |X|$", "#fffbeb", "#d97706", fontsize=8.8, bold=True)
    _arrow((16.45, 5.26), (16.85, 5.26), color="#334155")
    _box(16.85, 4.65, 1.25, 1.22, "iSTFT\n" + r"$(|\hat{X}| \cdot \mathrm{Fase})$", "#f1f5f9", "#475569", fontsize=8.6, bold=True)
    _arrow((18.10, 5.26), (18.45, 5.26), color="#16a34a")
    _box(18.45, 4.65, 1.55, 1.22, "Áudio Limpo\nDenoised\n(B, T)", "#ecfdf5", "#16a34a", fontsize=8.8, bold=True)

    # Bypass de Magnitude |X| (faixa inferior 1)
    _polyline_arrow([(3.90, 4.65), (3.90, 1.48), (15.575, 1.48), (15.575, 4.65)], color="#d97706", ls="-", lw=1.45)
    ax.text(
        10.50,
        1.60,
        "Bypass de Magnitude |X|",
        ha="center",
        va="bottom",
        fontsize=8.8,
        fontweight="bold",
        color="#b45309",
    )

    # Bypass de Fase (faixa inferior 2)
    _polyline_arrow([(3.25, 4.65), (3.25, 0.90), (17.475, 0.90), (17.475, 4.65)], color="#64748b", ls="--", lw=1.45)
    ax.text(
        10.50,
        1.02,
        "Bypass de Fase Ruidosa (X / |X|)",
        ha="center",
        va="bottom",
        fontsize=8.8,
        color="#475569",
    )

    # Rodapé explicativo
    ax.text(
        10.1,
        0.28,
        "ConvBlock = 2 × (Conv2d 3×3 + GroupNorm + SiLU)   |   ↓2× = MaxPool2d(2)   |   ↑2× = ConvTranspose2d(2)   |   Loss = 10·L1 + MR-STFT − 0,05·SI-SDR",
        ha="center",
        va="center",
        fontsize=8.6,
        color="#475569",
    )

    fig.tight_layout()
    _save_if_needed(fig, save_path)
    return fig
