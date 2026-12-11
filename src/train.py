"""Ponto de entrada CLI para treino e avaliação do Audio Denoiser (local ou Slurm/NPAD)."""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import os
import sys
import time
import wave
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import (
    SAMPLE_RATE,
    CetucDenoiserDataset,
    pad_collate_fn,
    scan_cetuc_metadata,
)
from src.extract import extract_cetuc
from src.losses import DenoiserLoss
from src.metrics import check_optional_metrics, evaluate_batch_metrics
from src.model import STFTUNetDenoiser
from src.noise import NOISE_TYPES, generate_noise, mix_at_snr
from src.plots import (
    plot_architecture_diagram,
    plot_audio_triplet,
    plot_eda_overview,
    plot_gender_boxplot,
    plot_noise_type_comparison,
    plot_sisdr_scatter,
    plot_snr_sweep,
    plot_training_curves,
)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Treino e avaliação do STFTUNetDenoiser (CETUC) para execução local ou Slurm."
    )
    parser.add_argument(
        "--data-mode",
        choices=("sample", "medium", "full"),
        default="sample",
        help="Modo de extração/uso do CETUC ('sample', 'medium' ou 'full').",
    )
    parser.add_argument(
        "--cetuc-root",
        type=Path,
        default=Path("data/cetuc/data"),
        help="Diretório contendo train/, dev/ e test/ com os .tar.gz do CETUC.",
    )
    parser.add_argument(
        "--extracted-base",
        type=Path,
        default=Path("data"),
        help="Pasta base onde será criado cetuc_sample/, cetuc_medium/ ou cetuc_full/.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output"),
        help="Diretório de saída (padrão: output).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--segment-seconds", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=1,
        help="Batch size na avaliação do test (padrão: 1 para evitar zero-padding no GroupNorm).",
    )
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=1,
        help="Passos de acumulação de gradiente (útil em GPUs com pouca VRAM).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Workers do DataLoader (padrão: detectado via SLURM_CPUS_PER_TASK ou 4).",
    )
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Número de épocas (padrão: 8 sample, 20 medium, 15 full).",
    )
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--snr-min", type=float, default=0.0)
    parser.add_argument("--snr-max", type=float, default=20.0)
    parser.add_argument(
        "--eval-snrs",
        type=float,
        nargs="+",
        default=[0.0, 5.0, 10.0, 15.0],
        help="Lista de SNRs fixas para varredura no conjunto test.",
    )
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Desativa Mixed Precision (AMP) mesmo em CUDA.",
    )
    parser.add_argument(
        "--overwrite-extract",
        action="store_true",
        help="Força re-extração do dataset CETUC.",
    )
    parser.add_argument("--skip-eda", action="store_true", help="Pula geração da figura de EDA.")
    parser.add_argument("--skip-eval", action="store_true", help="Pula avaliação final no split test.")
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Pula o treino e avalia o checkpoint best_model.pth existente.",
    )
    parser.add_argument(
        "--no-tqdm",
        action="store_true",
        help="Desativa barras de progresso tqdm (ativado automaticamente fora de TTY).",
    )
    return parser.parse_args(argv)


def _resolve_num_workers(requested: int | None) -> int:
    if requested is not None:
        return max(0, requested)
    slurm_cpus = os.environ.get("SLURM_CPUS_PER_TASK")
    if slurm_cpus and slurm_cpus.isdigit():
        return max(1, min(6, int(slurm_cpus) - 1))
    return 4


def _save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(k for row in rows for k in row.keys()))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _save_wav_pcm16(path: Path, wav: torch.Tensor, sample_rate: int = SAMPLE_RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = wav.detach().cpu().float().numpy()
    arr = np.clip(arr, -1.0, 1.0)
    pcm = (arr * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def _autocast_ctx(device: torch.device, use_amp: bool):
    if use_amp and device.type == "cuda":
        return torch.amp.autocast("cuda", enabled=True)
    return contextlib.nullcontext()


def _mean_col(rows: list[dict[str, Any]], key: str) -> float | None:
    vals = [r[key] for r in rows if key in r]
    return float(np.mean(vals)) if vals else None


def run_eda(
    extracted_dir: Path,
    fig_dir: Path,
    seed: int,
) -> None:
    """Executa análise exploratória dos metadados e salva figura de EDA."""
    records = scan_cetuc_metadata(extracted_dir)
    print("\n=== Resumo EDA (CETUC) ===")
    for split in ("train", "dev", "test"):
        sub = [r for r in records if r["split"] == split]
        if not sub:
            continue
        durs = [r["duration_s"] for r in sub]
        speakers = len({r["speaker"] for r in sub})
        print(
            f"{split:5s} | locutores={speakers:3d} | áudios={len(sub):6d} | "
            f"duração média={np.mean(durs):.2f}s (min={np.min(durs):.2f}s, max={np.max(durs):.2f}s) | "
            f"total={np.sum(durs) / 3600:.2f}h"
        )

    eda_ds = CetucDenoiserDataset(
        extracted_dir, split="dev", segment_seconds=3.0, fixed_snr_db=5.0, seed=seed
    )
    sample_clean = eda_ds[0]["clean"]
    noisy_examples = {}
    gen_eda = torch.Generator().manual_seed(seed)
    for nt in NOISE_TYPES:
        n_sig = generate_noise(
            sample_clean.numel(), noise_type=nt, sample_rate=SAMPLE_RATE, generator=gen_eda
        )
        noisy_sig, _ = mix_at_snr(sample_clean, n_sig, snr_db=5.0)
        noisy_examples[nt] = noisy_sig

    fig = plot_eda_overview(
        records,
        sample_clean=sample_clean,
        noisy_examples=noisy_examples,
        sample_rate=SAMPLE_RATE,
        save_path=fig_dir / "01_eda_overview.png",
    )
    plt.close(fig)


def train_one_epoch(
    model: STFTUNetDenoiser,
    loader: DataLoader,
    criterion: DenoiserLoss,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    grad_accum_steps: int,
    epoch: int,
    epochs: int,
    disable_tqdm: bool,
) -> float:
    """Treina o modelo por uma época e retorna a loss média."""
    model.train()
    train_losses: list[float] = []
    optimizer.zero_grad(set_to_none=True)
    num_batches = len(loader)

    iterator = tqdm(
        loader,
        desc=f"Epoch {epoch}/{epochs} [Train]",
        disable=disable_tqdm,
        leave=False,
    )
    for step_idx, batch in enumerate(iterator, start=1):
        noisy = batch["noisy"].to(device, non_blocking=True)
        clean = batch["clean"].to(device, non_blocking=True)

        with _autocast_ctx(device, use_amp):
            denoised = model(noisy)
            loss, _ = criterion(denoised, clean)

        loss_to_backward = loss / float(grad_accum_steps)
        if use_amp:
            scaler.scale(loss_to_backward).backward()
        else:
            loss_to_backward.backward()

        should_step = (step_idx % grad_accum_steps == 0) or (step_idx == num_batches)
        if should_step:
            if use_amp:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            if use_amp:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        train_losses.append(float(loss.item()))

    return float(np.mean(train_losses))


def validate_epoch(
    model: STFTUNetDenoiser,
    loader: DataLoader,
    criterion: DenoiserLoss,
    device: torch.device,
    use_amp: bool,
    epoch: int,
    epochs: int,
    disable_tqdm: bool,
) -> dict[str, float]:
    """Avalia o modelo no split de validação."""
    model.eval()
    val_losses, val_wav_l1, val_mr_stft = [], [], []
    val_metrics_rows: list[dict[str, Any]] = []

    iterator = tqdm(
        loader,
        desc=f"Epoch {epoch}/{epochs} [Val]",
        disable=disable_tqdm,
        leave=False,
    )
    with torch.no_grad():
        for batch in iterator:
            noisy = batch["noisy"].to(device, non_blocking=True)
            clean = batch["clean"].to(device, non_blocking=True)
            with _autocast_ctx(device, use_amp):
                denoised = model(noisy)
                _, details = criterion(denoised, clean)

            val_losses.append(details["total"])
            val_wav_l1.append(details["wav_l1"])
            val_mr_stft.append(details["mr_stft"])
            val_metrics_rows.extend(
                evaluate_batch_metrics(denoised, noisy, clean, compute_perceptual=False)
            )

    return {
        "val_loss": float(np.mean(val_losses)),
        "val_wav_l1": float(np.mean(val_wav_l1)),
        "val_mr_stft": float(np.mean(val_mr_stft)),
        "val_sisdr_out": float(np.mean([r["sisdr_out"] for r in val_metrics_rows])),
        "val_delta_sisdr": float(np.mean([r["delta_sisdr"] for r in val_metrics_rows])),
        "val_delta_snr": float(np.mean([r["delta_snr"] for r in val_metrics_rows])),
    }


def evaluate_test_split(
    model: STFTUNetDenoiser,
    extracted_dir: Path,
    device: torch.device,
    snr_range: tuple[float, float],
    seed: int,
    eval_batch_size: int,
    num_workers: int,
    fixed_snr_db: float | None = None,
    max_perceptual_samples: int = 200,
    disable_tqdm: bool = False,
) -> list[dict[str, Any]]:
    """Avalia o modelo em áudios completos do split test."""
    test_ds = CetucDenoiserDataset(
        extracted_dir,
        split="test",
        segment_seconds=None,
        snr_range=snr_range,
        fixed_snr_db=fixed_snr_db,
        seed=seed + 2000,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=pad_collate_fn,
    )
    total_batches = len(test_loader)
    target_batches = max(1, (max_perceptual_samples + eval_batch_size - 1) // eval_batch_size)
    if max_perceptual_samples <= 0 or target_batches >= total_batches:
        perceptual_batches: set[int] | None = None
    else:
        perceptual_batches = set(
            int(i) for i in np.linspace(0, total_batches - 1, num=target_batches, dtype=int)
        )

    rows: list[dict[str, Any]] = []
    iterator = tqdm(
        test_loader,
        desc=f"Test (SNR={fixed_snr_db})",
        disable=disable_tqdm,
        leave=False,
    )
    with torch.no_grad():
        for b_idx, batch in enumerate(iterator):
            noisy = batch["noisy"].to(device, non_blocking=True)
            clean = batch["clean"].to(device, non_blocking=True)
            denoised = model(noisy)
            do_perceptual = (perceptual_batches is None) or (b_idx in perceptual_batches)
            rows.extend(
                evaluate_batch_metrics(
                    denoised,
                    noisy,
                    clean,
                    lengths=batch["lengths"],
                    meta=batch,
                    sample_rate=SAMPLE_RATE,
                    compute_perceptual=do_perceptual,
                )
            )
    return rows


def run_evaluation_and_samples(
    model: STFTUNetDenoiser,
    best_ckpt: Path,
    extracted_dir: Path,
    out_dir: Path,
    fig_dir: Path,
    device: torch.device,
    snr_range: tuple[float, float],
    eval_snrs: list[float],
    seed: int,
    eval_batch_size: int,
    num_workers: int,
    disable_tqdm: bool,
) -> None:
    """Carrega o melhor checkpoint, avalia no test, gera gráficos e salva áudios de exemplo."""
    if not best_ckpt.exists():
        raise FileNotFoundError(f"Checkpoint não encontrado em {best_ckpt}")

    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
    model.eval()

    test_rows = evaluate_test_split(
        model=model,
        extracted_dir=extracted_dir,
        device=device,
        snr_range=snr_range,
        seed=seed,
        eval_batch_size=eval_batch_size,
        num_workers=num_workers,
        fixed_snr_db=None,
        max_perceptual_samples=240,
        disable_tqdm=disable_tqdm,
    )
    _save_csv(out_dir / "test_per_sample.csv", test_rows)

    def _summarize_group(group_rows: list[dict[str, Any]]) -> dict[str, Any]:
        stats: dict[str, Any] = {"n": len(group_rows)}
        for metric in ("sisdr", "snr", "lsd", "stoi", "pesq"):
            v_in = _mean_col(group_rows, f"{metric}_in")
            v_out = _mean_col(group_rows, f"{metric}_out")
            if v_in is not None and v_out is not None:
                stats[metric] = {"in": v_in, "out": v_out, "delta": v_out - v_in}
        return stats

    summary: dict[str, Any] = {}
    print("\n=== Resumo Geral no Test ===")
    for metric, label in [
        ("sisdr", "SI-SDR (dB)"),
        ("snr", "SNR (dB)"),
        ("lsd", "LSD (dB, menor melhor)"),
        ("stoi", "STOI (0-1)"),
        ("pesq", "PESQ (-0.5 a 4.5)"),
    ]:
        v_in = _mean_col(test_rows, f"{metric}_in")
        v_out = _mean_col(test_rows, f"{metric}_out")
        if v_in is not None and v_out is not None:
            delta = v_out - v_in
            n_metric = sum(1 for r in test_rows if f"{metric}_out" in r)
            summary[metric] = {"in": v_in, "out": v_out, "delta": delta, "n": n_metric}
            print(
                f"{label:25s} | Antes: {v_in:6.3f} -> Depois: {v_out:6.3f} "
                f"(Δ = {delta:+.3f}, n={n_metric})"
            )

    summary["by_noise_type"] = {}
    print("\n=== Resumo por Tipo de Ruído (Test) ===")
    for nt in sorted({str(r.get("noise_type", "desconhecido")) for r in test_rows}):
        sub = [r for r in test_rows if str(r.get("noise_type", "desconhecido")) == nt]
        grp = _summarize_group(sub)
        summary["by_noise_type"][nt] = grp
        extra = ""
        if "stoi" in grp:
            extra += f" | ΔSTOI={grp['stoi']['delta']:+.3f}"
        if "pesq" in grp:
            extra += f" | ΔPESQ={grp['pesq']['delta']:+.3f}"
        print(
            f"{nt:8s} (n={grp['n']:4d}) | ΔSI-SDR={grp['sisdr']['delta']:+6.2f} dB | "
            f"ΔSNR={grp['snr']['delta']:+6.2f} dB | ΔLSD={grp['lsd']['delta']:+6.2f} dB{extra}"
        )

    summary["by_gender"] = {}
    print("\n=== Resumo por Gênero (Test) ===")
    for g in sorted({str(r.get("gender", "?")) for r in test_rows}):
        sub = [r for r in test_rows if str(r.get("gender", "?")) == g]
        grp = _summarize_group(sub)
        summary["by_gender"][g] = grp
        extra = ""
        if "stoi" in grp:
            extra += f" | ΔSTOI={grp['stoi']['delta']:+.3f}"
        if "pesq" in grp:
            extra += f" | ΔPESQ={grp['pesq']['delta']:+.3f}"
        print(
            f"{g:8s} (n={grp['n']:4d}) | ΔSI-SDR={grp['sisdr']['delta']:+6.2f} dB | "
            f"ΔSNR={grp['snr']['delta']:+6.2f} dB | ΔLSD={grp['lsd']['delta']:+6.2f} dB{extra}"
        )

    with (out_dir / "test_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    sweep_summary: list[dict[str, float]] = []
    for target_snr in eval_snrs:
        rows_s = evaluate_test_split(
            model=model,
            extracted_dir=extracted_dir,
            device=device,
            snr_range=snr_range,
            seed=seed,
            eval_batch_size=eval_batch_size,
            num_workers=num_workers,
            fixed_snr_db=target_snr,
            max_perceptual_samples=128,
            disable_tqdm=disable_tqdm,
        )
        item: dict[str, float] = {"target_snr": float(target_snr)}
        for col in ("sisdr_in", "sisdr_out", "lsd_in", "lsd_out", "stoi_in", "stoi_out", "pesq_in", "pesq_out"):
            val = _mean_col(rows_s, col)
            if val is not None:
                item[col] = val
        sweep_summary.append(item)

    _save_csv(out_dir / "snr_sweep.csv", sweep_summary)

    for fig in (
        plot_snr_sweep(sweep_summary, save_path=fig_dir / "03_snr_sweep.png"),
        plot_noise_type_comparison(test_rows, save_path=fig_dir / "04_noise_types.png"),
        plot_gender_boxplot(test_rows, save_path=fig_dir / "05_gender_boxplot.png"),
        plot_sisdr_scatter(test_rows, save_path=fig_dir / "07_sisdr_scatter.png"),
    ):
        plt.close(fig)

    vis_ds = CetucDenoiserDataset(
        extracted_dir,
        split="test",
        segment_seconds=None,
        fixed_snr_db=5.0,
        fixed_noise_type="pink",
        seed=seed + 99,
    )
    audio_dir = out_dir / "audio_samples"
    for sample_idx in (0, 1):
        if sample_idx >= len(vis_ds):
            break
        sample = vis_ds[sample_idx]
        noisy_t = sample["noisy"].unsqueeze(0).to(device)
        with torch.no_grad():
            details = model.forward_with_details(noisy_t)

        denoised_t = details["denoised"].squeeze(0).cpu()
        mask_t = details["mask"].squeeze(0).cpu()
        metrics_sample = evaluate_batch_metrics(
            denoised_t.unsqueeze(0),
            sample["noisy"].unsqueeze(0),
            sample["clean"].unsqueeze(0),
            compute_perceptual=True,
        )[0]
        print(
            f"Amostra {sample_idx} | {sample['speaker']} ({sample['wav_name']}) | "
            f"SI-SDR: {metrics_sample['sisdr_in']:.2f} -> {metrics_sample['sisdr_out']:.2f} dB "
            f"(Δ={metrics_sample['delta_sisdr']:+.2f} dB)"
        )

        fig = plot_audio_triplet(
            clean=sample["clean"],
            noisy=sample["noisy"],
            denoised=denoised_t,
            mask=mask_t,
            sample_rate=SAMPLE_RATE,
            save_path=fig_dir / f"06_sample_{sample_idx}_triplet.png",
        )
        plt.close(fig)

        _save_wav_pcm16(audio_dir / f"sample_{sample_idx}_clean.wav", sample["clean"])
        _save_wav_pcm16(audio_dir / f"sample_{sample_idx}_noisy.wav", sample["noisy"])
        _save_wav_pcm16(audio_dir / f"sample_{sample_idx}_denoised.wav", denoised_t)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    if args.grad_accum_steps < 1:
        raise ValueError("--grad-accum-steps deve ser >= 1")

    default_epochs = {"sample": 8, "medium": 20, "full": 15}[args.data_mode]
    epochs = args.epochs if args.epochs is not None else default_epochs
    num_workers = _resolve_num_workers(args.num_workers)
    snr_range = (args.snr_min, args.snr_max)
    out_dir = args.output_dir
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    disable_tqdm = args.no_tqdm or (not sys.stdout.isatty())

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda") and (not args.no_amp)

    optional_metrics = check_optional_metrics()
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else None
    print(f"Device: {device}" + (f" ({gpu_name})" if gpu_name else ""))
    print(f"Data mode: {args.data_mode} | Epochs: {epochs} | Batch size: {args.batch_size} (accum={args.grad_accum_steps}) | Workers: {num_workers}")
    print("Métricas perceptuais opcionais:", optional_metrics)

    run_config_path = out_dir / "run_config.json"
    if args.eval_only and run_config_path.exists():
        with run_config_path.open("r", encoding="utf-8") as f:
            run_config = json.load(f)
        run_config.update(
            {
                "eval_batch_size": args.eval_batch_size,
                "eval_snrs": args.eval_snrs,
                "eval_device": str(device),
                "eval_gpu_name": gpu_name,
                "eval_slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                "eval_slurm_nodelist": os.environ.get("SLURM_NODELIST"),
                "optional_metrics": optional_metrics,
            }
        )
    else:
        run_config = {
            "data_mode": args.data_mode,
            "seed": args.seed,
            "segment_seconds": args.segment_seconds,
            "batch_size": args.batch_size,
            "eval_batch_size": args.eval_batch_size,
            "grad_accum_steps": args.grad_accum_steps,
            "num_workers": num_workers,
            "lr": args.lr,
            "epochs": epochs,
            "base_channels": args.base_channels,
            "depth": args.depth,
            "snr_range": list(snr_range),
            "eval_snrs": args.eval_snrs,
            "device": str(device),
            "gpu_name": gpu_name,
            "use_amp": use_amp,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "slurm_nodelist": os.environ.get("SLURM_NODELIST"),
            "optional_metrics": optional_metrics,
        }
    with run_config_path.open("w", encoding="utf-8") as f:
        json.dump(run_config, f, indent=2, ensure_ascii=False)

    extracted_dir = extract_cetuc(
        mode=args.data_mode,
        cetuc_root=args.cetuc_root,
        output_base=args.extracted_base,
        overwrite=args.overwrite_extract,
        verbose=True,
    )

    if not args.skip_eda:
        run_eda(extracted_dir, fig_dir=fig_dir, seed=args.seed)

    model = STFTUNetDenoiser(
        n_fft=512,
        hop_length=128,
        win_length=512,
        base_channels=args.base_channels,
        depth=args.depth,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parâmetros treináveis: {n_params:,}")

    fig_arch = plot_architecture_diagram(
        n_fft=512,
        hop_length=128,
        base_channels=args.base_channels,
        depth=args.depth,
        n_params=n_params,
        save_path=fig_dir / "00_architecture_diagram.png",
    )
    plt.close(fig_arch)

    best_ckpt = out_dir / "best_model.pth"

    if not args.eval_only:
        train_ds = CetucDenoiserDataset(
            extracted_dir,
            split="train",
            segment_seconds=args.segment_seconds,
            snr_range=snr_range,
            seed=args.seed,
        )
        dev_ds = CetucDenoiserDataset(
            extracted_dir,
            split="dev",
            segment_seconds=args.segment_seconds,
            snr_range=snr_range,
            seed=args.seed + 1000,
        )

        loader_kwargs: dict[str, Any] = {
            "num_workers": num_workers,
            "pin_memory": (device.type == "cuda"),
            "collate_fn": pad_collate_fn,
            "persistent_workers": (num_workers > 0),
        }
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, **loader_kwargs)
        dev_loader = DataLoader(dev_ds, batch_size=args.batch_size, shuffle=False, **loader_kwargs)

        criterion = DenoiserLoss(wav_weight=10.0, stft_weight=1.0, sisdr_weight=0.05).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        history: list[dict[str, float]] = []
        best_sisdr = float("-inf")

        for epoch in range(1, epochs + 1):
            t0 = time.perf_counter()
            train_loss = train_one_epoch(
                model=model,
                loader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                scaler=scaler,
                device=device,
                use_amp=use_amp,
                grad_accum_steps=args.grad_accum_steps,
                epoch=epoch,
                epochs=epochs,
                disable_tqdm=disable_tqdm,
            )
            scheduler.step()

            val_stats = validate_epoch(
                model=model,
                loader=dev_loader,
                criterion=criterion,
                device=device,
                use_amp=use_amp,
                epoch=epoch,
                epochs=epochs,
                disable_tqdm=disable_tqdm,
            )
            elapsed_ep = time.perf_counter() - t0

            row: dict[str, float] = {
                "epoch": float(epoch),
                "train_loss": train_loss,
                **val_stats,
                "epoch_time_s": elapsed_ep,
            }
            history.append(row)
            print(
                f"[Epoch {epoch:02d}/{epochs:02d}] ({elapsed_ep:.1f}s) "
                f"train_loss={row['train_loss']:.4f} | val_loss={row['val_loss']:.4f} | "
                f"val SI-SDR={row['val_sisdr_out']:.2f} dB "
                f"(Δ={row['val_delta_sisdr']:+.2f} dB, ΔSNR={row['val_delta_snr']:+.2f} dB)",
                flush=True,
            )

            if row["val_sisdr_out"] > best_sisdr:
                best_sisdr = row["val_sisdr_out"]
                torch.save(model.state_dict(), best_ckpt)

        _save_csv(out_dir / "history.csv", history)
        fig = plot_training_curves(history, save_path=fig_dir / "02_training_curves.png")
        plt.close(fig)

    if not args.skip_eval:
        run_evaluation_and_samples(
            model=model,
            best_ckpt=best_ckpt,
            extracted_dir=extracted_dir,
            out_dir=out_dir,
            fig_dir=fig_dir,
            device=device,
            snr_range=snr_range,
            eval_snrs=args.eval_snrs,
            seed=args.seed,
            eval_batch_size=args.eval_batch_size,
            num_workers=num_workers,
            disable_tqdm=disable_tqdm,
        )

    print(f"\nExecução concluída! Resultados salvos em: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
