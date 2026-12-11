"""Utilitários de extração do dataset CETUC para o Projeto 3."""

from __future__ import annotations

import inspect
import os
import shutil
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

ExtractionMode = Literal["sample", "medium", "full"]


@dataclass(frozen=True)
class ExtractionConfig:
    """Configuração de extração para cada modo."""

    max_speakers_per_split: dict[str, int | None]
    max_pairs_per_speaker: int | None
    folder_name: str


MODE_CONFIGS: dict[ExtractionMode, ExtractionConfig] = {
    "sample": ExtractionConfig(
        max_speakers_per_split={"train": 4, "dev": 2, "test": 2},
        max_pairs_per_speaker=200,
        folder_name="cetuc_sample",
    ),
    "medium": ExtractionConfig(
        max_speakers_per_split={"train": None, "dev": None, "test": None},
        max_pairs_per_speaker=200,
        folder_name="cetuc_medium",
    ),
    "full": ExtractionConfig(
        max_speakers_per_split={"train": None, "dev": None, "test": None},
        max_pairs_per_speaker=None,
        folder_name="cetuc_full",
    ),
}


def _collect_valid_pairs(
    tar: tarfile.TarFile, max_pairs: int | None
) -> list[tarfile.TarInfo]:
    """Seleciona pares (.wav, .txt) válidos ignorando metadados ._ do macOS."""
    by_stem: dict[str, dict[str, tarfile.TarInfo]] = {}

    for member in tar.getmembers():
        if not member.isfile():
            continue
        filename = Path(member.name).name
        if filename.startswith("._"):
            continue
        suffix = Path(filename).suffix.lower()
        if suffix not in {".wav", ".txt"}:
            continue
        stem = Path(filename).stem
        by_stem.setdefault(stem, {})[suffix] = member

    paired_stems = sorted(
        stem for stem, files in by_stem.items() if ".wav" in files and ".txt" in files
    )
    if max_pairs is not None:
        paired_stems = paired_stems[:max_pairs]

    selected: list[tarfile.TarInfo] = []
    for stem in paired_stems:
        selected.append(by_stem[stem][".wav"])
        selected.append(by_stem[stem][".txt"])
    return selected


def _resolve_extract_workers(workers: int | None) -> int:
    if workers is not None:
        return max(1, workers)
    slurm_cpus = os.environ.get("SLURM_CPUS_PER_TASK")
    if slurm_cpus and slurm_cpus.isdigit():
        return max(1, min(6, int(slurm_cpus)))
    return max(1, min(4, os.cpu_count() or 1))


def _extract_one_speaker(
    split: str,
    speaker_name: str,
    tar_path: Path,
    spk_dest: Path,
    max_pairs: int | None,
) -> tuple[str, str, int]:
    """Extrai os pares (.wav, .txt) de um único locutor."""
    spk_dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:gz") as tar:
        members = _collect_valid_pairs(tar, max_pairs)
        if "filter" in inspect.signature(tar.extractall).parameters:
            tar.extractall(path=spk_dest, members=members, filter="data")
        else:
            tar.extractall(path=spk_dest, members=members)
    return split, speaker_name, len(members) // 2


def extract_cetuc(
    mode: ExtractionMode = "sample",
    cetuc_root: str | Path = "data/cetuc/data",
    output_base: str | Path = "data",
    overwrite: bool = False,
    verbose: bool = True,
    workers: int | None = None,
) -> Path:
    """Extrai o dataset CETUC nos modos 'sample', 'medium' ou 'full'.

    Args:
        mode: 'sample' (poucos locutores), 'medium' (todos os 101 locutores, 200 pares cada)
            ou 'full' (todos os 101 locutores e todos os pares).
        cetuc_root: Caminho para a pasta que contém train/, dev/ e test/.
        output_base: Pasta base onde será criado 'cetuc_sample', 'cetuc_medium' ou 'cetuc_full'.
        overwrite: Se True, remove a extração anterior antes de extrair novamente.
        verbose: Se True, imprime progresso e resumo final.
        workers: Número de processos paralelos na extração (padrão: automático).

    Returns:
        Path para o diretório extraído (contendo train/, dev/ e test/).
    """
    if mode not in MODE_CONFIGS:
        valid = ", ".join(MODE_CONFIGS.keys())
        raise ValueError(f"Modo inválido '{mode}'. Use um de: {valid}.")

    cfg = MODE_CONFIGS[mode]
    src_root = Path(cetuc_root)
    if not src_root.exists():
        raise FileNotFoundError(
            f"Diretório CETUC não encontrado em: {src_root.resolve()}"
        )

    dest_root = Path(output_base) / cfg.folder_name
    if overwrite and dest_root.exists():
        shutil.rmtree(dest_root)

    start_time = time.perf_counter()
    total_speakers = 0
    total_wavs = 0
    total_skipped_speakers = 0
    pending_tasks: list[tuple[str, str, Path, Path, int | None]] = []

    for split in ("train", "dev", "test"):
        split_src = src_root / split
        if not split_src.exists():
            continue

        speaker_dirs = sorted(p for p in split_src.iterdir() if p.is_dir())
        max_speakers = cfg.max_speakers_per_split[split]
        if max_speakers is not None:
            speaker_dirs = speaker_dirs[:max_speakers]

        for spk_dir in speaker_dirs:
            tar_files = sorted(spk_dir.glob("*.tar.gz"))
            if not tar_files:
                continue

            tar_path = tar_files[0]
            spk_dest = dest_root / split / spk_dir.name
            existing_wavs = list(spk_dest.glob("*.wav")) if spk_dest.exists() else []
            expected_min = cfg.max_pairs_per_speaker

            if existing_wavs and (
                expected_min is None or len(existing_wavs) >= expected_min
            ):
                total_speakers += 1
                total_wavs += len(existing_wavs)
                total_skipped_speakers += 1
                continue

            pending_tasks.append(
                (split, spk_dir.name, tar_path, spk_dest, cfg.max_pairs_per_speaker)
            )

    n_workers = min(_resolve_extract_workers(workers), max(1, len(pending_tasks)))
    if pending_tasks:
        if n_workers == 1:
            for task in pending_tasks:
                split, spk_name, n_wavs = _extract_one_speaker(*task)
                total_speakers += 1
                total_wavs += n_wavs
                if verbose:
                    print(f"[{mode}][{split}] {spk_name}: {n_wavs} pares extraídos", flush=True)
        else:
            if verbose:
                print(
                    f"Extraindo {len(pending_tasks)} locutores em paralelo ({n_workers} workers)...",
                    flush=True,
                )
            with ProcessPoolExecutor(max_workers=n_workers) as pool:
                futures = [pool.submit(_extract_one_speaker, *task) for task in pending_tasks]
                for fut in as_completed(futures):
                    split, spk_name, n_wavs = fut.result()
                    total_speakers += 1
                    total_wavs += n_wavs
                    if verbose:
                        print(f"[{mode}][{split}] {spk_name}: {n_wavs} pares extraídos", flush=True)

    elapsed = time.perf_counter() - start_time
    if verbose:
        print(
            f"\nExtração concluída (mode='{mode}') -> {dest_root}\n"
            f"Locutores: {total_speakers} (reaproveitados do disco: {total_skipped_speakers}) | "
            f"Áudios (.wav): {total_wavs} | Tempo: {elapsed:.2f}s",
            flush=True,
        )

    return dest_root
