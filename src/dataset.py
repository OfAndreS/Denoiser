"""Carregamento de áudios do CETUC, metadados de EDA e Dataset PyTorch."""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from .noise import NOISE_TYPES, generate_noise, mix_at_snr

SAMPLE_RATE = 16000


def load_wav_mono(path: str | Path) -> tuple[torch.Tensor, int]:
    """Lê um arquivo WAV PCM 16-bit mono como tensor float32 normalizado em [-1, 1]."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth != 2:
        raise ValueError(f"Esperado PCM 16-bit (2 bytes), recebido {sampwidth} bytes em {path}")

    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels > 1:
        audio = audio.reshape(-1, n_channels).mean(axis=1)

    return torch.from_numpy(audio.copy()), sr


def _parse_speaker_info(speaker_folder: str) -> tuple[str, str]:
    """Extrai (speaker_id, gender) de pastas como 'IvoneAmitrano_F000'."""
    speaker_id = speaker_folder.split("_")[-1]
    gender = speaker_id[0].upper() if speaker_id and speaker_id[0].upper() in {"F", "M"} else "?"
    return speaker_id, gender


def scan_cetuc_metadata(extracted_root: str | Path) -> list[dict[str, Any]]:
    """Coleta metadados (duração, locutor, gênero, split) lendo apenas cabeçalhos WAV."""
    root = Path(extracted_root)
    records: list[dict[str, Any]] = []

    for split in ("train", "dev", "test"):
        split_dir = root / split
        if not split_dir.exists():
            continue

        for spk_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            speaker_id, gender = _parse_speaker_info(spk_dir.name)
            for wav_path in sorted(spk_dir.glob("*.wav")):
                if wav_path.name.startswith("._"):
                    continue
                with wave.open(str(wav_path), "rb") as wf:
                    sr = wf.getframerate()
                    n_frames = wf.getnframes()
                duration_s = n_frames / float(sr)
                txt_path = wav_path.with_suffix(".txt")
                records.append(
                    {
                        "split": split,
                        "speaker": spk_dir.name,
                        "speaker_id": speaker_id,
                        "gender": gender,
                        "wav_path": str(wav_path),
                        "txt_path": str(txt_path) if txt_path.exists() else None,
                        "sample_rate": sr,
                        "duration_s": duration_s,
                    }
                )
    return records


class CetucDenoiserDataset(Dataset):
    """Dataset PyTorch que injeta ruído sintético on-the-fly em áudios do CETUC."""

    def __init__(
        self,
        extracted_root: str | Path,
        split: str = "train",
        segment_seconds: float | None = 2.0,
        snr_range: tuple[float, float] = (0.0, 20.0),
        noise_types: tuple[str, ...] = NOISE_TYPES,
        fixed_snr_db: float | None = None,
        fixed_noise_type: str | None = None,
        seed: int = 42,
    ) -> None:
        self.root = Path(extracted_root)
        self.split = split
        self.segment_samples = (
            int(segment_seconds * SAMPLE_RATE) if segment_seconds is not None else None
        )
        self.snr_range = snr_range
        self.noise_types = noise_types
        self.fixed_snr_db = fixed_snr_db
        self.fixed_noise_type = fixed_noise_type
        self.seed = seed

        split_dir = self.root / split
        if not split_dir.exists():
            raise FileNotFoundError(f"Split '{split}' não encontrado em {split_dir}")

        self.items: list[dict[str, Any]] = []
        for spk_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            speaker_id, gender = _parse_speaker_info(spk_dir.name)
            for wav_path in sorted(spk_dir.glob("*.wav")):
                if not wav_path.name.startswith("._"):
                    self.items.append(
                        {
                            "wav_path": wav_path,
                            "txt_path": wav_path.with_suffix(".txt"),
                            "speaker": spk_dir.name,
                            "speaker_id": speaker_id,
                            "gender": gender,
                        }
                    )

        if not self.items:
            raise RuntimeError(f"Nenhum arquivo .wav encontrado em {split_dir}")

    def __len__(self) -> int:
        return len(self.items)

    def _crop_or_pad(
        self, wav: torch.Tensor, generator: torch.Generator | None
    ) -> torch.Tensor:
        if self.segment_samples is None:
            return wav
        n = wav.numel()
        target = self.segment_samples
        if n == target:
            return wav
        if n > target:
            if generator is None and self.split == "train":
                start = int(torch.randint(0, n - target + 1, (1,)).item())
            elif generator is not None:
                start = int(torch.randint(0, n - target + 1, (1,), generator=generator).item())
            else:
                start = (n - target) // 2
            return wav[start : start + target]
        pad_amount = target - n
        return torch.nn.functional.pad(wav, (0, pad_amount))

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = self.items[idx]
        clean, sr = load_wav_mono(item["wav_path"])
        if sr != SAMPLE_RATE:
            raise ValueError(f"Sample rate esperado {SAMPLE_RATE}, recebido {sr} em {item['wav_path']}")

        # Avaliação determinística em dev/test; aleatória no train
        gen: torch.Generator | None = None
        if self.split != "train":
            gen = torch.Generator()
            gen.manual_seed(self.seed + idx)

        clean = self._crop_or_pad(clean, gen)

        if self.fixed_noise_type is not None:
            noise_type = self.fixed_noise_type
        elif gen is not None:
            choice = int(torch.randint(0, len(self.noise_types), (1,), generator=gen).item())
            noise_type = self.noise_types[choice]
        else:
            choice = int(torch.randint(0, len(self.noise_types), (1,)).item())
            noise_type = self.noise_types[choice]

        if self.fixed_snr_db is not None:
            snr_db = float(self.fixed_snr_db)
        elif gen is not None:
            u = float(torch.rand(1, generator=gen).item())
            snr_db = self.snr_range[0] + u * (self.snr_range[1] - self.snr_range[0])
        else:
            u = float(torch.rand(1).item())
            snr_db = self.snr_range[0] + u * (self.snr_range[1] - self.snr_range[0])

        noise = generate_noise(clean.numel(), noise_type=noise_type, sample_rate=sr, generator=gen)
        noisy, clean_scaled = mix_at_snr(clean, noise, snr_db=snr_db)

        transcript = ""
        if item["txt_path"].exists():
            transcript = item["txt_path"].read_text(encoding="utf-8", errors="ignore").strip()

        return {
            "noisy": noisy,
            "clean": clean_scaled,
            "length": clean_scaled.numel(),
            "snr_db": snr_db,
            "noise_type": noise_type,
            "speaker": item["speaker"],
            "speaker_id": item["speaker_id"],
            "gender": item["gender"],
            "wav_name": item["wav_path"].name,
            "transcript": transcript,
        }


def pad_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Agrupa lotes de áudio com padding dinâmico para comprimentos variáveis."""
    max_len = max(sample["length"] for sample in batch)
    noisy_batch = torch.stack(
        [torch.nn.functional.pad(s["noisy"], (0, max_len - s["length"])) for s in batch]
    )
    clean_batch = torch.stack(
        [torch.nn.functional.pad(s["clean"], (0, max_len - s["length"])) for s in batch]
    )
    return {
        "noisy": noisy_batch,
        "clean": clean_batch,
        "lengths": torch.tensor([s["length"] for s in batch], dtype=torch.long),
        "snr_db": [s["snr_db"] for s in batch],
        "noise_type": [s["noise_type"] for s in batch],
        "speaker": [s["speaker"] for s in batch],
        "speaker_id": [s["speaker_id"] for s in batch],
        "gender": [s["gender"] for s in batch],
        "wav_name": [s["wav_name"] for s in batch],
        "transcript": [s["transcript"] for s in batch],
    }
