# Audio Denoiser (STFT U-Net)

Remoção de ruído em sinais de fala em português brasileiro utilizando uma U-Net 2D no domínio tempo-frequência (STFT), treinada e avaliada sobre o corpus CETUC.

**Autores:** André Soares G. Moreira e Caio Victor A. Justino

## Estrutura do projeto

```text
.
├── src/
│   ├── __main__.py   # Ponto de entrada via `python -m src`
│   ├── extract.py    # Extração paralela do CETUC (modos sample, medium e full)
│   ├── noise.py      # Geração de ruído sintético e mistura por SNR
│   ├── dataset.py    # Leitura de WAVs, metadados e Dataset PyTorch
│   ├── model.py      # STFTUNetDenoiser (U-Net 2D com máscara IRM)
│   ├── losses.py     # L1 no tempo + Multi-Resolution STFT + SI-SDR
│   ├── metrics.py    # SI-SDR, SNR, LSD, STOI e PESQ
│   ├── plots.py      # Geração dos gráficos de EDA, treino e avaliação
│   └── train.py      # CLI de treino, validação e avaliação
├── output/           # Checkpoint treinado, métricas, figuras e amostras de áudio
├── results/          # Logs de saída padrão das execuções no Slurm
├── erros/            # Logs de erro das execuções no Slurm
├── requirements.txt  # Dependências Python
└── run_gpu.sh        # Script de submissão Slurm (NPAD)
```

## Metodologia

- **Dados:** Corpus CETUC (PCM 16-bit, mono, 16 kHz, 101 locutores divididos em 81 para `train`, 10 para `dev` e 10 para `test`). No modo `medium` (200 amostras por locutor), totaliza 20.200 áudios (~29,5 h).
- **Ruído sintético:** Injetado *on-the-fly* em SNR entre 0 e 20 dB (determinístico em `dev`/`test`), contemplando quatro tipos: branco (`white`), rosa (`pink`), marrom (`brown`) e zumbido elétrico de 60 Hz com harmônicas (`hum`).
- **Modelo:** `STFTUNetDenoiser` (~7,76M parâmetros). Calcula a STFT (`n_fft=512`, `hop_length=128`, janela Hann), estima uma máscara suave (IRM) via `Sigmoid` sobre `log1p(|STFT|)` usando uma U-Net 2D de profundidade 4 (`GroupNorm` + `SiLU`), preserva a fase original e reconstrói o sinal via iSTFT.
- **Função de perda:** Combinação de L1 na forma de onda (peso `10.0`), Multi-Resolution STFT Loss com FFTs de 256, 512 e 1024 (peso `1.0`) e `-SI-SDR` (peso `0.05`).
- **Treinamento:** 20 épocas, segmentos de 2 s, `batch_size=32`, `AdamW` (`lr=1e-3`, `weight_decay=1e-4`), `CosineAnnealingLR` e precisão mista (AMP).

## Requisitos

- Python 3.10+
- Dependências listadas em `requirements.txt` (`pystoi` e `pesq` são opcionais, usadas apenas para métricas perceptuais):

```bash
pip install -r requirements.txt
```

## Execução

Os arquivos `.tar.gz` do CETUC devem estar em `data/cetuc/data/{train,dev,test}/` (ou em outro caminho informado via `--cetuc-root`).

Treino e avaliação local:

```bash
python -m src --data-mode medium --epochs 20 --batch-size 32
```

Apenas avaliação usando o checkpoint salvo em `output/best_model.pth`:

```bash
python -m src --data-mode medium --eval-only
```

Submissão em cluster Slurm (NPAD):

```bash
sbatch run_gpu.sh
```

Os principais parâmetros (`DATA_MODE`, `BATCH_SIZE`, `EPOCHS`, `CONDA_ENV`) podem ser sobrescritos na submissão com `--export=ALL`.

## Resultados

Avaliação no conjunto `test` (2.000 áudios completos no modo `medium`; STOI e PESQ calculados em subamostra de 240 áudios), com modelo treinado por 20 épocas em GPU NVIDIA A100-80GB:

| Métrica | Entrada (Ruidoso) | Saída (Denoised) | Variação |
| :--- | :---: | :---: | :---: |
| SI-SDR (dB) | 9,94 | 20,09 | +10,16 |
| SNR (dB) | 9,97 | 19,48 | +9,51 |
| LSD (dB, menor é melhor) | 1,80 | 0,72 | -1,08 |
| STOI (0–1) | 0,825 | 0,885 | +0,060 |
| PESQ (-0,5 a 4,5) | 1,90 | 3,23 | +1,34 |

Os gráficos gerados, resultados por amostra (`test_per_sample.csv`), varredura de SNR (`snr_sweep.csv`) e exemplos de áudio estão disponíveis em `output/`.
