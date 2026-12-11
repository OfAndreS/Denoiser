#!/bin/bash
#SBATCH --job-name=A3_Denoiser       # Nome do job para fácil identificação
#SBATCH --partition=gpu-4-a100       # Partição GPU A100 do NPAD
#SBATCH --gpus-per-node=1            # Número de GPUs por nó
#SBATCH --ntasks=1                   # Número de tarefas
#SBATCH --cpus-per-task=6            # CPUs alocadas (extração paralela + DataLoader)
#SBATCH --mem=16G                    # RAM alocada (16GB atende bem; aumente se necessário)
#SBATCH --time=0-05:00:00            # Limite de tempo (5 horas)

# Salvando Output (certifique-se de que results/ e erros/ existem antes do sbatch)
#SBATCH --output=results/r%j.out
#SBATCH --error=erros/e%j.err

#====================================================================#

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg

echo "|  *  *  *  *  *  *  *  *  *  *  *  *  *  *  *  *  *  *  *  * |"
echo "|  Job ID: ${SLURM_JOB_ID:-local}                            "
echo "|  Job iniciado em: $(date)                                  "
echo "|  Executando no no: $(hostname)                             "
echo "|  GPUs alocadas: ${CUDA_VISIBLE_DEVICES:-N/A}               "

# Navegue para o diretório do projeto (usa o diretório de submissão do sbatch por padrão)
cd "${SLURM_SUBMIT_DIR:-$HOME/Sync/Project_A3}" || exit 1
mkdir -p results erros

# Inicialize o Conda (tenta ~/miniconda3, ~/anaconda3 ou conda já carregado via module)
if [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/anaconda3/etc/profile.d/conda.sh"
elif command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
else
    echo "ERRO: conda nao encontrado no no de computacao." >&2
    exit 1
fi

# Ative o ambiente (ajuste PyTorch/DeepPyTorch para o nome do seu env no NPAD)
CONDA_ENV="${CONDA_ENV:-PyTorch}"
conda activate "$CONDA_ENV"

if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi
fi

# Parâmetros padrão (podem ser sobrescritos na submissão, ex: DATA_MODE=full sbatch --export=ALL run_gpu.sh)
# "medium" = todos os 101 locutores com 200 amostras cada (~16.2k train / 2k dev / 2k test)
DATA_MODE="${DATA_MODE:-medium}"
BATCH_SIZE="${BATCH_SIZE:-32}"
EPOCHS="${EPOCHS:-20}"

echo "|  Iniciando execucao: python -u -m src (DATA_MODE=$DATA_MODE) |"
echo "|  *  *  *  *  *  *  *  *  *  *  *  *  *  *  *  *  *  *  *  * |"

python -u -m src \
    --data-mode "$DATA_MODE" \
    --batch-size "$BATCH_SIZE" \
    --epochs "$EPOCHS"

EXIT_CODE=$?

echo "|  *  *  *  *  *  *  *  *  *  *  *  *  *  *  *  *  *  *  *  * |"
echo "|  Job finalizado em: $(date) (exit code: $EXIT_CODE)        "
echo "|  *  *  *  *  *  *  *  *  *  *  *  *  *  *  *  *  *  *  *  * |"

exit $EXIT_CODE
