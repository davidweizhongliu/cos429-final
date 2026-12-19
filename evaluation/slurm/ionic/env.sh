# Environment for Mage-VL jobs on the ionic cluster. Sourced by every ionic job script; can also be sourced
# by hand in a login-node shell:  source evaluation/slurm/ionic/env.sh
# (Ionic counterpart of the Della paths hard-coded in evaluation/slurm/della/.)

# conda's activation hooks (cuda-nvcc's reads unset NVCC_PREPEND_FLAGS) fail under `set -u`, which the job scripts
# use: turn it off around activation and restore it afterwards.
case $- in *u*) _holdstill_nounset=1; set +u ;; *) _holdstill_nounset=0 ;; esac
source /usr/local/anaconda3/2024.02/etc/profile.d/conda.sh
conda activate /n/fs/scratch/hl9442/conda/envs/mage
[[ $_holdstill_nounset == 1 ]] && set -u
unset _holdstill_nounset

# Weights were prefetched into this cache (README step 3); jobs never download.
export HF_HOME=/n/fs/scratch/hl9442/hf_cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# transformers otherwise fetches optional speed-up kernels from the Hub at load time, which fails offline.
export USE_HUB_KERNELS=NO
# Only for installing CUDA extensions; ionic has no system CUDA, nvcc comes from the env (conda-forge cuda-nvcc 13.0).
export CUDA_HOME=$CONDA_PREFIX

# scikit-image for EpiPEN's Otsu cutoff (EpiPEN/homography/homography_cutoff.py), installed outside the env with
# pip --no-deps --target (see README.md, setup); the mage env itself is unchanged.
export PYTHONPATH=/n/fs/scratch/hl9442/pylibs/skimage${PYTHONPATH:+:$PYTHONPATH}
