# Source this in every PlanarGS job/script (login node and compute nodes).
export PGS_ENV=/scratch/htc/skhawari/envs/medtech/planargs
export PGS_SRC=/scratch/htc/skhawari/envs/medtech/src/planargs
export PGS_DATA=/scratch/htc/skhawari/envs/medtech/data/planargs
export PGS_WORK=/scratch/htc/skhawari/medtech_or/methods/planargs
export PATH=$PGS_ENV/bin:$PATH
export CUDA_HOME=$PGS_ENV
export LD_LIBRARY_PATH=$PGS_ENV/lib:${LD_LIBRARY_PATH:-}
export TORCH_HOME=$PGS_DATA/torch_home
export HF_HOME=$PGS_DATA/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MPLBACKEND=Agg
export PYTHONNOUSERSITE=1
export CKPT_MV=$PGS_DATA/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth
export CKPT_DET=$PGS_DATA/groundingdino_swint_ogc.pth
export CKPT_SEG=$PGS_DATA/sam_vit_h_4b8939.pth
