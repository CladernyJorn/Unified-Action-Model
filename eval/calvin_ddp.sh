

export MESA_GL_VERSION_OVERRIDE=4.1
export TORCH_NCCL_BLOCKING_WAIT=1
export NCCL_BLOCKING_WAIT=1
# export CUDA_VISIBLE_DEVICES=1

ckpt_dir=$1
GPUS_PER_NODE=4
MASTER_PORT=$(python3 -c "import socket; s=socket.socket(); s.bind(('', 0)); print(s.getsockname()[1]); s.close()")
torchrun --nnodes=1 --nproc_per_node=$GPUS_PER_NODE --master_port=$MASTER_PORT --rdzv_conf timeout=180000000 eval/evaluate_ddp.py \
--ckpt_path $ckpt_dir
