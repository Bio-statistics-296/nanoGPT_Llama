"""
Llama training script — supports Dense and MoE modes.

Quick start (Dense, single GPU):
  $ python train_llama.py --batch_size=32 --compile=False

Quick start (MoE, single GPU):
  $ python train_llama.py --use_moe=True --batch_size=8 --compile=False

DDP on 4 GPUs:
  $ torchrun --standalone --nproc_per_node=4 train_llama.py

Test with Shakespeare (fast validation):
  $ python train_llama.py --dataset=shakespeare --n_layer=4 --n_head=4 --n_embd=256 --max_iters=500
"""

import os
import time
import math
import pickle
from contextlib import nullcontext

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group

from model_llama import LlamaConfig, Llama

# ──────────────────────────────────────────────────────────────────────────────
# Default config — MoE 1.23B Llama (4090 24GB)
#   Total params: ~1.23B, Active per token: ~200M
# ──────────────────────────────────────────────────────────────────────────────
out_dir = 'out_llama'
eval_interval = 2000       # how often to evaluate on val set
ckpt_interval = 500        # how often to save checkpoint (indep. of eval)
log_interval = 1
eval_iters = 200
eval_only = False
always_save_checkpoint = True
init_from = 'scratch'

# wandb
wandb_log = False
wandb_project = 'llama'
wandb_run_name = 'llama-moe-1.23B'

# Data
dataset = 'openwebtext'
gradient_accumulation_steps = 20  # scaled by DDP world size
batch_size = 4
block_size = 2048

# Model — MoE 1.23B (active ~200M)
n_layer = 20
n_head = 16        # Q heads
n_kv_head = 4      # K/V heads (GQA: n_head // n_kv_head = 4 groups)
n_embd = 1280
hidden_dim = None   # None → auto 8/3 * n_embd = 3413 → rounded 3456
dropout = 0.0
bias = False

# RoPE
rope_theta = 10000.0

# MoE
use_moe = True
num_experts = 8
moe_top_k = 2
moe_layers = None    # None → auto: every other layer, skip first & last
aux_loss_alpha = 0.01

# Optimizer
learning_rate = 6e-4
max_iters = 600000
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0

# LR schedule
decay_lr = True
warmup_iters = 2000
lr_decay_iters = 600000
min_lr = 6e-5

# DDP
backend = 'nccl'

# System
device = 'cuda'
dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16'
compile = True

# ──────────────────────────────────────────────────────────────────────────────
# Config overrides (command line / config file)
# ──────────────────────────────────────────────────────────────────────────────
config_keys = [
    k for k, v in globals().items()
    if not k.startswith('_') and isinstance(v, (int, float, bool, str))
]
exec(open('configurator.py').read())
config = {k: globals()[k] for k in config_keys}

# ──────────────────────────────────────────────────────────────────────────────
# DDP setup
# ──────────────────────────────────────────────────────────────────────────────
ddp = int(os.environ.get('RANK', -1)) != -1
if ddp:
    init_process_group(backend=backend)
    ddp_rank = int(os.environ['RANK'])
    ddp_local_rank = int(os.environ['LOCAL_RANK'])
    ddp_world_size = int(os.environ['WORLD_SIZE'])
    device = f'cuda:{ddp_local_rank}'
    torch.cuda.set_device(device)
    master_process = ddp_rank == 0
    seed_offset = ddp_rank
    assert gradient_accumulation_steps % ddp_world_size == 0
    gradient_accumulation_steps //= ddp_world_size
else:
    master_process = True
    seed_offset = 0
    ddp_world_size = 1

tokens_per_iter = gradient_accumulation_steps * ddp_world_size * batch_size * block_size
if master_process:
    print(f"Tokens per iteration: {tokens_per_iter:,}")

if master_process:
    os.makedirs(out_dir, exist_ok=True)

torch.manual_seed(1337 + seed_offset)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

device_type = 'cuda' if 'cuda' in device else 'cpu'
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

# ──────────────────────────────────────────────────────────────────────────────
# Data loader
# ──────────────────────────────────────────────────────────────────────────────
data_dir = os.path.join('data', dataset)

def get_batch(split):
    data = np.memmap(
        os.path.join(data_dir, f'{split}.bin'), dtype=np.uint16, mode='r'
    )
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([
        torch.from_numpy((data[i:i + block_size]).astype(np.int64)) for i in ix
    ])
    y = torch.stack([
        torch.from_numpy((data[i + 1:i + 1 + block_size]).astype(np.int64)) for i in ix
    ])
    if device_type == 'cuda':
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    return x, y

# ──────────────────────────────────────────────────────────────────────────────
# Model init
# ──────────────────────────────────────────────────────────────────────────────
iter_num = 0
best_val_loss = 1e9

meta_path = os.path.join(data_dir, 'meta.pkl')
meta_vocab_size = None
if os.path.exists(meta_path):
    with open(meta_path, 'rb') as f:
        meta = pickle.load(f)
    meta_vocab_size = meta['vocab_size']
    print(f"Found vocab_size = {meta_vocab_size} ({meta_path})")

model_args = dict(
    n_layer=n_layer, n_head=n_head, n_kv_head=n_kv_head, n_embd=n_embd,
    block_size=block_size, bias=bias, vocab_size=None, dropout=dropout,
    hidden_dim=hidden_dim, rope_theta=rope_theta,
    use_moe=use_moe, num_experts=num_experts, moe_top_k=moe_top_k,
    moe_layers=moe_layers, aux_loss_alpha=aux_loss_alpha,
)

if init_from == 'scratch':
    print("Initializing new Llama model from scratch")
    if meta_vocab_size is None:
        print("  defaulting vocab_size to 50304 (GPT-2 padded)")
    model_args['vocab_size'] = meta_vocab_size if meta_vocab_size is not None else 50304
    llamaconf = LlamaConfig(**model_args)
    model = Llama(llamaconf)
elif init_from == 'resume':
    print(f"Resuming training from {out_dir}")
    # Prefer latest periodic checkpoint; fall back to best/legacy
    ckpt_path = os.path.join(out_dir, 'ckpt_latest.pt')
    if not os.path.exists(ckpt_path):
        ckpt_path = os.path.join(out_dir, 'ckpt_best.pt')
    if not os.path.exists(ckpt_path):
        ckpt_path = os.path.join(out_dir, 'ckpt.pt')
    print(f"  Loading: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location=device)
    checkpoint_model_args = checkpoint['model_args']
    for k in [
        'n_layer', 'n_head', 'n_kv_head', 'n_embd', 'block_size', 'bias',
        'vocab_size', 'hidden_dim', 'rope_theta',
        'use_moe', 'num_experts', 'moe_top_k', 'moe_layers', 'aux_loss_alpha',
    ]:
        if k in checkpoint_model_args:
            model_args[k] = checkpoint_model_args[k]
    llamaconf = LlamaConfig(**model_args)
    model = Llama(llamaconf)
    state_dict = checkpoint['model']
    unwanted_prefix = '_orig_mod.'
    for k, v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
    model.load_state_dict(state_dict)
    iter_num = checkpoint['iter_num']
    best_val_loss = checkpoint['best_val_loss']
else:
    raise ValueError(f"Unknown init_from: {init_from}")

# Crop block_size if requested (RoPE buffers are already sized to config.block_size;
# a smaller runtime block_size just uses shorter cos/sin slices — no surgery needed)
if block_size < model.config.block_size:
    model.config.block_size = block_size
    model_args['block_size'] = block_size

model.to(device)

# ──────────────────────────────────────────────────────────────────────────────
# Optimizer + GradScaler
# ──────────────────────────────────────────────────────────────────────────────
scaler = torch.cuda.amp.GradScaler(enabled=(dtype == 'float16'))
optimizer = model.configure_optimizers(weight_decay, learning_rate, (beta1, beta2), device_type)
if init_from == 'resume':
    optimizer.load_state_dict(checkpoint['optimizer'])
checkpoint = None  # free memory

# Compile
if compile:
    print("Compiling model... (takes ~1 minute)")
    unoptimized_model = model
    model = torch.compile(model)

# DDP wrapper
if ddp:
    model = DDP(model, device_ids=[ddp_local_rank])

# ──────────────────────────────────────────────────────────────────────────────
# Evaluation
# ──────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            with ctx:
                _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

# ──────────────────────────────────────────────────────────────────────────────
# LR scheduler (cosine with warmup)
# ──────────────────────────────────────────────────────────────────────────────
def get_lr(it):
    if it < warmup_iters:
        return learning_rate * (it + 1) / (warmup_iters + 1)
    if it > lr_decay_iters:
        return min_lr
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)

# ──────────────────────────────────────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────────────────────────────────────
if wandb_log and master_process:
    import wandb
    wandb.init(project=wandb_project, name=wandb_run_name, config=config)

# ──────────────────────────────────────────────────────────────────────────────
# Training loop
# ──────────────────────────────────────────────────────────────────────────────
X, Y = get_batch('train')
t0 = time.time()
local_iter_num = 0
raw_model = model.module if ddp else model
running_mfu = -1.0

while True:
    # LR schedule
    lr = get_lr(iter_num) if decay_lr else learning_rate
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    # ── Evaluation (every eval_interval) ──
    if iter_num % eval_interval == 0 and master_process:
        losses = estimate_loss()
        print(f"step {iter_num}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
        if wandb_log:
            wandb.log({
                "iter": iter_num,
                "train/loss": losses['train'],
                "val/loss": losses['val'],
                "lr": lr,
                "mfu": running_mfu * 100,
            })
        # Update best and save best checkpoint
        if losses['val'] < best_val_loss:
            best_val_loss = losses['val']
            if iter_num > 0:
                checkpoint = {
                    'model': raw_model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'model_args': model_args,
                    'iter_num': iter_num,
                    'best_val_loss': best_val_loss,
                    'config': config,
                }
                print(f"Saving best checkpoint (val={best_val_loss:.4f}) → {out_dir}/ckpt_best.pt")
                torch.save(checkpoint, os.path.join(out_dir, 'ckpt_best.pt'))

    # ── Periodic checkpoint (every ckpt_interval, independent of eval) ──
    if iter_num > 0 and iter_num % ckpt_interval == 0 and master_process:
        checkpoint = {
            'model': raw_model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'model_args': model_args,
            'iter_num': iter_num,
            'best_val_loss': best_val_loss,
            'config': config,
        }
        print(f"Saving periodic checkpoint (step {iter_num}) → {out_dir}/ckpt_latest.pt")
        torch.save(checkpoint, os.path.join(out_dir, 'ckpt_latest.pt'))
    if iter_num == 0 and eval_only:
        break

    # ── Forward + backward (gradient accumulation) ──
    for micro_step in range(gradient_accumulation_steps):
        if ddp:
            model.require_backward_grad_sync = (micro_step == gradient_accumulation_steps - 1)
        with ctx:
            logits, loss = model(X, Y)
            loss = loss / gradient_accumulation_steps
        # Prefetch next batch
        X, Y = get_batch('train')
        scaler.scale(loss).backward()

    # Gradient clipping
    if grad_clip != 0.0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

    # Optimizer step
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)

    # ── Timing ──
    t1 = time.time()
    dt = t1 - t0
    t0 = t1
    if iter_num % log_interval == 0 and master_process:
        lossf = loss.item() * gradient_accumulation_steps
        if local_iter_num >= 5:
            mfu = raw_model.estimate_mfu(batch_size * gradient_accumulation_steps, dt)
            running_mfu = mfu if running_mfu == -1.0 else 0.9 * running_mfu + 0.1 * mfu
        print(f"iter {iter_num}: loss {lossf:.4f}, time {dt*1000:.2f}ms, "
              f"lr {lr:.2e}, mfu {running_mfu*100:.2f}%")

    iter_num += 1
    local_iter_num += 1

    if iter_num > max_iters:
        break

if ddp:
    destroy_process_group()
