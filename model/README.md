# Conditioning model

This implementation starts with video latents and text embeddings. It includes the actual block layout, time and position encodings, copied control blocks, gated attention, training objective, optimizer, rank-eight adapters, Euler sampling, fixed-state probes and score functions. It needs neither a separate project checkout nor private imports. The CPU example in the top-level README uses the same operations at smaller width.

## From frames to tensors

`flow.encode(example, encode_video)` accepts RGB tensors in [0,255] with axes batch, frames, height, width, channels. Pass a callable wrapping the pretrained Wan 2.1 video encoder: input is B,C,T,H,W normalized to [-1,1], output is the model's normalized latent. Each reference is encoded separately. History is padded by repeating its first frame. Text is passed through from the caller. The driver consumes one saved dictionary per `.pt` file, created with `torch.save`. Provide batched floating point tensors:

| Key | Shape for a full window | Meaning |
| --- | --- | --- |
| `target` | 1,16,9,60,104 | 33 recorded frames; at inference only the first latent is read |
| `reference` | 1,16,8,60,104 | Eight reference photographs |
| `history` | 1,16,3,60,104 | Eight preceding frames after padding and encoding |
| `render` | 1,16,12,60,104 | Encoded 33 rendered views, followed by the eight earlier rendered views |
| `white` | Same as render | VAE encoding of all-white views in the same layout |
| `text` | 1,L,4096 | UMT5 sequence embedding with L tokens |

The raw RGB keys for `encode` are `target`, `reference`, `history`, `render` (33 views), `render_history` (eight) and the already encoded `text`. Use a common 832 by 480 camera grid. The caller supplies the renderings; this package studies injection after rendering. A window chosen for testing should be prepared independently of training, with the scored future frames excluded from reference selection and reconstruction.

## Components

- `layers.py` adapts the Wan blocks, control initializers and attention gates from [Microsoft's Mirage implementation](https://github.com/microsoft/LatentSpatialMemory/tree/b2cd7383140ca0e11cbb0bc9594a7c8286b6a427). See `LICENSE`. PyTorch scaled dot product attention replaces optional attention kernels.
- `network.py` uses patches of 1 by 2 by 2. Self-attention processes target tokens alone, then adds gated differences from attending jointly to target and reference, or target and history. Each gate starts at zero and is passed through tanh. The control input concatenates 16 rendering channels, 16 white channels and 64 zeros. Its eight blocks copy every fifth frozen block. Their projections start at zero. The eight outputs reach target and history tokens after the corresponding backbone blocks. One-based block numbers in the paper correspond to zero-based indices 0,5,...,35.
- `flow.py` samples a uniform u and uses t = 5u/(1+4u). Only future target positions contribute to the flow loss. Euler sampling follows the same shifted grid from one to zero. A probe uses the one-step estimate x - t*v and leaves the full trajectory unchanged. `score` accepts decoded 33,H,W,3 frames in [0,255], a boolean H,W mask and a caller-supplied AlexNet LPIPS callable. Install `lpips` with matching TorchVision and its weights only for this optional calculation.
- `run.py` reads encoded windows and writes trainable weights and latent predictions. For the public [Wan 2.1 VACE 14B](https://huggingface.co/Wan-AI/Wan2.1-VACE-14B) checkpoint, point `--weights` to a directory containing only the native DiT safetensors shards (keys such as `blocks.0.self_attn.q.weight`, not a converted Diffusers directory). The loader checks names and shapes and skips pretrained VACE parameters. Decoding the resulting latents requires the corresponding external Wan VAE.

## Running with your own encoded windows

The following commands describe the interface, not the CPU demo. Supply `weights/`, `train/*.pt` and `heldout.pt` as above. Choose new output directories for each run.

```sh
python -m model.run --device cuda --weights weights --train train --eval heldout.pt --eval-seed 3438 --updates 4000 --out runs/initial
python -m model.run --device cuda --weights weights --eval heldout.pt --eval-seed 3438 --start runs/initial/trainable.pt --steps 60 --probe 1 30 51 55 60 --out runs/probes
python -m model.run --device cuda --weights weights --train train --eval heldout.pt --eval-seed 3438 --start runs/initial/trainable.pt --steps 60 --updates 256 --seed 3408 --out runs/control
python -m model.run --device cuda --weights weights --train train --eval heldout.pt --eval-seed 3438 --start runs/initial/trainable.pt --steps 60 --updates 256 --seed 3408 --lora --out runs/adapt
```

Both continuation commands use identical random streams for data selection, noise levels and training noise. The model uses separate generator objects so initialization of LoRA does not change these streams. A loaded `--start` contains control and gate parameters only. To evaluate an adapted checkpoint, use `--lora --resume-adapted runs/adapt/trainable.pt` without `--start` or training updates. The independent `--eval-seed` argument is held at 3438 (Park) in all examples. Change it to 3407 for Street in every arm. The training seed only controls training randomness in the demo, whose synthetic inputs and starting weights are fixed.

## Original training and compute

The pretrained backbone used width 5,120, 40 heads, 40 blocks and feed-forward width 13,824. LoRA used rank = alpha = 8, zero dropout and all self-attention and cross-attention Q/K/V/output projections plus two feed-forward projections per block (400 matrices; 38,338,560 additional trainable parameters). Both runs used AdamW, betas (0.9, 0.999), epsilon 1e-8, clip norm 1, learning rates 2.828427e-5 for the branch, 2.828427e-3 for the gates and 1e-4 for LoRA. Weight decay was 0.01 except for zero on gates.

The original pool had 7,950 windows. It sampled available point, Gaussian or simulated scan renderings in relative proportions 3:1:1, used text dropout 0.1, and replaced eligible starting and history frames with earlier model outputs with probability 0.25. The original run used data-order seed 3407, global batch eight, eight H200 GPUs and 4,000 initial updates. The two continuations used four H200 GPUs each for 2:50:15 and 2:59:49 (23.34 GPU-hours combined, excluding evaluation). The paired initial loss agreed before the first update. In the adaptation study, evaluation used a saved initial noise tensor per clip, BF16 model operations and an FP32 Euler state. The separate fixed-state probes used recorded BF16 states and FP32 clean estimates. The portable driver uses FP32 states, including when probing.

This portable driver samples uniformly from the supplied, already prepared windows and accumulates a batch serially. The original data selection, text dropout and optional starting-frame replacements must be reflected in the prepared windows if desired. It is a single-device reference implementation, not the distributed training system. Full-width FP32 parameters alone need roughly 70 GB, before gradients, optimizer, activations and CPU loading overhead. Full-scale training requires substantial additional memory or sharding. Only the reduced CPU path was executed for this package; the large GPU commands have not been validated end to end.
