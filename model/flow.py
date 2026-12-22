"""Latent data preparation, flow matching and two distinct evaluation controls."""
import torch
from torch.nn import functional as F

from .network import KEEP


def encode(example, encode_video):
    """Prepare one example. encode_video maps B,C,T,H,W in [-1,1] to Wan latents."""
    def video(key):
        return example[key].permute(0, 4, 1, 2, 3).float()/127.5 - 1

    def padded(x):
        return torch.cat((x[:, :, :1], x), dim=2)

    def pair(a, b):
        return torch.cat([encode_video(a), encode_video(b)], dim=2)

    render, prev = video("render"), padded(video("render_history"))
    return dict(target=encode_video(video("target")),
                reference=torch.cat([encode_video(frame) for frame in
                                     video("reference").split(1, dim=2)], dim=2),
                history=encode_video(padded(video("history"))),
                render=pair(render, prev),
                white=pair(torch.ones_like(render), torch.ones_like(prev)),
                text=example["text"])


def shift(u):
    return 5*u / (1+4*u)


def anchor(x, truth):
    return torch.cat((truth[:, :, :1], x[:, :, 1:]), dim=2)


def objective(model, batch, generator):
    z = batch["target"]
    t = shift(torch.rand((), generator=generator, device=z.device))
    noise = torch.randn(z.shape, device=z.device, dtype=z.dtype, generator=generator)
    x = anchor((1-t)*z + t*noise, z)
    prediction = model(x, t, batch)
    return F.mse_loss(prediction[:, :, 1:].float(), (noise-z)[:, :, 1:].float())


@torch.no_grad()
def sample(model, batch, noise, steps, zero=False, probes=()):
    """Only the anchor is read from target. Probe predictions never change the trajectory."""
    if steps < 1 or any(p < 1 or p > steps for p in probes):
        raise ValueError("Invalid sampling or probe step")
    if noise.shape != batch["target"].shape:
        raise ValueError("Initial noise and target shapes must match")
    x = anchor(noise, batch["target"])
    schedule = shift(torch.linspace(1, 0, steps+1, device=x.device))
    snapshots = {}
    for i, (now, nxt) in enumerate(zip(schedule[:-1], schedule[1:]), start=1):
        v = model(x, now, batch, zero=zero)
        if i in probes:
            for keep in KEEP:
                velocity = v if keep == "all" else model(x, now, batch, zero=zero, keep=keep)
                snapshots[f"{i}_{keep}"] = anchor(x-now*velocity, x).cpu()
        x = anchor(x+(nxt-now)*v, x)
    return x, snapshots


@torch.no_grad()
def score(pred, truth, valid, perceptual):
    """Single decoded clip, T,H,W,3 in [0,255]. Supply lpips.LPIPS(net='alex').eval()."""
    if (pred.shape != truth.shape or pred.ndim != 4 or pred.shape[-1] != 3
            or valid.shape != pred.shape[1:3] or valid.dtype != torch.bool
            or not valid.any() or len(pred) != 33):
        raise ValueError("Expected 33 RGB frames and a nonempty boolean spatial mask")
    x, y = pred[1:].float(), truth[1:].float()
    mse = (x[:, valid].double() - y[:, valid].double()).square().mean()
    psnr = 10*torch.log10(255**2 / mse.clamp_min(1e-9))

    def normalize(a):
        return a.masked_fill(~valid[None, :, :, None], 0).permute(0, 3, 1, 2)/127.5 - 1

    values = [perceptual(normalize(a), normalize(b)).flatten()
              for a, b in zip(x.split(8), y.split(8))]
    return psnr.item(), torch.cat(values).mean().item()
