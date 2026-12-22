"""Train and evaluate the conditioning model from encoded video windows."""
import argparse
from contextlib import nullcontext
from pathlib import Path

import torch

from .network import Generator, Shape, SMALL
from .flow import objective, sample


def load(path, device):
    return torch.load(path, map_location=device, weights_only=True)


def save_trainable(model, path):
    state = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
    torch.save(state, path)


def restore(model, path):
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    state = load(path, "cpu")
    if params.keys() != state.keys():
        raise ValueError("Checkpoint does not match the selected training arm.")
    with torch.no_grad():
        for name, p in params.items():
            if p.shape != state[name].shape:
                raise ValueError(name)
            p.copy_(state[name])


def synthetic():
    # Tiny spatial grid, real temporal layout. Never used in the report scores.
    def rand(t):
        return torch.randn(1, 16, t, 4, 4)
    return dict(target=rand(9), history=rand(3), reference=rand(8),
                render=rand(12), white=rand(12), text=torch.randn(1, 5, SMALL.text))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, help="Native Wan DiT .safetensors folder")
    parser.add_argument("--train", type=Path, help="Directory of pre-encoded .pt windows")
    parser.add_argument("--eval", type=Path, help="Evaluation .pt window")
    parser.add_argument("--start", type=Path, help="Branch and gates from a shared starting point")
    parser.add_argument("--resume-adapted", type=Path, help="LoRA, branch and gates for inference")
    parser.add_argument("--lora", action="store_true")
    parser.add_argument("--updates", type=int, default=0)
    parser.add_argument("--batch", type=int, default=8, help="Windows accumulated per update")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--probe", nargs="*", type=int, default=[])
    parser.add_argument("--seed", type=int, default=3407, help="Initialization and training streams")
    parser.add_argument("--eval-seed", type=int, default=3438, help="Paired inference noise only")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--demo", action="store_true", help="Use a small random model and a mock window")
    args = parser.parse_args()
    if args.updates < 0 or min(args.batch, args.steps) <= 0:
        parser.error("Invalid number of updates, steps or batch size")
    if args.resume_adapted and (args.start or args.updates or not args.lora):
        parser.error("--resume-adapted requires --lora and evaluation only")
    if args.demo:
        if args.train or args.weights or args.eval:
            parser.error("Do not mix demo data with external inputs")
        torch.set_num_threads(1)
    elif not args.weights or not args.eval or (args.updates and not args.train):
        parser.error("Supply --weights and --eval, plus --train when training")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("Use a new or empty output directory")
    args.out.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(3407 if args.demo else args.seed)
    device = torch.device(args.device)
    model = Generator(SMALL if args.demo else Shape(), args.weights, recompute=not args.demo)
    demo = synthetic() if args.demo else None
    if args.start:
        restore(model, args.start)
    if args.lora:
        model.add_adapters()
    if args.resume_adapted:
        restore(model, args.resume_adapted)
    model.to(device)

    def window(path):
        batch = demo if args.demo else load(path, "cpu")
        return {k: v.to(device=device, dtype=torch.float32) for k, v in batch.items()}

    def precision():
        return (torch.autocast("cuda", dtype=torch.bfloat16) if args.device == "cuda"
                else nullcontext())

    if args.updates:
        files = [None] if args.demo else sorted(args.train.glob("*.pt"))
        if not files:
            parser.error("No training windows")
        order = torch.Generator().manual_seed(args.seed)
        rng = torch.Generator(device=device).manual_seed(args.seed+1)
        opt = model.optimizer()
        model.train()
        for step in range(args.updates):
            opt.zero_grad(set_to_none=True)
            total = 0.
            for _ in range(args.batch):
                index = torch.randint(len(files), (), generator=order).item()
                with precision():
                    loss = objective(model, window(files[index]), rng) / args.batch
                loss.backward()
                total += loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            print(f"Update {step+1}: {total:.6f}")
        save_trainable(model, args.out / "trainable.pt")
    model.eval()
    batch = window(args.eval)
    rng = torch.Generator(device=device).manual_seed(args.eval_seed)
    noise = torch.randn(batch["target"].shape, device=device, generator=rng)
    with precision():
        render, probes = sample(model, batch, noise, args.steps, probes=args.probe)
        zero, _ = sample(model, batch, noise, args.steps, zero=True)
    torch.save(dict(render=render.cpu(), zero=zero.cpu(), **probes), args.out / "predictions.pt")
    print("Demo tensors only." if args.demo else "Encoded predictions saved.", tuple(render.shape))


if __name__ == "__main__":
    main()
