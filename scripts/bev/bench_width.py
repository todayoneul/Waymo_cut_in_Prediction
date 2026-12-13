"""Experiment 4 cost on the GPU: parameters, FLOPs, train-step peak memory and time, inference latency."""
import json
import statistics
import sys
import time
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train


def build(width):
    return train.network(35, "20cm", width, .2, True, model_type="resnet", time_head=True,
                         target_crop=True, time_detach=True)


def timed(fn, repeats):
    out = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        out.append(time.perf_counter() - start)
    return statistics.median(out)


def main():
    out = Path(sys.argv[1])
    device = "cuda"
    result = dict(batch=64, input="35x240x480 + 35x80x200, 5% occupied", gpu=torch.cuda.get_device_name(), widths={})
    for width in (32, 48, 64):
        torch.manual_seed(1729)
        model = build(width).to(device)
        x = (torch.rand(64, 35, 240, 480, device=device) < .05).float()
        c = (torch.rand(64, 35, 80, 200, device=device) < .05).float()
        y = torch.randint(0, 2, (64,), device=device).float()
        t = torch.rand(64, device=device) * 3
        model.eval()
        with FlopCounterMode(display=False) as counter, torch.no_grad():
            model(x[:1], c[:1])
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)

        def step():
            out = model(x, c)
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(out[:, 0], y)
                    + torch.nn.functional.smooth_l1_loss(3 * torch.sigmoid(out[:, 1]), t))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        model.train()
        for _ in range(3):
            step()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        step()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
        step_s = timed(step, 20)
        model.eval()
        with torch.inference_mode():
            for _ in range(10):
                model(x, c)
            infer_s = timed(lambda: model(x, c), 50)
        result["widths"][str(width)] = dict(
            channels=[width, 2 * width, 4 * width], parameters=sum(p.numel() for p in model.parameters()),
            forward_gflops_per_sample=counter.get_total_flops() / 1e9, train_step_peak_gib=peak / 2**30,
            train_step_ms=step_s * 1e3, inference_ms_per_batch=infer_s * 1e3)
        del model, optimizer, x, c
        torch.cuda.empty_cache()
        print(width, result["widths"][str(width)], flush=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
