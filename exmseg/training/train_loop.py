import numpy as np
import torch
from tqdm import tqdm


def train_loop(loader, model, optimizer, loss_fn, scaler, device, max_grad_norm=1.0):
    device_type = device.split(":")[0]
    loop = tqdm(loader)
    losses = []
    n_skipped = 0

    for batch in loop:
        x = batch["image"].to(device)    # (B,1,D,H,W)
        y = batch["label"].to(device)    # (B,D,H,W)

        # bfloat16, not the fp16 default: fp16's max representable value (65504)
        # overflows occasionally on 512px patches (larger InstanceNorm sums / bigger
        # intermediate activations), producing NaN losses that corrupted training.
        # bf16 has ~fp32's dynamic range (~3.4e38), eliminating that overflow.
        with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16):
            pred = model(x)
            loss = loss_fn(pred.float(), y.unsqueeze(1).long())

        # Occasional patches produce a non-finite forward loss (isolated numerical
        # hiccup, not systemic — dice/val stay healthy around these). Gradient
        # clipping alone can't help here since it only bounds large-but-finite
        # gradients; a NaN loss yields a NaN gradient that clipping just passes
        # through, and one unlucky occurrence permanently corrupts the weights
        # (observed: model went permanently NaN mid-run despite clipping).
        # Skip the step entirely instead of letting it through.
        if not torch.isfinite(loss):
            n_skipped += 1
            optimizer.zero_grad()
            loop.set_postfix(train_loss="skipped (non-finite)")
            continue

        optimizer.zero_grad()
        scaler.scale(loss).backward()
        # Unscale before clipping so the norm threshold applies to real (fp32) gradients,
        # not the AMP-scaled ones. Guards against the occasional large/exploding gradient
        # pushing weights to NaN (observed with 512px patches, no clipping).
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        scaler.step(optimizer)
        scaler.update()

        loop.set_postfix(train_loss=loss.item())
        losses.append(loss.item())

    if n_skipped:
        print(f"  Skipped {n_skipped} batch(es) with non-finite loss this epoch.")

    return np.mean(losses) if losses else float("nan")
