import numpy as np
import torch
from tqdm import tqdm


def train_loop(loader, model, optimizer, loss_fn, scaler, device):
    device_type = device.split(":")[0]
    loop = tqdm(loader)
    losses = []

    for batch in loop:
        x = batch["image"].to(device)    # (B,1,D,H,W)
        y = batch["label"].to(device)    # (B,D,H,W)

        with torch.amp.autocast(device_type=device_type):
            pred = model(x)
            loss = loss_fn(pred.float(), y.unsqueeze(1).long())

        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        loop.set_postfix(train_loss=loss.item())
        losses.append(loss.item())

    return np.mean(losses)
