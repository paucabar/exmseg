import torch


def save_checkpoint(state, filename="model_checkpoint.pth.tar"):
    torch.save(state, filename)


def load_checkpoint(checkpoint, model, optimizer):
    model.load_state_dict(checkpoint["state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    last_epoch = checkpoint["epoch"]
    train_loss = checkpoint["train_loss"]
    val_loss = checkpoint["val_loss"]
    dice_history = checkpoint["dice_history"]
    mean_dice_history = checkpoint["mean_dice_history"]
    best_score = checkpoint["best_score"]
    print(f"Loaded checkpoint from epoch {last_epoch}")
    return last_epoch, train_loss, val_loss, dice_history, mean_dice_history, best_score
