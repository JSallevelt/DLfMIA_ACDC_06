import wandb
import yaml

with open("configs/config.yaml") as f:
    config = yaml.safe_load(f)
    if config["task"] == "segmentation":
        config = config.get("segmentation")
    elif config["task"] == "classification":
        config = config.get("classification")

class WandB():
    def __init__(self):
        wandb.init(
            project=config["wandb"]["project"],
            name=config["wandb"]["run_name"],
            config=config
        )

    def log(self, epoch, train_loss, val_loss, avg_dice=None, avg_mean_dice=None):
        if avg_dice is not None and avg_mean_dice is not None:
            wandb.log({
                "train_loss": train_loss,
                "val_loss": val_loss,
                "epoch": epoch+1,
                "dice_RV": avg_dice[1],
                "dice_MYO": avg_dice[2],
                "dice_LV": avg_dice[3],
                "average_mean_dice": avg_mean_dice
            })
        else:
            wandb.log({
            "train_loss": train_loss,
            "val_loss": val_loss,
            "epoch": epoch+1
            })