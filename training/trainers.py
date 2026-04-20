from tqdm import tqdm
import torch
import torch.optim as optim
import yaml
import numpy as np
from sklearn.metrics import accuracy_score

from data.preprocessing import SegmentationPreprocesser, ClassificationPreprocesser
from utils.losses import LossFunctions

with open("configs/config.yaml") as f:
    config = yaml.safe_load(f)

class SegmentationTrainer():
    def __init__(self, model, device, wb):
        self.config = config.get("segmentation")
        self.model = model                      # Model to train
        self.device = device                    # Device (GPU or CPU)
        self.wb = wb                            # Weights and Biases to log loss
        self.prep = SegmentationPreprocesser()  # Initialise preprocesser

        self.train_loader, self.val_loader = self.prep.get_dataloader(      # Create data loaders
            self.config["data"]["training_dir"],
            loader_type="train"
        )

        self.optimizer = optim.AdamW(       # Create optimiser
            model.parameters(),
            lr=self.config["training"]["learning_rate"],
            weight_decay=self.config["training"]["weight_decay"]
        )

        losses = LossFunctions()
        self.loss_function = losses.get_loss_function(self.config["training"]["loss_function"])    # Define loss function

    def dice_per_label(self, preds, targets, labels=(1, 2, 3), epsilon=1e-6):
        """
        Computes Dice score for each label:
        1 = RV
        2 = MYO
        3 = LV
        """
        dice_scores = {}

        for label in labels:
            pred_mask = (preds == label).float()
            target_mask = (targets == label).float()

            intersection = (pred_mask * target_mask).sum()
            union = pred_mask.sum() + target_mask.sum()

            dice = (2.0 * intersection + epsilon) / (union + epsilon)
            dice_scores[label] = dice.item()

        mean_dice = sum(dice_scores.values()) / len(dice_scores)
        return dice_scores, mean_dice

    def train(self):
        print() # Line break in console

        # Loop over all epochs
        for epoch in range(self.config["training"]["epochs"]):
            # ---- Training the model ----
            self.model.train()  # Set model to training mode
            train_loss = 0      # Variable to store total training loss

            # Loop through all training batches
            for batch in tqdm(self.train_loader, desc=f"Training epoch {epoch+1}", leave=False):

                # Move images and masks to the selected device
                images = batch["img"].to(self.device)
                masks = batch["mask"].to(self.device)

                # Ensure masks have a channel dimension
                if masks.ndim == 3:
                    masks = masks.unsqueeze(1)
                
                # Forward pass: model predicts the output
                outputs = self.model(images)

                # Calculate loss between prediction and target mask
                loss = self.loss_function(outputs, masks)

                # Reset gradients from previous step
                self.optimizer.zero_grad()

                # Compute gradients using backpropagation
                loss.backward()

                # Update model weights
                self.optimizer.step()

                # Add batch loss to total training loss
                train_loss += loss.item()
            
            # Calculate average training loss for this epoch
            train_loss /= len(self.train_loader)

            # ---- Validating the model ----
            self.model.eval()   # Set model to evaluation mode
            val_loss = 0        # Variable to store total validation loss

            total_dice = {1: 0.0, 2: 0.0, 3: 0.0}
            total_mean_dice = 0.0
            num_val_batches = 0

            with torch.no_grad():
                # Loop through all validation batches
                for batch in tqdm(self.val_loader, desc=f"Validation epoch {epoch+1}", leave=False):

                    # Move images and masks to the selected device
                    images = batch["img"].to(self.device)
                    masks = batch["mask"].to(self.device)

                    # Keep a copy for Dice before possible shape changes
                    masks_for_dice = masks.clone()

                    # Ensure masks have a channel dimension
                    if masks.ndim == 3:
                        masks = masks.unsqueeze(1)

                    # Forward pass to get model predictions
                    outputs = self.model(images)

                    # Calculate validation loss
                    loss = self.loss_function(outputs, masks)

                    # Add batch loss to total validation loss
                    val_loss += loss.item()

                     # Convert model output to predicted labels
                    preds = torch.argmax(outputs, dim=1)

                    # Make sure target shape matches preds shape
                    if masks_for_dice.ndim > preds.ndim:
                        masks_for_dice = masks_for_dice.squeeze(1)

                    masks_for_dice = masks_for_dice.long()

                    batch_dice, batch_mean_dice = self.dice_per_label(preds, masks_for_dice)

                    for label in total_dice:
                        total_dice[label] += batch_dice[label]

                    total_mean_dice += batch_mean_dice
                    num_val_batches += 1

                # Calculate average validation loss
                val_loss /= len(self.val_loader)

                avg_dice = {
                label: total_dice[label] / num_val_batches
                for label in total_dice
                }
                avg_mean_dice = total_mean_dice / num_val_batches
                
                # Print training and validation results for this epoch
                self.print_epoch_info(epoch, train_loss, val_loss, avg_dice, avg_mean_dice)
                # Log results to Weights & Biases
                self.wb.log(epoch, train_loss, val_loss, avg_dice, avg_mean_dice)
                
    # Display epoch results in the console
    def print_epoch_info(self, epoch, train_loss, val_loss, avg_dice, avg_mean_dice):
     print(
         f"Epoch {epoch+1}: "
         f"Train Loss={train_loss:.4f}, "
         f"Val Loss={val_loss:.4f}, "
         f"Dice RV={avg_dice[1]:.4f}, "
         f"Dice MYO={avg_dice[2]:.4f}, "
         f"Dice LV={avg_dice[3]:.4f}, "
         f"Mean Dice={avg_mean_dice:.4f}"
     )



class ClassificationTrainer():
    def __init__(self, model, wb):
        self.config = config.get("classification")
        self.model = model                          # Model to train
        self.wb = wb                                # Weights and Biases to log loss
        self.prep = ClassificationPreprocesser()    # Initialise preprocesser

        self.train_data, self.val_data = self.prep.get_dataset(mode="train")

    def _prepare_xy(self, dataset):
        X = np.array([d["features"] for d in dataset])
        y = np.array([d["label"] for d in dataset])
        return X, y

    def train(self):
        print() # Line break in console

        # ---- Training model ----
        X_train, y_train = self._prepare_xy(self.train_data)
        self.model.fit(X_train, y_train)
        
        if self.val_data:
            # ---- Validation model ----
            X_val, y_val = self._prepare_xy(self.val_data)
            y_pred = self.model.predict(X_val)
            
            acc = accuracy_score(y_val, y_pred)

            print(f"Validation Accuracy: {acc:.4f}")