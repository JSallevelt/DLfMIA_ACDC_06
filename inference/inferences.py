import torch
import os
from tqdm import tqdm
from monai.transforms import Compose, Invertd, SaveImaged
from monai.data import decollate_batch
import yaml
import numpy as np
from sklearn.metrics import accuracy_score
import csv

from data.preprocessing import SegmentationPreprocesser, ClassificationPreprocesser

with open("configs/config.yaml") as f:
    config = yaml.safe_load(f)

class RunModelSegmentation():
    def __init__(self, model, device):
        self.config = config.get("segmentation")
        self.model = model                              # Model to train
        self.device = device                            # Device (GPU or CPU)
        self.prep = SegmentationPreprocesser()          # Initialise preprocesser
        self.test_loader = self.prep.get_dataloader(    # Create data loader
            self.config["data"]["inference_dir"],
            loader_type="inference")
        
        self.save_dir = os.path.join(self.config["data"]["output_dir"], self.config["model"]["name"])
        os.makedirs(self.save_dir, exist_ok=True)
        self.test_transforms = self.prep.get_transforms("inference")
        
        self.post_transforms = Compose([
            Invertd(
                keys="pred",
                transform=self.test_transforms,
                orig_keys="img",
                meta_keys="pred_meta_dict",
                orig_meta_keys="img_meta_dict",
                nearest_interp=True,
                to_tensor=True
            ),

            SaveImaged(
                keys="pred",
                meta_keys="pred_meta_dict",
                output_dir=self.save_dir,
                output_postfix="prediction",
                separate_folder=False,
                resample=False,
                print_log=False
            )
        ])

    def run(self):
        print("\nRunning segmentation on test dataset...\n")
        with torch.no_grad():
            for batch in tqdm(self.test_loader, desc="Segmenting"):
                images = batch["img"].to(self.device)

                # Forward pass
                outputs = self.model(images)

                # logits -> label
                preds = torch.argmax(outputs, dim=1, keepdim=True)

                batch["pred"] = preds
                batch_list = decollate_batch(batch)

                for case in batch_list:
                    case = self.post_transforms(case)



class RunModelClassification():
    def __init__(self, model):
        self.config = config.get("classification")
        self.model = model
        self.prep = ClassificationPreprocesser()
        self.inference_data = self.prep.get_dataset(mode="inference")
        self.output_dir = self.config["data"]["output_dir"]
        self.output_dir = os.path.join(self.output_dir, self.config["model"]["name"])
        os.makedirs(self.output_dir, exist_ok=True)
        self.output_path = os.path.join(self.output_dir, f"{self.config['model']['name']}_predictions.csv")

        self.groups = {
            0: "NOR",
            1: "DCM",
            2: "HCM",
            3: "MINF",
            4: "RV"
        }

    def _prepare_xy(self, dataset):
        X = np.array([d["features"] for d in dataset])
        y = np.array([d["label"] for d in dataset])
        return X, y

    def run(self):
        print("\nRunning classification on test dataset...\n")
        
        X_val, y_val = self._prepare_xy(self.inference_data)
        y_pred = self.model.predict(X_val)

        acc = accuracy_score(y_val, y_pred)
        print(f"Validation Accuracy: {acc:.4f}")

        with open(self.output_path, mode="w", newline="") as f:
            writer = csv.writer(f)

            # Header
            writer.writerow(["patientID", "predicted_class", "ground_truth"])

            for i, data in enumerate(self.inference_data):
                patient_id = data["patient_id"]
                pred_class = self.groups[y_pred[i]]
                true_class = self.groups[y_val[i]]

                writer.writerow([patient_id, pred_class, true_class])
        
        print(f"CSV saved to {self.output_path}")