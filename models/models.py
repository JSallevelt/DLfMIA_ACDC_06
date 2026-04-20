import torch
from monai.networks.nets import UNet
import os
import yaml
from sklearn.ensemble import RandomForestClassifier
import joblib

with open("configs/config.yaml") as f:
    config = yaml.safe_load(f)

class CardiacSegmentationModel:
    """
    3D UNet model for multiclass cardiac segmentation (ACDC challenge).

    Classes:
        0 = Background
        1 = RV (Right Ventricle)
        2 = MYO (Myocardium)
        3 = LV (Left Ventricle)
    """

    def __init__(self, device, in_channels=None, out_channels=None):
        """
        Args:
            device (torch.device): CPU or GPU
        """
        self.config = config.get("segmentation")
        self.device = device
        self.in_channels = in_channels or self.config["model"]["in_channels"]
        self.out_channels = out_channels or self.config["model"]["out_channels"]
        self.channels = tuple(self.config["model"]["channels"])
        self.strides = tuple(self.config["model"]["strides"])

        self.model = UNet(
            spatial_dims=3,             # 3D volumes
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            channels=self.channels,     # UNet channel configuration
            strides=self.strides,       # Downsampling at each level
            num_res_units=2             # Residual units in each block for better gradient flow
        ).to(self.device)

    def get_model(self):
        """Return the PyTorch model."""
        return self.model

    def save(self, path=None):
        """Save model weights."""
        path = path or self.config["data"]["save_model_dir"]
        os.makedirs(path, exist_ok=True)
        model_path = os.path.join(path, f"{self.config['model']['name']}.pth")
        torch.save(self.model.state_dict(), model_path)
        print(f"Saved model as: {model_path}")

    def load(self, path=None):
        """Load model weights."""
        path = path or self.config["data"]["save_model_dir"]
        os.makedirs(path, exist_ok=True)
        model_path = os.path.join(path, f"{self.config['model']['name']}.pth")
        self.model.load_state_dict(torch.load(model_path, map_location=self.device, weights_only=True))
        self.model.to(self.device)
        self.model.eval()
        print(f"Loaded model from: {model_path}")



class CardiacClassificationModel:
    """
    Model for classification.
    """
    def __init__(self):
        self.config = config.get("classification")

        self.model = RandomForestClassifier(
            n_estimators=self.config["model"]["n_estimators"],
            max_depth=self.config["model"]["max_depth"],
            min_samples_split=self.config["model"]["min_samples_split"],
            min_samples_leaf=self.config["model"]["min_samples_leaf"],
            random_state=self.config["model"]["random_state"],
            n_jobs=self.config["model"]["n_jobs"]
        )

    def get_model(self):
        return self.model

    def save(self, path=None):
        if path is None:
            path = self.config["data"]["save_model_dir"]

        os.makedirs(os.path.dirname(path), exist_ok=True)
        model_path = os.path.join(path, f"{self.config['model']['name']}.pkl")

        joblib.dump(self.model, model_path)
        print(f"Model saved to {model_path}")

    def load(self, path=None):
        if path is None:
            path = self.config["data"]["save_model_dir"]
        model_path = os.path.join(path, f"{self.config['model']['name']}.pkl")

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"No model found at {model_path}")
        
        self.model = joblib.load(model_path)
        print(f"Model loaded from {model_path}")