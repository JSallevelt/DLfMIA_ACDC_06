"""
Authors:
    - Witek M. Bosman,          Student ID: 2392259,    M-BME student
    - Mara L. van der Kuij,     Student ID: 2736934,    M-TM  student
    - Ruvarashe Hungwe,         Student ID: 3425428,    M-BME student
    - Joppe C.J. Sallevelt,     Student ID: 3072363,    M-BME student

Institution:
    University of Twente, The Netherlands

Date:
    20-03-2026

Course:
    Deep Learning for Medical Image Analysis

Assignment:
    Project - Automated Cardiac Diagnosis Challenge (ACDC)
"""
import torch
import yaml

from models.models import CardiacSegmentationModel, CardiacClassificationModel
from training.trainers import SegmentationTrainer, ClassificationTrainer
from inference.inferences import RunModelSegmentation, RunModelClassification
from utils.wandb_logger import WandB

with open("configs/config.yaml") as f:
    config = yaml.safe_load(f)

def find_device():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    return device

if __name__ == "__main__":
    if config["task"] == "segmentation":
        device = find_device()  # Find device (GPU or CPU)

        # ---- Define Model ----
        cardiac_model = CardiacSegmentationModel(device)
        model = cardiac_model.get_model()

        # ---- Train Model ----
        if config["mode"] == "train":
            config = config.get("segmentation")
            wb = WandB()                                            # Initialise Weights and Biases
            trainer = SegmentationTrainer(model, device, wb)        # Initialise trainer
            trainer.train()                                         # Train model
            cardiac_model.save(config["data"]["save_model_dir"])    # Save model

        # ---- Run Model ----
        elif config["mode"] == "run":
            config = config.get("segmentation")
            cardiac_model.load(config["data"]["save_model_dir"])    # Load pre-trained model
            runModel = RunModelSegmentation(model, device)          # Initialise inference
            runModel.run()                                          # Run inference
        
    elif config["task"] == "classification":
        # ---- Define Model ----
        cardiac_model = CardiacClassificationModel()

        # ---- Train Model ----
        if config["mode"] == "train":
            config = config.get("classification")
            wb = WandB()
            trainer = ClassificationTrainer(cardiac_model.get_model(), wb)
            trainer.train()
            cardiac_model.save()

        # ---- Run Model ----
        elif config["mode"] == "run":
            config = config.get("classification")
            cardiac_model.load()
            runModel = RunModelClassification(cardiac_model.get_model())
            runModel.run()