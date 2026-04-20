import numpy as np
import os
import glob
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    ScaleIntensityd,
    Resized,
    RandRotated,
    RandZoomd,
    RandFlipd,
    RandGaussianNoised,
    RandGaussianSmoothd,
    RandScaleIntensityd,
    RandShiftIntensityd,
    RandAdjustContrastd,
    RandBiasFieldd,
    RandAffined,
    EnsureTyped
)
from monai.data import CacheDataset, DataLoader
import yaml
import nibabel as nib
from tqdm import tqdm

with open("configs/config.yaml") as f:
    config = yaml.safe_load(f)

class SegmentationPreprocesser:
    """
    This class prepares the dataset for training and inference of the segmentation model.
    It builds dictionaries and creates MONAI dataloaders with transforms.
    """

    def __init__(self):
        self.config                     = config.get("segmentation")
        self.image_size                 = tuple(self.config["data"]["image_size"])
        self.batch_size                 = self.config["training"]["batch_size"]
        self.prob_augmentation          = self.config["augmentation"]["prob_augmentation"]
        self.rot_range                  = self.config["augmentation"]["rot_range"]
        self.zoom_range                 = tuple(self.config["augmentation"]["zoom_range"])
        self.use_augmentation           = self.config["augmentation"]["use_augmentation"]
        self.augmentation_version       = self.config["augmentation"]["augmentation_version"] #General augmentation settings
        self.train_val_split            = self.config["training"]["train_val_split"]

        # Improved augmentation probabilities
        self.p_flip                     = self.config["augmentation"]["p_flip"]
        self.p_noise                    = self.config["augmentation"]["p_noise"]
        self.p_blur                     = self.config["augmentation"]["p_blur"]
        self.p_scale_intensity          = self.config["augmentation"]["p_scale_intensity"]
        self.p_shift_intensity          = self.config["augmentation"]["p_shift_intensity"]
        self.p_adjust_contrast          = self.config["augmentation"]["p_adjust_contrast"]
        self.p_biasfield                = self.config["augmentation"]["p_biasfield"]
        self.p_affine                   = self.config["augmentation"]["p_affine"]

        # Improved augmentation parameters
        self.noise_std                  = self.config["augmentation"]["noise_std"]
        self.blur_sigma                 = tuple(self.config["augmentation"]["blur_sigma"])
        self.scale_intensity_factor     = self.config["augmentation"]["scale_intensity_factor"]
        self.shift_intensity_offset     = self.config["augmentation"]["shift_intensity_offset"]
        self.contrast_gamma             = tuple(self.config["augmentation"]["contrast_gamma"])
        self.biasfield_coeff_range      = tuple(self.config["augmentation"]["biasfield_coeff_range"])

        # Affine parameters
        self.affine_rotate_range        = tuple(self.config["augmentation"]["affine_rotate_range"])
        self.affine_scale_range         = tuple(self.config["augmentation"]["affine_scale_range"])
        self.affine_translate_range     = tuple(self.config["augmentation"]["affine_translate_range"])

    def build_dict(self, data_dir):
        """
        Build a list of dictionaries with image and label paths.
        
        In the ACDC dataset each patient folder conatins:
        - patientXXX_frameYY.nii.gz
        - patientXXX_frameYY_gt.nii.gz

        Args:
            data_path (str): path to the folder containing patient subfolders

        Returns:
            data_dicts (list): list of dictionaries, each with keys 'img' and 'mask'
        """

        data_dicts = []

        patients = sorted(os.listdir(data_dir))     # List of sorted patient folders

        for patient in patients:
            patient_path = os.path.join(data_dir, patient)

            if not os.path.isdir(patient_path):     # Skip if not a directory
                continue

            images = glob.glob(os.path.join(patient_path, "*frame*.nii.gz"))    # List of all image files with 'frame' in the name

            for img in images:
                if "_gt" in img:    # Skip ground truth files
                    continue

                label = img.replace(".nii.gz", "_gt.nii.gz")    # Construct the corresponding ground truth filename

                # Only add pairs where both image and mask exist
                if os.path.exists(label):
                    data_dicts.append({
                        "img": img,
                        "mask": label,
                        "name": os.path.basename(img)
                    })

        return data_dicts
    
    def get_baseline_transforms(self):
        """
        Original augmentation pipeline:
        rotation + zoom
        """
        return [
            RandRotated(
                keys=["img", "mask"],
                range_x=self.rot_range,
                prob=self.prob_augmentation,
                mode=["bilinear", "nearest"]
            ),
            RandZoomd(
                keys=["img", "mask"],
                min_zoom=self.zoom_range[0],
                max_zoom=self.zoom_range[1],
                prob=self.prob_augmentation,
                mode=["bilinear", "nearest"]
            )
        ]

    def get_improved_transforms(self):
        """
        Improved augmentation pipeline with more MRI-relevant augmentations.
        """
        transforms = [
            RandFlipd(
                keys=["img", "mask"],
                spatial_axis=0,
                prob=self.p_flip
            ),
            RandFlipd(
                keys=["img", "mask"],
                spatial_axis=1,
                prob=self.p_flip
            ),
            RandGaussianNoised(
                keys=["img"],
                prob=self.p_noise,
                mean=0.0,
                std=self.noise_std
            ),
            RandGaussianSmoothd(
                keys=["img"],
                prob=self.p_blur,
                sigma_x=(self.blur_sigma[0], self.blur_sigma[1]),
                sigma_y=(self.blur_sigma[0], self.blur_sigma[1])
            ),
            RandScaleIntensityd(
                keys=["img"],
                factors=self.scale_intensity_factor,
                prob=self.p_scale_intensity
            ),
            RandShiftIntensityd(
                keys=["img"],
                offsets=self.shift_intensity_offset,
                prob=self.p_shift_intensity
            ),
            RandAdjustContrastd(
                keys=["img"],
                prob=self.p_adjust_contrast,
                gamma=(self.contrast_gamma[0], self.contrast_gamma[1])
            ),
            RandBiasFieldd(
                keys=["img"],
                prob=self.p_biasfield,
                coeff_range=(self.biasfield_coeff_range[0], self.biasfield_coeff_range[1])
            )
        ]

        # Use affine instead of separate rotate + zoom if enabled in config
        if self.config["augmentation"]["use_affine"]:
            transforms.append(
                RandAffined(
                    keys=["img", "mask"],
                    prob=self.p_affine,
                    rotate_range=(self.affine_rotate_range[0], self.affine_rotate_range[1]),
                    scale_range=(self.affine_scale_range[0], self.affine_scale_range[1]),
                    translate_range=(self.affine_translate_range[0], self.affine_translate_range[1]),
                    mode=["bilinear", "nearest"],
                    padding_mode="border"
                )
            )
        else:
            transforms.extend([
                RandRotated(
                    keys=["img", "mask"],
                    range_x=self.rot_range,
                    prob=self.p_affine,
                    mode=["bilinear", "nearest"]
                ),
                RandZoomd(
                    keys=["img", "mask"],
                    min_zoom=self.zoom_range[0],
                    max_zoom=self.zoom_range[1],
                    prob=self.p_affine,
                    mode=["bilinear", "nearest"]
                )
            ])

        return transforms
    
    def get_transforms(self, loader_type):
        """
        Define MONAI transforms.
        
        Args:
            loader_type (str): Only augment if "train"

        Returns:
            Compose: a composition of transforms applied in order
        """

        transforms = [
            LoadImaged(keys=["img", "mask"]),                               # Load NIfTI images and masks from file paths
            EnsureChannelFirstd(keys=["img", "mask"]),                      # Add channel dimension
            ScaleIntensityd(keys=["img"]),                                  # Normalise image intensity
            Resized(keys=["img", "mask"], spatial_size=self.image_size)     # Resize images and masks to fixed size
        ]

        if self.use_augmentation and loader_type=='train':
            if self.augmentation_version == "baseline":
                transforms.extend(self.get_baseline_transforms())

            elif self.augmentation_version == "improved":
                transforms.extend(self.get_improved_transforms())

            else:
                raise ValueError(
                    f"Unknown augmentation_version: {self.augmentation_version}. "
                    f"Choose 'baseline' or 'improved'."
                )

        transforms.append(EnsureTyped(keys=["img", "mask"]))    # Convert to PyTorch tensors

        return Compose(transforms)
    
    def get_dataloader(self, data_path, loader_type="train"):
        """
        Create a MONAI dataset and dataloader.
        
        Args:
            data_path (str): path to dataset
            loader_type (str): "training" or "inference"

        Returns:
            DataLoader(s): PyTorch dataloader to iterate over batches
        """

        data_dicts = self.build_dict(data_path)                         # Build list of dictionaries with img and mask paths

        if loader_type == "train":
            np.random.seed(42)                                          # Set random seed for reproducibility
            np.random.shuffle(data_dicts)                               # Shuffle random

            split_index = int(len(data_dicts) * self.train_val_split)   # Compute split index

            train_files = data_dicts[:split_index]                      # Select training files
            val_files = data_dicts[split_index:]                        # Select validation files

            # Build training loader
            transforms_t = self.get_transforms(loader_type="train")                     # Get training transforms
            dataset_t = CacheDataset(data=train_files, transform=transforms_t)          # Cache training dataset
            loader_t = DataLoader(dataset_t, batch_size=self.batch_size, shuffle=True)  # Create training loader

            # Build validation loader
            transforms_v = self.get_transforms(loader_type="validate")                  # Get validation transforms
            dataset_v = CacheDataset(data=val_files, transform=transforms_v)            # Cache validation dataset
            loader_v = DataLoader(dataset_v, batch_size=self.batch_size, shuffle=False) # Create validation loader
            
            return loader_t, loader_v

        else:
            transforms = self.get_transforms("inference")                           # Get the inference transforms
            dataset = CacheDataset(data=data_dicts, transform=transforms)           # Cache inference dataset
            loader = DataLoader(dataset, batch_size=1, shuffle=False)               # Create inference loader

            return loader



class ClassificationPreprocesser:
    def __init__(self):
        self.config = config.get("classification")
        self.train_val_split = self.config["training"]["train_val_split"]

        self.labels = {
            0: "background",
            1: "RV",
            2: "MYO",
            3: "LV"
        }
        self.groups = {
            0: "NOR",
            1: "DCM",
            2: "HCM",
            3: "MINF",
            4: "RV"
        }

        self.feature_keys = [
            "RV_ED", "RV_ES",
            "MYO_ED", "MYO_ES",
            "LV_ED", "LV_ES",
            "LV_EF", "RV_EF",
            "RV_LV_ratio_ED", "RV_LV_ratio_ES",
            "MYO_LV_ratio_ED", "MYO_LV_ratio_ES",
            "height", "weight"
        ]

        self.group_map = {v: k for k, v in self.groups.items()}

    def find_patients(self, dir):
        """
        Creates patientIDs from the patient directories.
        """
        return sorted([
            name for name in os.listdir(dir)
            if os.path.isdir(os.path.join(dir, name)) and "patient" in name.lower()
        ])

    def read_info(self, dir):
        """
        Reads information from the info.cfg files.
        """
        cfg_file = next(
            (os.path.join(dir, f) for f in os.listdir(dir) if f.endswith(".cfg")),
            None
        )
        
        if cfg_file is None:
            raise FileNotFoundError(f"No .cfg file found in {dir}")
        
        data = {}

        with open(cfg_file, "r") as f:
            for line in f:
                if ":" not in line:
                    continue
                key, value = line.strip().split(":")
                data[key.strip()] = value.strip()
        
        return (
            int(data["ED"]),
            int(data["ES"]),
            data["Group"],
            float(data["Height"]),
            float(data["Weight"]),
        )

    def read_nifti(self, dir, patientID, ED_frame, ES_frame, mode):
        """
        Loads the nifti files and returns the data with voxel volume.
        """
        def find_file(frame, suffix):
            for f in os.listdir(dir):
                if (
                    f.endswith(".nii.gz") and
                    patientID in f and
                    f"frame{frame:02d}" in f and
                    suffix in f
                ):
                    return os.path.join(dir, f)
            return None
        
        suffix = "_gt" if mode == "train" else "_prediction"

        ED_file = find_file(ED_frame, suffix)
        ES_file = find_file(ES_frame, suffix)

        if ED_file is None or ES_file is None:
            raise FileNotFoundError(f"Nifti files not found for {patientID}")
        
        ED_img = nib.load(ED_file)
        ES_img = nib.load(ES_file)

        ED_data = ED_img.get_fdata()
        ES_data = ES_img.get_fdata()

        voxel_volume = np.prod(ED_img.header.get_zooms()) / 1000.0      # mm3 to mL

        return (ED_data, voxel_volume), (ES_data, voxel_volume)

    def calc_metrics(self, ED_data, ES_data):
        (ED, voxel_volume) = ED_data
        (ES, voxel_volume) = ES_data

        def volume(data, label):
            return np.sum(data == label) * voxel_volume
        
        metrics = {}

        # Volumes
        for label_id, label_name in self.labels.items():
            if label_id == 0:
                continue
            metrics[f"{label_name}_ED"] = volume(ED, label_id)
            metrics[f"{label_name}_ES"] = volume(ES, label_id)

        # Ejection fractions
        metrics["LV_EF"] = (metrics["LV_ED"] - metrics["LV_ES"]) / metrics["LV_ED"] if metrics["LV_ED"] > 0 else 0
        metrics["RV_EF"] = (metrics["RV_ED"] - metrics["RV_ES"]) / metrics["RV_ED"] if metrics["RV_ED"] > 0 else 0

        # Ratios
        metrics["RV_LV_ratio_ED"] = metrics["RV_ED"] / metrics["LV_ED"] if metrics["LV_ED"] > 0 else 0
        metrics["RV_LV_ratio_ES"] = metrics["RV_ES"] / metrics["LV_ES"] if metrics["LV_ES"] > 0 else 0

        metrics["MYO_LV_ratio_ED"] = metrics["MYO_ED"] / metrics["LV_ED"] if metrics["LV_ED"] > 0 else 0
        metrics["MYO_LV_ratio_ES"] = metrics["MYO_ES"] / metrics["LV_ES"] if metrics["LV_ES"] > 0 else 0

        return metrics

    def build_feature_vector(self, metrics, height, weight):
        metrics["height"] = height
        metrics["weight"] = weight

        return np.array([metrics[k] for k in self.feature_keys], dtype=np.float32)

    def build_dataset(self, mode):
        dataset = []

        if mode == "train":
            base_dir = self.config["data"]["training_dir"]
            nifti_dir = base_dir
            desc = "Creating training dataset"
        else:
            base_dir = self.config["data"]["testing_dir"]
            nifti_dir = self.config["data"]["inference_dir"]
            desc = "Creating inference dataset"

        patients = self.find_patients(base_dir)

        for patientID in tqdm(patients, desc=desc):
            patient_dir = os.path.join(base_dir, patientID)

            ED, ES, group, height, weight = self.read_info(patient_dir)

            if group not in self.group_map:
                raise ValueError(f"Unknown group: {group}")

            if mode == "train":
                nifti_path = patient_dir
            else:
                nifti_path = nifti_dir

            ED_data, ES_data = self.read_nifti(nifti_path, patientID, ED, ES, mode)
            metrics = self.calc_metrics(ED_data, ES_data)

            features = self.build_feature_vector(metrics, height, weight)
            label = self.group_map[group]

            dataset.append({
                "patient_id": patientID,
                "features": features,
                "label": label
            })

        return dataset
    
    def get_dataset(self, mode="train"):
        data = self.build_dataset(mode)

        if mode == "train":
            np.random.seed(42)
            np.random.shuffle(data)

            split_idx = int(len(data) * self.train_val_split)

            return data[:split_idx], data[split_idx:]

        return data