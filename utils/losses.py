from monai.losses import DiceCELoss
import torch.nn as nn

class LossFunctions():
    def __init__(self):
        pass
    
    def DiceCELoss(self):
        return DiceCELoss(
            include_background=True,
            to_onehot_y=True,
            softmax=True,
            lambda_dice=1.0,
            lambda_ce=1.0
        )
    
    def get_loss_function(self, type):
        if type == "DiceCELoss":
            return self.DiceCELoss()
        elif type == "CrossEntropyLoss":
            return nn.CrossEntropyLoss()
        else:
            raise ValueError(f"Unknown loss function type: {type}")
