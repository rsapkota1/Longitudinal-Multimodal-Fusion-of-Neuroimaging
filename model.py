import torch
import torch.nn as nn

from alexnet3D_long_gray import AlexNet3D_Dropout
from alexnet3D_long_white import AlexNet3D_Dropout_White
from sfnc_mlp import SFNCMLP


class SharedAlexnet3D(nn.Module):
    def __init__(self):
        super(SharedAlexnet3D, self).__init__()

        self.shared_cnn_gray = AlexNet3D_Dropout(num_classes=1)
        self.shared_cnn_white = AlexNet3D_Dropout_White(num_classes=1)
        self.sfncmlp = SFNCMLP()

        # Load pretrained model weights
        gray_checkpoint = torch.load(
            ".../shared_cnn_gray_model.pth",
            map_location="cpu",
        )

        white_checkpoint = torch.load(
            ".../shared_cnn_white_model.pth",
            map_location="cpu",
        )

        fmri_checkpoint = torch.load(
            ".../fmri_pretrain_model.pth",
            map_location="cpu",
        )

        self.shared_cnn_gray.load_state_dict(gray_checkpoint)
        self.shared_cnn_white.load_state_dict(white_checkpoint)
        self.sfncmlp.load_state_dict(fmri_checkpoint)

        # Set trainable and frozen model parameters
        for param in self.shared_cnn_gray.parameters():
            param.requires_grad = True

        for param in self.shared_cnn_white.parameters():
            param.requires_grad = False

        for param in self.sfncmlp.parameters():
            param.requires_grad = False

        self.fc = nn.Sequential(
            nn.Linear(6144, 512),
            nn.ReLU(),
        )

        self.wm_head = nn.Linear(512, 1)
        self.at_head = nn.Linear(512, 1)

    def forward(
        self,
        gray_base,
        white_base,
        gray_two,
        white_two,
        fmri_base,
        fmri_two,
    ):
        gray_baseline_features = self.shared_cnn_gray(gray_base)
        white_baseline_features = self.shared_cnn_white(white_base)

        gray_twoyear_features = self.shared_cnn_gray(gray_two)
        white_twoyear_features = self.shared_cnn_white(white_two)

        fmri_baseline_features = self.sfncmlp(fmri_base)
        fmri_twoyear_features = self.sfncmlp(fmri_two)

        def normalize_to_range_0_1(tensor):
            """Normalize feature values to the range [0, 1]."""
            min_val, _ = tensor.min(dim=0, keepdim=True)
            max_val, _ = tensor.max(dim=0, keepdim=True)

            return (tensor - min_val) / (max_val - min_val + 1e-8)

        fmri_baseline_features = normalize_to_range_0_1(
            fmri_baseline_features
        )
        fmri_twoyear_features = normalize_to_range_0_1(
            fmri_twoyear_features
        )

        all_features = torch.cat(
            (
                gray_baseline_features,
                white_baseline_features,
                gray_twoyear_features,
                white_twoyear_features,
                fmri_baseline_features,
                fmri_twoyear_features,
            ),
            dim=1,
        )

        shared_out = self.fc(all_features)

        wm_score = self.wm_head(shared_out)
        at_score = self.at_head(shared_out)

        return wm_score, at_score