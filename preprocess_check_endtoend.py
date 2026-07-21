import os
import pickle

import nibabel as nib
import numpy as np
from sklearn.model_selection import train_test_split

from data_processing_endtoend import MRI_Dataset, process_data


# Data directories
g_path = ".../Raw_Data/"
w_path = ".../Raw_Data/"


# Process multimodal data
(
    gray_baseline_paths,
    white_baseline_paths,
    gray_twoyear_paths,
    white_twoyear_paths,
    fmri_baseline,
    fmri_twoyear,
    valid_ids,
    cognition,
    attention,
) = process_data(g_path, w_path)


# Initialize image sums for mask generation
gray_base_total = np.zeros((121, 145, 121))
white_base_total = np.zeros((182, 218, 182))
gray_two_total = np.zeros((121, 145, 121))
white_two_total = np.zeros((182, 218, 182))


# Sum images across all subjects
for gp_base, wp_base, gp_two, wp_two in zip(
    gray_baseline_paths,
    white_baseline_paths,
    gray_twoyear_paths,
    white_twoyear_paths,
):
    gray_img_base = nib.load(gp_base).get_fdata()
    white_img_base = nib.load(wp_base).get_fdata()
    gray_img_two = nib.load(gp_two).get_fdata()
    white_img_two = nib.load(wp_two).get_fdata()

    gray_base_total += gray_img_base
    white_base_total += white_img_base
    gray_two_total += gray_img_two
    white_two_total += white_img_two


# Generate average-image masks
gray_base_data_avg = gray_base_total / len(gray_baseline_paths)
Baseline_mask_gray_base = gray_base_data_avg > 0.2

white_base_data_avg = white_base_total / len(white_baseline_paths)
Baseline_mask_white_base = white_base_data_avg > 0.2

gray_two_data_avg = gray_two_total / len(gray_twoyear_paths)
Twoyear_mask_gray_two = gray_two_data_avg > 0.2

white_two_data_avg = white_two_total / len(white_twoyear_paths)
Twoyear_mask_white_two = white_two_data_avg > 0.2


# Split data into training, validation, and test sets
all_indices = np.arange(len(gray_baseline_paths))

train_val_indices, test_indices = train_test_split(
    all_indices,
    test_size=0.15,
    random_state=60,
)

train_indices, val_indices = train_test_split(
    train_val_indices,
    test_size=0.15,
    random_state=60,
)


# Gray matter baseline paths
train_gray_base_paths = [
    gray_baseline_paths[i] for i in train_indices
]
val_gray_base_paths = [
    gray_baseline_paths[i] for i in val_indices
]
test_gray_base_paths = [
    gray_baseline_paths[i] for i in test_indices
]


# White matter baseline paths
train_white_base_paths = [
    white_baseline_paths[i] for i in train_indices
]
val_white_base_paths = [
    white_baseline_paths[i] for i in val_indices
]
test_white_base_paths = [
    white_baseline_paths[i] for i in test_indices
]


# Gray matter two-year paths
train_gray_two_paths = [
    gray_twoyear_paths[i] for i in train_indices
]
val_gray_two_paths = [
    gray_twoyear_paths[i] for i in val_indices
]
test_gray_two_paths = [
    gray_twoyear_paths[i] for i in test_indices
]


# White matter two-year paths
train_white_two_paths = [
    white_twoyear_paths[i] for i in train_indices
]
val_white_two_paths = [
    white_twoyear_paths[i] for i in val_indices
]
test_white_two_paths = [
    white_twoyear_paths[i] for i in test_indices
]


# Baseline fMRI features
train_fmri_base = [
    fmri_baseline[i] for i in train_indices
]
val_fmri_base = [
    fmri_baseline[i] for i in val_indices
]
test_fmri_base = [
    fmri_baseline[i] for i in test_indices
]


# Two-year fMRI features
train_fmri_two = [
    fmri_twoyear[i] for i in train_indices
]
val_fmri_two = [
    fmri_twoyear[i] for i in val_indices
]
test_fmri_two = [
    fmri_twoyear[i] for i in test_indices
]


# Working-memory targets
train_cognition = [
    cognition[i] for i in train_indices
]
val_cognition = [
    cognition[i] for i in val_indices
]
test_cognition = [
    cognition[i] for i in test_indices
]


# Attention targets
train_attention = [
    attention[i] for i in train_indices
]
val_attention = [
    attention[i] for i in val_indices
]
test_attention = [
    attention[i] for i in test_indices
]


# Subject IDs
train_subject_ids = [
    valid_ids[i] for i in train_indices
]
val_subject_ids = [
    valid_ids[i] for i in val_indices
]
test_subject_ids = [
    valid_ids[i] for i in test_indices
]


# Create datasets
train_dataset = MRI_Dataset(
    train_gray_base_paths,
    train_white_base_paths,
    train_gray_two_paths,
    train_white_two_paths,
    Baseline_mask_gray_base,
    Baseline_mask_white_base,
    Twoyear_mask_gray_two,
    Twoyear_mask_white_two,
    train_fmri_base,
    train_fmri_two,
    train_cognition,
    train_attention,
    train_subject_ids,
)

val_dataset = MRI_Dataset(
    val_gray_base_paths,
    val_white_base_paths,
    val_gray_two_paths,
    val_white_two_paths,
    Baseline_mask_gray_base,
    Baseline_mask_white_base,
    Twoyear_mask_gray_two,
    Twoyear_mask_white_two,
    val_fmri_base,
    val_fmri_two,
    val_cognition,
    val_attention,
    val_subject_ids,
)

test_dataset = MRI_Dataset(
    test_gray_base_paths,
    test_white_base_paths,
    test_gray_two_paths,
    test_white_two_paths,
    Baseline_mask_gray_base,
    Baseline_mask_white_base,
    Twoyear_mask_gray_two,
    Twoyear_mask_white_two,
    test_fmri_base,
    test_fmri_two,
    test_cognition,
    test_attention,
    test_subject_ids,
)


# Output paths
output_dir = (
    "/data/users4/rsapkota/multimodal_fusion/densenet/"
    "Longitudinal_Fusion/Fusion_end_to_end/Ablation_study/Data"
)

os.makedirs(output_dir, exist_ok=True)

train_dataset_save_path = os.path.join(
    output_dir,
    "train_wm_attn_dataset_new.pkl",
)
val_dataset_save_path = os.path.join(
    output_dir,
    "val_wm_attn_dataset_new.pkl",
)
test_dataset_save_path = os.path.join(
    output_dir,
    "test_wm_attn_dataset_new.pkl",
)


# Save datasets
with open(train_dataset_save_path, "wb") as file:
    pickle.dump(train_dataset, file)

with open(val_dataset_save_path, "wb") as file:
    pickle.dump(val_dataset, file)

with open(test_dataset_save_path, "wb") as file:
    pickle.dump(test_dataset, file)


print(
    f"Saved train dataset with {len(train_dataset)} subjects to: "
    f"{train_dataset_save_path}"
)
print(
    f"Saved validation dataset with {len(val_dataset)} subjects to: "
    f"{val_dataset_save_path}"
)
print(
    f"Saved test dataset with {len(test_dataset)} subjects to: "
    f"{test_dataset_save_path}"
)