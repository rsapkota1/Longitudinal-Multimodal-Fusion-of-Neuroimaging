import copy
import csv
import os
import pickle
import random
import time

import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from model import SharedAlexnet3D
from metrics import compute_metrics

# Runtime configuration
torch.cuda.empty_cache()

import torch.multiprocessing as mp
mp.set_sharing_strategy("file_system")

random.seed(42)

# Paths
data_dir = 'data path'
output_dir = 'output path'

os.makedirs(output_dir, exist_ok=True)

train_dataset_save_path = os.path.join(data_dir, 'train_wm_attn_dataset_new.pkl')
val_dataset_save_path = os.path.join(data_dir, 'val_wm_attn_dataset_new.pkl')
test_dataset_save_path = os.path.join(data_dir, 'test_wm_attn_dataset_new.pkl')

# Load datasets
with open(train_dataset_save_path, 'rb') as f:
    train_dataset = pickle.load(f)

with open(val_dataset_save_path, 'rb') as f:
    val_dataset = pickle.load(f)

with open(test_dataset_save_path, 'rb') as f:
    test_dataset = pickle.load(f)

# Data loaders and device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, pin_memory=True, num_workers=4, prefetch_factor=2, persistent_workers=True, drop_last=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, pin_memory=True, num_workers=4, prefetch_factor=2, persistent_workers=True, drop_last=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, pin_memory=True, num_workers=4, prefetch_factor=2, persistent_workers=True, drop_last=False)

# Model configuration
model = nn.DataParallel(SharedAlexnet3D()).to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.0001)
scaler = GradScaler()

epoch_loss_list = []
num_epochs = 50
patience = 40
early_stopping_count = 0
best_val_loss = float('inf')
best_epoch = -1
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)

csv_file_path = os.path.join(output_dir, 'training_validation_loss.csv')
log_file_path = os.path.join(output_dir, 'training_log.txt')
train_predictions_file = os.path.join(output_dir, 'train_predictions.csv')
val_predictions_file = os.path.join(output_dir, 'validation_predictions.csv')
test_predictions_file = os.path.join(output_dir, 'test_predictions.csv')
best_model_path = os.path.join(output_dir, 'best_model.pth')
metrics_file_path = os.path.join(output_dir, 'best_model_metrics.csv')

file_exists = os.path.exists(csv_file_path)
metrics_per_epoch = {}
# Training and validation
with open(csv_file_path, 'a') as csv_file, open(log_file_path, 'a') as log_file:
    if not file_exists:
        csv_file.write("Epoch,Training Loss,Validation Loss,Epoch Time (seconds)\n")

    best_model_wts = copy.deepcopy(model.state_dict())
    for epoch in range(num_epochs):
        start_time = time.time()
        model.train()
        running_loss = 0.0
        all_outputs_wm, all_labels_wm = [], []
        all_outputs_at, all_labels_at = [], []
        epoch_train_predictions = []
        epoch_train_labels = []
        wm_loss = 0.0
        at_loss = 0.0

        for gray_base, white_base, gray_two, white_two, fmri_base, fmri_two, cognition_values, attention_values, subject_ids in train_loader:
            gray_base_imgs = gray_base.to(device, dtype=torch.float32, non_blocking=True)
            white_base_imgs = white_base.to(device, dtype=torch.float32, non_blocking=True)
            gray_two_imgs = gray_two.to(device, dtype=torch.float32, non_blocking=True)
            white_two_imgs = white_two.to(device, dtype=torch.float32, non_blocking=True)

            fmri_base_sfnc = torch.stack(fmri_base).to(device, dtype=torch.float32, non_blocking=True)
            fmri_base_sfnc = fmri_base_sfnc.T
            fmri_two_sfnc = torch.stack(fmri_two).to(device, dtype=torch.float32, non_blocking=True)
            fmri_two_sfnc = fmri_two_sfnc.T

            cognition_values = cognition_values.to(device, dtype=torch.float32, non_blocking=True)
            attention_values = attention_values.to(device, dtype=torch.float32, non_blocking=True)

            optimizer.zero_grad()

            with autocast():
                predictions_wm, predictions_at = model(gray_base_imgs, white_base_imgs, gray_two_imgs, white_two_imgs, fmri_base_sfnc, fmri_two_sfnc)
                loss_wm = criterion(predictions_wm.squeeze(), cognition_values)
                loss_at = criterion(predictions_at.squeeze(), attention_values)
                loss = loss_wm + loss_at

            scaler.scale(loss).backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            scaler.step(optimizer)

            scaler.update()

            running_loss += loss.item()
            wm_loss += loss_wm.item()
            at_loss += loss_at.item()

            all_outputs_wm.append(predictions_wm.detach().cpu())
            all_labels_wm.append(cognition_values.detach().cpu())
            all_outputs_at.append(predictions_at.detach().cpu())
            all_labels_at.append(attention_values.detach().cpu())

            epoch_train_predictions.extend(predictions_wm.detach().cpu().numpy())
            epoch_train_labels.extend(cognition_values.detach().cpu().numpy())

        avg_loss = running_loss / len(train_loader)
        avg_loss_wm = wm_loss / len(train_loader)
        avg_loss_at = at_loss / len(train_loader)
        epoch_time = time.time() - start_time

        with open(train_predictions_file, 'a') as f:
            writer = csv.writer(f)
            for pred, label in zip(epoch_train_predictions, epoch_train_labels):
                writer.writerow([epoch + 1, pred, label])

        all_outputs_wm = torch.cat(all_outputs_wm, dim=0)
        all_labels_wm = torch.cat(all_labels_wm, dim=0)
        all_outputs_at = torch.cat(all_outputs_at, dim=0)
        all_labels_at = torch.cat(all_labels_at, dim=0)

        train_metrics_wm = compute_metrics([(all_outputs_wm.cpu(), all_labels_wm.cpu())])
        train_metrics_at = compute_metrics([(all_outputs_at.cpu(), all_labels_at.cpu())])

        model.eval()
        val_loss = 0.0
        val_loss_wm = 0.0
        val_loss_at = 0.0
        all_outputs_val_wm, all_labels_val_wm = [], []
        all_outputs_val_at, all_labels_val_at = [], []

        epoch_val_predictions = []
        epoch_val_labels = []

        with torch.inference_mode():
            for gray_base, white_base, gray_two, white_two, fmri_base, fmri_two, cognition_values, attention_values, subject_ids in val_loader:

                gray_base_imgs = gray_base.to(device, dtype=torch.float32, non_blocking=True)
                white_base_imgs = white_base.to(device, dtype=torch.float32, non_blocking=True)
                gray_two_imgs = gray_two.to(device, dtype=torch.float32, non_blocking=True)
                white_two_imgs = white_two.to(device, dtype=torch.float32, non_blocking=True)

                fmri_base_sfnc = torch.stack(fmri_base).to(device, dtype=torch.float32, non_blocking=True)
                fmri_base_sfnc = fmri_base_sfnc.T
                fmri_two_sfnc = torch.stack(fmri_two).to(device, dtype=torch.float32, non_blocking=True)
                fmri_two_sfnc = fmri_two_sfnc.T

                cognition_values = cognition_values.to(device, dtype=torch.float32, non_blocking=True)
                attention_values = attention_values.to(device, dtype=torch.float32, non_blocking=True)

                with autocast():
                    predictions_wm, predictions_at = model(gray_base_imgs, white_base_imgs, gray_two_imgs, white_two_imgs, fmri_base_sfnc, fmri_two_sfnc)
                    loss_wm = criterion(predictions_wm.squeeze(), cognition_values)
                    loss_at = criterion(predictions_at.squeeze(), attention_values)
                    loss = loss_wm + loss_at

                val_loss += loss.item()

                val_loss_wm += loss_wm.item()
                val_loss_at += loss_at.item()

                all_outputs_val_wm.append(predictions_wm.detach().cpu())
                all_labels_val_wm.append(cognition_values.detach().cpu())

                all_outputs_val_at.append(predictions_at.detach().cpu())
                all_labels_val_at.append(attention_values.detach().cpu())

                epoch_val_predictions.extend(predictions_wm.detach().cpu().numpy())
                epoch_val_labels.extend(cognition_values.detach().cpu().numpy())

        all_outputs_val_wm = torch.cat(all_outputs_val_wm, dim=0)
        all_labels_val_wm = torch.cat(all_labels_val_wm, dim=0)
        all_outputs_val_at = torch.cat(all_outputs_val_at, dim=0)
        all_labels_val_at = torch.cat(all_labels_val_at, dim=0)

        val_metrics_wm = compute_metrics([(all_outputs_val_wm.cpu(), all_labels_val_wm.cpu())])
        val_metrics_at = compute_metrics([(all_outputs_val_at.cpu(), all_labels_val_at.cpu())])

        avg_val_loss = val_loss / len(val_loader)
        avg_val_loss_wm = val_loss_wm / len(val_loader)
        avg_val_loss_at = val_loss_at / len(val_loader)

        with open(val_predictions_file, 'a') as f:
            writer = csv.writer(f)
            for pred, label in zip(epoch_val_predictions, epoch_val_labels):
                writer.writerow([epoch + 1, pred, label])

        header_format = "{:<5} {:<20} {:<20} {:<10} {:<10} {:<10} {:<10} {:<10} {:<20} {:<20} {:<10} {:<10} {:<10} {:<10} {:<20} {:<20} {:<20} {:<20} {:<20} {:<20} {:<20} {:<20} {:<20} {:<20} {:<20} "
        value_format = "{:<5} {:<20.4f} {:<20.4f} {:<10.2f} {:<10.4f} {:<10.4f} {:<10.4f} {:<10.4f} {:<20.4f} {:<20.4f} {:<10.4f} {:<10.4f} {:<10.4f} {:<10.4f} {:<20.4f} {:<20.4f} {:<20.4f} {:<20.4f} {:<20.4f} {:<20.4f} {:<20.4f} {:<20.4f} {:<20.4f} {:<20.4f} {:<20.4f} "

        if epoch == 0:
            print(header_format.format("Epoch", "Avg Train Loss", "Avg loss wm", "Time (s)", "Train R2 wm", "Train R wm", "Train MSE wm", "Train MAE wm", "Avg Val Loss", "Avg Val loss wm",
                                       "Val R2_wm", "Val R wm", "Val MSE wm", "Val MAE wm", "Avg loss at", "Time (s)", "Train R2 at", "Train R at", "Train MSE at", "Train MAE at",
                                       "Avg Val loss at", "Val R2_at", "Val R at", "Val MSE at", "Val MAE at"))

        print(
            value_format.format(
                epoch + 1, avg_loss, avg_loss_wm, epoch_time, train_metrics_wm["r2"], train_metrics_wm["r"],
                train_metrics_wm["mse"], train_metrics_wm["mae"], avg_val_loss, avg_val_loss_wm,
                val_metrics_wm["r2"], val_metrics_wm["r"], val_metrics_wm["mse"], val_metrics_wm["mae"],

                avg_loss_at, epoch_time, train_metrics_at["r2"], train_metrics_at["r"],
                train_metrics_at["mse"], train_metrics_at["mae"], avg_val_loss_at,
                val_metrics_at["r2"], val_metrics_at["r"], val_metrics_at["mse"], val_metrics_at["mae"]

            )
        )

        if epoch >= 30:
            scheduler.step(avg_val_loss)

        epoch_loss_list.append([epoch + 1, avg_loss, avg_val_loss, epoch_time])
        csv_file.write(f"{epoch + 1},{avg_loss},{avg_val_loss},{epoch_time}\n")
        csv_file.flush()

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_epoch = epoch
            early_stopping_count = 0
            best_model_wts = copy.deepcopy(model.state_dict())
            torch.save(model.state_dict(), best_model_path)
            metrics_per_epoch = {
            'Avg_Train_Loss': avg_loss,
            'Avg loss wm': avg_loss_wm,
            'Train_R2 wm': train_metrics_wm["r2"],
            'Train_R wm': train_metrics_wm["r"],
            'Train_MSE wm': train_metrics_wm["mse"],
            'Train_MAE wm': train_metrics_wm["mae"],
            'Avg_Val_Loss': avg_val_loss,
            'Avg Val Loss_wm': avg_val_loss_wm,
            'Val_R2 wm': val_metrics_wm["r2"],
            'Val_R wm': val_metrics_wm["r"],
            'Val_MSE wm': val_metrics_wm["mse"],
            'Val_MAE wm': val_metrics_wm["mae"],

            'Avg loss at': avg_loss_at,
            'Train_R2 at': train_metrics_at["r2"],
            'Train_R at': train_metrics_at["r"],
            'Train_MSE at': train_metrics_at["mse"],
            'Train_MAE at': train_metrics_at["mae"],
            'Avg Val Loss_at': avg_val_loss_at,
            'Val_R2_at': val_metrics_at["r2"],
            'Val_R at': val_metrics_at["r"],
            'Val_MSE at': val_metrics_at["mse"],
            'Val_MAE at': val_metrics_at["mae"]

        }

        else:
            early_stopping_count += 1

        if early_stopping_count > patience:
            print(f'Early stopping at epoch {epoch + 1}. Validation loss did not improve for {patience} consecutive epochs.')
            break

# Test evaluation
print('Finished Training')
model.load_state_dict(best_model_wts)

model.eval()
test_loss = 0.0
test_loss_wm = 0.0
test_loss_at = 0.0
all_outputs_test, all_labels_test = [], []
all_outputs_test_wm, all_labels_test_wm = [], []
all_outputs_test_at, all_labels_test_at = [], []
epoch_test_predictions = []
epoch_test_labels = []
test_subject_ids = []
test_true_wm = []
test_pred_wm = []
test_true_attention = []
test_pred_attention = []
with torch.inference_mode():
    for gray_base, white_base, gray_two, white_two, fmri_base, fmri_two, cognition_values, attention_values, subject_ids in test_loader:

        gray_base_imgs = gray_base.to(device, dtype=torch.float32, non_blocking=True)
        white_base_imgs = white_base.to(device, dtype=torch.float32, non_blocking=True)
        gray_two_imgs = gray_two.to(device, dtype=torch.float32, non_blocking=True)
        white_two_imgs = white_two.to(device, dtype=torch.float32, non_blocking=True)

        fmri_base_sfnc = torch.stack(fmri_base).to(device, dtype=torch.float32, non_blocking=True)
        fmri_base_sfnc = fmri_base_sfnc.T
        fmri_two_sfnc = torch.stack(fmri_two).to(device, dtype=torch.float32, non_blocking=True)
        fmri_two_sfnc = fmri_two_sfnc.T

        cognition_values = cognition_values.to(device, dtype=torch.float32, non_blocking=True)
        attention_values = attention_values.to(device, dtype=torch.float32, non_blocking=True)
        with autocast():
            predictions_wm, predictions_at = model(gray_base_imgs, white_base_imgs, gray_two_imgs, white_two_imgs, fmri_base_sfnc, fmri_two_sfnc)
            loss_wm = criterion(predictions_wm.squeeze(), cognition_values)
            loss_at = criterion(predictions_at.squeeze(), attention_values)
            loss = loss_wm + loss_at

        test_loss += loss.item()
        test_loss_wm += loss_wm.item()
        test_loss_at += loss_at.item()

        all_outputs_test_wm.append(predictions_wm.detach().cpu())
        all_labels_test_wm.append(cognition_values.detach().cpu())
        all_outputs_test_at.append(predictions_at.detach().cpu())
        all_labels_test_at.append(attention_values.detach().cpu())
        epoch_test_predictions.extend(predictions_wm.detach().cpu().numpy())
        epoch_test_labels.extend(cognition_values.detach().cpu().numpy())

        test_subject_ids.extend([str(subject_id) for subject_id in subject_ids])
        test_true_wm.extend(cognition_values.detach().cpu().reshape(-1).tolist())
        test_pred_wm.extend(predictions_wm.detach().cpu().reshape(-1).tolist())
        test_true_attention.extend(attention_values.detach().cpu().reshape(-1).tolist())
        test_pred_attention.extend(predictions_at.detach().cpu().reshape(-1).tolist())

all_outputs_test_wm = torch.cat(all_outputs_test_wm, dim=0)
all_labels_test_wm = torch.cat(all_labels_test_wm, dim=0)
all_outputs_test_at = torch.cat(all_outputs_test_at, dim=0)
all_labels_test_at = torch.cat(all_labels_test_at, dim=0)
test_metrics_wm = compute_metrics([(all_outputs_test_wm.cpu(), all_labels_test_wm.cpu())])
test_metrics_at = compute_metrics([(all_outputs_test_at.cpu(), all_labels_test_at.cpu())])

avg_test_loss = test_loss / len(test_loader)
avg_test_loss_wm = test_loss_wm / len(test_loader)
avg_test_loss_at = test_loss_at / len(test_loader)
test_predictions_df = pd.DataFrame({
    'subject_id': test_subject_ids,
    'true_wm': test_true_wm,
    'predicted_wm': test_pred_wm,
    'true_attention': test_true_attention,
    'predicted_attention': test_pred_attention
})

test_predictions_df.to_csv(test_predictions_file, index=False)

print(f'Saved test predictions to: {test_predictions_file}')
print(f'Number of saved test subjects: {len(test_subject_ids)}')

metrics_per_epoch.update({
    'Avg_Test_Loss': avg_test_loss,
    'Test_R2_wm': test_metrics_wm["r2"],
    'Test_R_wm': test_metrics_wm["r"],
    'Test_MSE_wm': test_metrics_wm["mse"],
    'Test_MAE_wm': test_metrics_wm["mae"],

    'Test_R2_at': test_metrics_at["r2"],
    'Test_R_at': test_metrics_at["r"],
    'Test_MSE_at': test_metrics_at["mse"],
    'Test_MAE_at': test_metrics_at["mae"]

})

header_format = "{:<5} {:<20} {:<20} {:<10} {:<10} {:<10} {:<10} {:<10} {:<20} {:<20} {:<20} {:<20} {:<20} {:<20}"
value_format = "{:<5} {:<20.4f} {:<20.4f} {:<10.2f} {:<10.4f} {:<10.4f} {:<10.4f} {:<10.4f} {:<20.4f} {:<20.4f} {:<20.4f} {:<20.4f} {:<20.4f} {:<20.4f}"
print(header_format.format("Epoch", "Avg Test Loss", "Avg Test Loss wm", "Time (s)", "Test R2 wm", "Test R wm", "Test MSE wm", "Test MAE wm", "Avg Test Loss at", "Time (s)", "Test R2 at", "Test R at", "Test MSE at", "Test MAE at"))
print(
    value_format.format(
        epoch + 1, avg_test_loss, avg_test_loss_wm, epoch_time, test_metrics_wm["r2"], test_metrics_wm["r"],
        test_metrics_wm["mse"], test_metrics_wm["mae"],

        avg_test_loss_at, epoch_time, test_metrics_at["r2"], test_metrics_at["r"],
        test_metrics_at["mse"], test_metrics_at["mae"]

    )
)

print(f"Best Model (Epoch {best_epoch + 1}) Metrics:")
for metric, value in metrics_per_epoch.items():
    print(f'{metric}: {value:.4f}')

# Save final metrics
pd.DataFrame([metrics_per_epoch]).to_csv(metrics_file_path, index=False)
print(f'Saved best-model metrics to: {metrics_file_path}')