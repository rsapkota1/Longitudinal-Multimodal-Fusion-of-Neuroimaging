import torch
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import pearsonr

def compute_metrics(outputs):
    all_preds = torch.cat([output for output, _ in outputs], dim=0).cpu().numpy().astype(np.float64)
    all_preds = np.nan_to_num(all_preds)  
    all_labels = torch.cat([label for _, label in outputs], dim=0).cpu().numpy()
    all_labels = np.nan_to_num(all_labels)  
    mse = mean_squared_error(all_labels, all_preds)
    mae = mean_absolute_error(all_labels, all_preds)
    correlation, _ = pearsonr(all_labels.flatten(), all_preds.flatten())
    r2 = r2_score(all_labels.flatten(), all_preds.flatten())
    return {'r': correlation, 'mse': mse, 'mae': mae, 'r2': r2}