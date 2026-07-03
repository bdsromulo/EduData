import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score



device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


df = pd.read_csv('../data/enem/enem_compiled/filtered_enem_concluintes_SAMPLED_025.csv', encoding='latin-1', low_memory=False)

presence_cols = ['TP_PRESENCA_CN', 'TP_PRESENCA_CH', 'TP_PRESENCA_LC', 'TP_PRESENCA_MT']
df_filtered = df[(df[presence_cols] == 1).all(axis=1)].copy()

target_cols = ['NU_NOTA_CN', 'NU_NOTA_CH', 'NU_NOTA_LC', 'NU_NOTA_MT', 'NU_NOTA_REDACAO']
df_filtered = df_filtered.dropna(subset=target_cols)




df_train_val = df_filtered[(df_filtered['NU_ANO'] >= 2015) & (df_filtered['NU_ANO'] <= 2019)]
df_pandemic = df_filtered[df_filtered['NU_ANO'] >= 2020]



target_means = df_train_val[target_cols].mean()
target_stds = df_train_val[target_cols].std()

df_train_val = df_train_val.copy()
df_pandemic = df_pandemic.copy()

df_train_val[target_cols] = (df_train_val[target_cols] - target_means) / target_stds
df_pandemic[target_cols] = (df_pandemic[target_cols] - target_means) / target_stds

categorical_features = [
    'TP_FAIXA_ETARIA', 'TP_SEXO', 'TP_ESTADO_CIVIL', 'TP_COR_RACA', 
    'TP_NACIONALIDADE', 'TP_ESCOLA', 'TP_ENSINO', 'SG_UF_PROVA'
]
questionnaire_features = [f'Q{str(i).zfill(3)}' for i in range(1, 26)]
feature_cols = categorical_features + questionnaire_features

for col in feature_cols:
    if col in df.columns:
        # Convert to string, strip out ".0" decimal artifacts from floats, and revert 'nan' back to a real NaN
        df[col] = (df[col].astype(str)
                          .str.replace(r'\.0$', '', regex=True)
                          .replace(['nan', 'None', '<NA>'], np.nan))
        


df_train_val['group_id'] = df_train_val[feature_cols].apply(lambda x: '_'.join(x.astype(str)), axis=1)

#grouped = df_train_val.groupby('group_id')[target_cols]
#group_sizes = grouped.size()
#valid_groups = group_sizes[group_sizes >= 5].index

# Filter using the new single column (much faster and memory efficient)
#filtered_df = df_train_val[df_train_val['group_id'].isin(valid_groups)]
#total_variances = filtered_df[target_cols].var()

#nested_grouped = filtered_df.groupby('group_id')[target_cols]
#weights = nested_grouped.size()

#weighted_inner_variance = (nested_grouped.var().multiply(weights, axis=0)).sum() / weights.sum()
#print(weighted_inner_variance)
#print("\n--- Theoretical Upper Limits ---")
#for col in target_cols:
#    irr_error = weighted_inner_variance[col]
#    tot_var = total_variances[col]
    
#    max_r2 = 1 - (irr_error / tot_var)
    
#    print(f"{col}:")
#    print(f"  -> Est. Irreducible Error (Variance): {irr_error:.2f}")
#    print(f"  -> Total Variance: {tot_var:.2f}")
#    print(f"  -> Maximum Possible R² Score: {max_r2:.4f}")

#breakpoint()

X_train_val = df_train_val[feature_cols]
y_train_val = df_train_val[target_cols]

X_pandemic = df_pandemic[feature_cols]
y_pandemic = df_pandemic[target_cols]

X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.2, random_state=42)

preprocessor = ColumnTransformer(
    transformers=[
        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ]), feature_cols)
    ]
)

X_train_proc = preprocessor.fit_transform(X_train)
X_val_proc = preprocessor.transform(X_val)
X_pandemic_proc = preprocessor.transform(X_pandemic)

y_train_arr = y_train.values
y_val_arr = y_val.values
y_pandemic_arr = y_pandemic.values

class EnemDataset(Dataset):
    def __init__(self, X, y):
        # PyTorch model layers default to float32
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        
    def __len__(self):
        return len(self.X)
        
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

train_dataset = EnemDataset(X_train_proc, y_train_arr)
val_dataset = EnemDataset(X_val_proc, y_val_arr)

batch_size = 1024
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

class EnemMultiOutputNN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(EnemMultiOutputNN, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            nn.Linear(64, 32),
            nn.ReLU(),
            
            nn.Linear(32, output_dim) 
        )
        
    def forward(self, x):
        return self.network(x)

input_dim = X_train_proc.shape[1]
output_dim = len(target_cols)

model = EnemMultiOutputNN(input_dim, output_dim).to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# ------------------------------------
# 6. Training Loop with Early Stopping
# ------------------------------------
epochs = 30
patience = 5
best_val_loss = float('inf')
patience_counter = 0
best_model_weights = None

for epoch in range(epochs):
    # Training step
    model.train()
    running_train_loss = 0.0
    for batch_X, batch_y in train_loader:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
        
        optimizer.zero_grad()
        predictions = model(batch_X)
        loss = criterion(predictions, batch_y)
        loss.backward()
        optimizer.step()
        
        running_train_loss += loss.item() * batch_X.size(0)
    
    epoch_train_loss = running_train_loss / len(train_loader.dataset)
    
    # Validation step
    model.eval()
    running_val_loss = 0.0
    with torch.no_grad():
        for batch_X, batch_y in val_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            predictions = model(batch_X)
            loss = criterion(predictions, batch_y)
            running_val_loss += loss.item() * batch_X.size(0)
            
    epoch_val_loss = running_val_loss / len(val_loader.dataset)
    
    print(f"Epoch {epoch+1:02d}/{epochs} | Train MSE: {epoch_train_loss:.2f} | Val MSE: {epoch_val_loss:.2f}")
    
    # Check for early stopping
    if epoch_val_loss < best_val_loss:
        best_val_loss = epoch_val_loss
        patience_counter = 0
        best_model_weights = model.state_dict().copy() # Save the optimal weights
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print("Early stopping triggered!")
            break

# Load the best model states before evaluating
if best_model_weights is not None:
    model.load_state_dict(best_model_weights)

def get_predictions(model, X_proc_data):
    model.eval()
    tensor_X = torch.tensor(X_proc_data, dtype=torch.float32).to(device)
    with torch.no_grad():
        preds = model(tensor_X)
    return preds.cpu().numpy()

preds_val = get_predictions(model, X_val_proc)
preds_pandemic = get_predictions(model, X_pandemic_proc)

def print_metrics(y_true, y_pred, title):
    print(f"\n--- Performance Metrics: {title} ---")
    for i, col in enumerate(target_cols):
        mae = mean_absolute_error(y_true[:, i], y_pred[:, i])
        r2 = r2_score(y_true[:, i], y_pred[:, i])
        print(f"{col} -> MAE: {mae:.2f} | R² Score: {r2:.4f}")

print_metrics(y_val_arr, preds_val, "Validation Set (Pre-Pandemic 2015-2019)")
print_metrics(y_pandemic_arr, preds_pandemic, "Test Set (Pandemic Years 2020+)")


def analyze_era_performance(y_true, y_pred, df_source, title):
    results = []
    
    for i, col in enumerate(target_cols):
        actuals = y_true[:, i]
        predictions = y_pred[:, i]
        
        # Calculate standard metrics
        mae = mean_absolute_error(actuals, predictions)
        r2 = r2_score(actuals, predictions)
        
        # Calculate directional deviations (Residuals)
        residuals = actuals - predictions
        mean_deviation = np.mean(residuals)
        std_deviation = np.std(residuals)
        
        results.append({
            'Subject': col,
            'R² Score': round(r2, 4),
            'MAE': round(mae, 2),
            'Mean Deviation (Bias)': round(mean_deviation, 2),
            'Std Dev of Deviation': round(std_deviation, 2)
        })
        
    return pd.DataFrame(results)

df_val_metrics = analyze_era_performance(y_val_arr, preds_val, df_train_val, "Pre-Pandemic Validation")
print("\n=== PRE-PANDEMIC BASELINE METRICS ===")
print(df_val_metrics.to_string(index=False))

print("\n=== PANDEMIC TIMELINE DEVIATION ===")

df_pan_analysis = df_pandemic.copy()
for i, col in enumerate(target_cols):
    df_pan_analysis[f'PRED_{col}'] = preds_pandemic[:, i]

unique_pandemic_years = sorted(df_pan_analysis['NU_ANO'].unique())

for year in unique_pandemic_years:
    df_year = df_pan_analysis[df_pan_analysis['NU_ANO'] == year]
    
    y_true_year = df_year[target_cols].values
    y_pred_year = df_year[[f'PRED_{c}' for c in target_cols]].values
    
    print(f"\n--- Year: {year} ---")
    df_year_metrics = analyze_era_performance(y_true_year, y_pred_year, df_year, str(year))
    print(df_year_metrics[['Subject', 'R² Score', 'MAE', 'Mean Deviation (Bias)']].to_string(index=False))