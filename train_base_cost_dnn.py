import torch
import torch.nn as nn
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import numpy as np

# =========================
# LOAD DATA (CORRECT)
# =========================
df = pd.read_excel(
    "Residential-Building-Data-Set.xlsx",
    header=1
)

FEATURES = ["V-2", "V-4", "V-5", "V-6", "V-7"]
TARGET = "V-10"

df = df[FEATURES + [TARGET]].dropna()

X = df[FEATURES].values
y = df[TARGET].values.reshape(-1, 1)

# =========================
# NORMALIZATION
# =========================
sx, sy = MinMaxScaler(), MinMaxScaler()
X = sx.fit_transform(X)
y = sy.fit_transform(y)

# =========================
# TRAIN / TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

X_train = torch.tensor(X_train, dtype=torch.float32)
X_test  = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32)
y_test  = torch.tensor(y_test, dtype=torch.float32)

# =========================
# DNN MODEL
# =========================
class BaseCostDNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(5, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.net(x)

model = BaseCostDNN()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.MSELoss()

# =========================
# TRAINING
# =========================
for epoch in range(1000):
    optimizer.zero_grad()
    preds = model(X_train)
    loss = loss_fn(preds, y_train)
    loss.backward()
    optimizer.step()

    if epoch % 200 == 0:
        print(f"Epoch {epoch} | Loss {loss.item():.6f}")

# =========================
# EVALUATION
# =========================
model.eval()
with torch.no_grad():
    preds = model(X_test).numpy()
    preds_real = sy.inverse_transform(preds)
    y_real = sy.inverse_transform(y_test.numpy())

print("R2:", r2_score(y_real, preds_real))

print("RMSE:", np.sqrt(mean_squared_error(y_real, preds_real)))

print("MAE:", mean_absolute_error(y_real, preds_real))

# =========================
# SAVE MODEL
# =========================
torch.save({
    "model": model.state_dict(),
    "sx": sx,
    "sy": sy
}, "base_cost_dnn.pt")

print("✅ Base Cost DNN trained successfully")
