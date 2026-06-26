# ============================================================
# HYBRID CONSTRUCTION COST ESTIMATION API
# ML (Base Cost) + RULE ENGINE (Categorical Factors)
# ============================================================

from fastapi import FastAPI
from pydantic import BaseModel
import torch
import numpy as np
from fastapi.middleware.cors import CORSMiddleware
from torch.serialization import add_safe_globals

# ============================================================
# PYTORCH SAFE LOAD (2.6+)
# ============================================================
add_safe_globals([np.core.multiarray._reconstruct])

checkpoint = torch.load(
    "base_cost_dnn.pt",   # <-- your HIGH-ACCURACY 5-input model
    map_location="cpu",
    weights_only=False
)

sx = checkpoint["sx"]
sy = checkpoint["sy"]

# ============================================================
# DNN MODEL (5 INPUTS ONLY — STRONG FEATURES)
# ============================================================
class BaseCostDNN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(5, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.net(x)

model = BaseCostDNN()
model.load_state_dict(checkpoint["model"])
model.eval()

# ============================================================
# FASTAPI APP
# ============================================================
app = FastAPI(title="Hybrid Construction Cost Estimation API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================
# RULE ENGINE FACTORS (x1, x3)
# ============================================================
BUILDING_TYPE_FACTOR = {
    "residential": 1.00,
    "commercial":  1.12
}

FACILITY_FACTOR = {
    "none":   1.00,
    "lift":   1.05,
    "garage": 1.04,
    "both":   1.10
}

# ============================================================
# MATERIAL & LABOUR RATES
# ============================================================
MATERIAL_RATES = {
    "cement":    {"basic": 320, "standard": 360, "premium": 420},
    "steel":     {"basic": 60,  "standard": 70,  "premium": 85},
    "bricks":    {"basic": 7,   "standard": 8,   "premium": 10},
    "sand":      {"basic": 35,  "standard": 40,  "premium": 55},
    "aggregate": {"basic": 30,  "standard": 33,  "premium": 45},
}

WORK_RATES = {
    "flooring": {"basic": 300, "standard": 400, "premium": 650},
    "painting": {"basic": 150, "standard": 225, "premium": 350},
    "sanitary": {"basic": 275, "standard": 400, "premium": 600},
    "electrical": {"basic": 350, "standard": 550, "premium": 850},
    "kitchen": {"basic": 150, "standard": 225, "premium": 350},
    "contractor": {"basic": 300, "standard": 400, "premium": 550}
}

LOCATION_FACTOR = {"rural": 0.9, "urban": 1.0, "metro": 1.2}

# ============================================================
# INPUT SCHEMA (ALL 7 VARIABLES SELECTABLE)
# ============================================================
class InputData(BaseModel):
    # x1, x3 (RULE ONLY)
    building_type: str            # residential / commercial
    special_facilities: str       # none / lift / garage / both

    # x2, x4, x5, x6, x7 (ML)
    rooms_per_floor: int
    built_up_area_sqft: float
    no_of_floors: int
    worker_cost: float
    location: str

    # qualities (rule-based costing)
    cement_quality: str
    steel_quality: str
    bricks_quality: str
    sand_quality: str
    aggregate_quality: str
    flooring_quality: str
    painting_quality: str
    sanitary_quality: str
    electrical_quality: str
    kitchen_quality: str
    contractor_quality: str

# ============================================================
# PREDICTION ENDPOINT
# ============================================================
@app.post("/predict")
def predict_cost(d: InputData):

    # -------------------------
    # BASIC VALUES
    # -------------------------
    area = float(d.built_up_area_sqft)
    floors = int(d.no_of_floors)
    area_per_floor = area / floors
    location = d.location.lower().strip()

    # -------------------------
    # ML INPUT (5 STRONG FEATURES)
    # -------------------------
    X = [[
        d.rooms_per_floor,   # x2
        area,                # x4
        floors,              # x5
        area_per_floor,      # x6
        d.worker_cost        # x7
    ]]

    X_scaled = sx.transform(X)
    X_tensor = torch.tensor(X_scaled, dtype=torch.float32)

    with torch.no_grad():
        base_cost_ml = float(
            sy.inverse_transform(
                model(X_tensor).numpy()
            )[0][0]
        )

    # -------------------------
    # RULE ENGINE (x1, x3)
    # -------------------------
    bt_factor = BUILDING_TYPE_FACTOR[d.building_type.lower()]
    sf_factor = FACILITY_FACTOR[d.special_facilities.lower()]

    CALIBRATION_FACTOR = 120  # convert dataset scale → INR

    adjusted_base_cost = (
    base_cost_ml
    * CALIBRATION_FACTOR
    * bt_factor
    * sf_factor
)


    # -------------------------
    # MATERIAL COST
    # -------------------------
    cement_qty = area * floors * 0.4
    steel_qty = area * floors * 3.5
    bricks_qty = area * floors * 8
    sand_qty = area * floors * 0.8
    aggregate_qty = area * floors * 0.6

    material_cost = (
        cement_qty * MATERIAL_RATES["cement"][d.cement_quality.lower()] +
        steel_qty * MATERIAL_RATES["steel"][d.steel_quality.lower()] +
        bricks_qty * MATERIAL_RATES["bricks"][d.bricks_quality.lower()] +
        sand_qty * MATERIAL_RATES["sand"][d.sand_quality.lower()] +
        aggregate_qty * MATERIAL_RATES["aggregate"][d.aggregate_quality.lower()]
    )

    # -------------------------
    # LABOUR COST
    # -------------------------
    labour_cost = (
        area * WORK_RATES["flooring"][d.flooring_quality.lower()] +
        area * WORK_RATES["painting"][d.painting_quality.lower()] +
        area * WORK_RATES["sanitary"][d.sanitary_quality.lower()] +
        area * WORK_RATES["electrical"][d.electrical_quality.lower()] +
        area * WORK_RATES["kitchen"][d.kitchen_quality.lower()] +
        area * WORK_RATES["contractor"][d.contractor_quality.lower()]
    )

    final_cost = (
        adjusted_base_cost +
        material_cost +
        labour_cost
    ) * LOCATION_FACTOR.get(location, 1.0)

    time_months = round((area * floors) / 1000 * 6, 1)

    return {
        "base_ml_cost": round(base_cost_ml, 2),
        "adjusted_base_cost": round(adjusted_base_cost, 2),
        "material_cost": round(material_cost, 2),
        "labour_cost": round(labour_cost, 2),
        "final_estimated_cost": round(final_cost, 2),
        "estimated_time_months": time_months,
        "currency": "INR"
    }

@app.get("/")
def root():
    return {"status": "Hybrid API running successfully"}
import os
import uvicorn

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)