# 🏗️ BuildXInfo – AI-Powered Construction Cost Estimation

BuildXInfo is an AI-powered construction cost estimation platform that predicts the approximate cost of building construction based on user inputs. The system combines a Deep Neural Network (DNN) with rule-based calculations to provide realistic cost estimates, including material costs, labour costs, and project completion time.

The project consists of a Flutter frontend for an interactive user experience and a FastAPI backend that performs AI-based cost prediction.

---

## 🚀 Features

- 🤖 AI-powered construction cost prediction
- 🏠 Supports Residential and Commercial buildings
- 📐 Estimates construction cost based on:
  - Built-up Area
  - Number of Floors
  - Rooms per Floor
  - Worker Cost
  - Building Location
- 🧱 Material quality selection
- 👷 Labour cost estimation
- 📊 Cost breakdown:
  - Base AI Cost
  - Material Cost
  - Labour Cost
  - Final Estimated Cost
- ⏳ Estimated project completion time
- 📱 Clean and responsive Flutter UI

---

## 🛠️ Tech Stack

### Frontend
- Flutter
- Dart
- Material UI

### Backend
- FastAPI
- Python
- PyTorch
- NumPy
- Scikit-learn
- Uvicorn

### Machine Learning
- Deep Neural Network (DNN)
- MinMaxScaler
- Regression Model

---

## 📂 Project Structure

```
BuildXInfo/
│
├── lib/
│   ├── screens/
│   ├── widgets/
│   ├── models/
│   └── main.dart
│
├── assets/
│
├── backend/
│   ├── main.py
│   ├── train_base_cost_dnn.py
│   ├── base_cost_dnn.pt
│   └── requirements.txt
│
└── README.md
```

---

## ⚙️ How It Works

1. User enters construction details.
2. Flutter sends the data to the FastAPI backend.
3. The trained Deep Neural Network predicts the base construction cost.
4. Rule-based calculations estimate:
   - Material Cost
   - Labour Cost
   - Location Adjustment
   - Building Type Adjustment
5. The backend returns:
   - Base Cost
   - Material Cost
   - Labour Cost
   - Final Estimated Cost
   - Estimated Construction Time
6. Flutter displays the complete cost breakdown.

---

## 📋 Input Parameters

- Building Type
- Special Facilities
- Built-up Area (sq.ft)
- Number of Floors
- Rooms per Floor
- Worker Cost
- Location
- Cement Quality
- Steel Quality
- Brick Quality
- Sand Quality
- Aggregate Quality
- Flooring Quality
- Painting Quality
- Sanitary Quality
- Electrical Quality
- Kitchen Quality
- Contractor Quality

---

## 📈 Output

The application generates:

- Base AI Cost
- Adjusted Base Cost
- Material Cost
- Labour Cost
- Final Estimated Cost
- Estimated Construction Duration

---

## 🤖 Machine Learning Model

The prediction model is built using a Deep Neural Network developed with PyTorch.

### Model Architecture

```
Input Layer (5 Features)
        ↓
Dense (64)
        ↓
ReLU
        ↓
Dense (64)
        ↓
ReLU
        ↓
Dense (32)
        ↓
ReLU
        ↓
Output Layer
```

The model is trained on residential construction data and uses MinMax Scaling for feature normalization before prediction.

---

## 📱 Screens

- Home Screen
- Construction Details Form
- Material Selection
- Labour Selection
- Cost Estimation Result
- Cost Breakdown

---

## ▶️ Running the Project

### Clone Repository

```bash
git clone https://github.com/yourusername/buildxinfo.git
```

### Frontend

```bash
flutter pub get

flutter run
```

### Backend

Install dependencies

```bash
pip install -r requirements.txt
```

Run FastAPI

```bash
python main.py
```

or

```bash
uvicorn main:app --reload
```

---

## 📦 Backend Dependencies

- FastAPI
- Uvicorn
- PyTorch
- NumPy
- Pandas
- Scikit-learn
- Pydantic

---

## 🎯 Future Improvements

- 3D House Visualization
- Budget Comparison
- PDF Report Generation
- AI-based Material Recommendation
- Cloud Deployment
- Multi-language Support

---

## 👩‍💻 Developed By

**Nifty Rose Mathew**

B.Tech Computer Science & Engineering

Marian Engineering College

---

## 📄 License

This project is developed for educational and research purposes.
