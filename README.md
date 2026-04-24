# 🎓 Student Performance Predictor

A machine learning project that predicts student final exam scores using **Linear Regression**, based on three key features: study hours, attendance, and previous scores.

---

## 📌 Project Overview

| Item | Detail |
|------|--------|
| **Goal** | Predict a student's final score |
| **Model** | Linear Regression |
| **Language** | Python 3.8+ |
| **Libraries** | pandas, numpy, matplotlib, scikit-learn |

---

## 📁 Project Structure

```
student-performance-predictor/
│
├── student_performance.py   ← Main script (run this)
├── requirements.txt         ← Python dependencies
├── README.md                ← You are here
│
└── results/                 ← Auto-created on first run
    ├── student_data.csv         ← Generated dataset
    └── analysis_report.png      ← Visualisation report
```

---

## 🚀 How to Run

### 1. Clone the repository
```bash
git clone https://github.com/your-username/student-performance-predictor.git
cd student-performance-predictor
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the project
```bash
python student_performance.py
```

---

## 📊 Features Used

| Feature | Description | Range |
|---------|-------------|-------|
| `study_hours` | Hours studied per day | 1 – 10 |
| `attendance` | Attendance percentage | 50 – 100 % |
| `previous_score` | Score in last exam | 30 – 100 |

**Target variable:** `final_score` (0 – 100)

---

## 📈 Output

Running the script will:

1. **Generate** a synthetic dataset of 200 students
2. **Perform EDA** — statistics, correlations
3. **Train** a Linear Regression model (80/20 split)
4. **Evaluate** — MAE, MSE, RMSE, R² score
5. **Plot** a 6-panel visual report
6. **Predict** scores for 5 new sample students

### Sample Terminal Output
```
=======================================================
   STUDENT PERFORMANCE PREDICTOR
   Using Linear Regression
=======================================================

[1/5]  Generating dataset …
       ✅  Dataset saved → results/student_data.csv

[2/5]  Exploratory Data Analysis …

[3/5]  Training Linear Regression model …
       ✅  Model trained successfully!

[4/5]  Evaluating model …
  Metric    Value
  ──────────────────────
  MAE       3.xxxx
  MSE       xx.xxxx
  RMSE      x.xxxx
  R²        0.9x

[5/5]  Generating visualisation report …
```

---

## 🖼️ Visualisation Report

The script generates a 6-panel chart saved to `results/analysis_report.png`:

- **Actual vs Predicted** — how close predictions are
- **Residual Plot** — checks model assumptions
- **Residual Distribution** — should be normally distributed
- **Study Hours vs Score** — trend line
- **Attendance vs Score** — trend line
- **Correlation Heatmap** — feature relationships

---

## 🧠 How the Model Works

```
Final Score = w1×(study_hours) + w2×(attendance) + w3×(previous_score) + bias
```

Features are standardised using `StandardScaler` before training so all weights are on the same scale.

---

## 🏫 Grade Mapping

| Score | Grade |
|-------|-------|
| ≥ 90  | A+    |
| ≥ 80  | A     |
| ≥ 70  | B     |
| ≥ 60  | C     |
| ≥ 50  | D     |
| < 50  | F     |

---

## 📚 Concepts Covered

- Data generation & preprocessing
- Exploratory Data Analysis (EDA)
- Feature scaling (StandardScaler)
- Train/Test split
- Linear Regression (scikit-learn)
- Model evaluation metrics (MAE, MSE, RMSE, R²)
- Data visualisation (matplotlib)

---

## 🔮 Future Improvements

- [ ] Add a web interface using Streamlit
- [ ] Try Polynomial Regression for non-linear patterns
- [ ] Add more features (sleep hours, extracurricular, etc.)
- [ ] Use a real-world dataset (e.g., from Kaggle)
- [ ] Add cross-validation

---

## 👤 Author

**Your Name**  
B.Tech / BSc Student  
[GitHub](https://github.com/your-username) · [LinkedIn](https://linkedin.com/in/your-profile)

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
