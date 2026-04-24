# ============================================================
#   Student Performance Predictor
#   Author  : Your Name
#   Model   : Linear Regression
#   Libraries: pandas, matplotlib, scikit-learn, numpy
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
# 1.  GENERATE SAMPLE DATASET
# ─────────────────────────────────────────────
def generate_dataset(n_samples: int = 200, random_state: int = 42) -> pd.DataFrame:
    """
    Create a realistic synthetic dataset.
    Features:
        study_hours     – hours studied per day  (1–10)
        attendance      – attendance percentage  (50–100)
        previous_score  – score in last exam     (30–100)
    Target:
        final_score     – final exam marks       (0–100)
    """
    rng = np.random.RandomState(random_state)

    study_hours    = rng.uniform(1, 10, n_samples)
    attendance     = rng.uniform(50, 100, n_samples)
    previous_score = rng.uniform(30, 100, n_samples)

    # Ground-truth relationship + noise
    noise = rng.normal(0, 4, n_samples)
    final_score = (
        3.5 * study_hours
        + 0.3 * attendance
        + 0.45 * previous_score
        - 10
        + noise
    ).clip(0, 100)

    df = pd.DataFrame({
        "study_hours":    np.round(study_hours, 2),
        "attendance":     np.round(attendance, 2),
        "previous_score": np.round(previous_score, 2),
        "final_score":    np.round(final_score, 2),
    })
    return df


# ─────────────────────────────────────────────
# 2.  EXPLORATORY DATA ANALYSIS
# ─────────────────────────────────────────────
def explore_data(df: pd.DataFrame) -> None:
    print("\n" + "="*55)
    print("   EXPLORATORY DATA ANALYSIS")
    print("="*55)
    print(f"\n📊  Shape       : {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"🔍  Missing vals: {df.isnull().sum().sum()}")
    print("\n--- Descriptive Statistics ---")
    print(df.describe().round(2).to_string())

    print("\n--- Correlation with Final Score ---")
    corr = df.corr()["final_score"].drop("final_score").sort_values(ascending=False)
    for feat, val in corr.items():
        bar = "█" * int(abs(val) * 30)
        print(f"  {feat:<18} {val:+.4f}  {bar}")


# ─────────────────────────────────────────────
# 3.  TRAIN THE MODEL
# ─────────────────────────────────────────────
def train_model(df: pd.DataFrame):
    """Split data, scale features, train Linear Regression."""
    FEATURES = ["study_hours", "attendance", "previous_score"]
    TARGET   = "final_score"

    X = df[FEATURES].values
    y = df[TARGET].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    model = LinearRegression()
    model.fit(X_train, y_train)

    return model, scaler, X_train, X_test, y_train, y_test, FEATURES


# ─────────────────────────────────────────────
# 4.  EVALUATE THE MODEL
# ─────────────────────────────────────────────
def evaluate_model(model, X_test, y_test, features) -> dict:
    y_pred = model.predict(X_test)

    metrics = {
        "MAE"  : mean_absolute_error(y_test, y_pred),
        "MSE"  : mean_squared_error(y_test, y_pred),
        "RMSE" : np.sqrt(mean_squared_error(y_test, y_pred)),
        "R²"   : r2_score(y_test, y_pred),
    }

    print("\n" + "="*55)
    print("   MODEL EVALUATION")
    print("="*55)
    print(f"\n  {'Metric':<8}  Value")
    print(f"  {'-'*22}")
    for k, v in metrics.items():
        print(f"  {k:<8}  {v:.4f}")

    print("\n--- Feature Coefficients (after scaling) ---")
    for feat, coef in zip(features, model.coef_):
        direction = "↑" if coef > 0 else "↓"
        print(f"  {feat:<18} {coef:+.4f}  {direction}")
    print(f"  {'Intercept':<18} {model.intercept_:+.4f}")

    return metrics, y_pred


# ─────────────────────────────────────────────
# 5.  VISUALISATIONS
# ─────────────────────────────────────────────
def plot_results(df, y_test, y_pred, model, scaler, features):
    plt.rcParams.update({
        "figure.facecolor": "#0f0f1a",
        "axes.facecolor"  : "#1a1a2e",
        "axes.edgecolor"  : "#3a3a5c",
        "axes.labelcolor" : "#e0e0f0",
        "xtick.color"     : "#a0a0c0",
        "ytick.color"     : "#a0a0c0",
        "text.color"      : "#e0e0f0",
        "grid.color"      : "#2a2a4a",
        "grid.linestyle"  : "--",
        "grid.alpha"      : 0.5,
        "font.family"     : "monospace",
    })

    ACCENT   = "#7c3aed"
    ACCENT2  = "#06b6d4"
    POSITIVE = "#10b981"
    WARNING  = "#f59e0b"

    fig = plt.figure(figsize=(16, 12))
    fig.suptitle("Student Performance Predictor — Analysis Report",
                 fontsize=17, fontweight="bold", color="#e0e0f0", y=0.98)

    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.38)

    # ── Plot 1 : Actual vs Predicted ──────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.scatter(y_test, y_pred, alpha=0.7, color=ACCENT, s=40, edgecolors="white", linewidths=0.3)
    lims = [min(y_test.min(), y_pred.min()) - 3, max(y_test.max(), y_pred.max()) + 3]
    ax1.plot(lims, lims, "--", color=ACCENT2, linewidth=1.8, label="Perfect fit")
    ax1.set_xlabel("Actual Score")
    ax1.set_ylabel("Predicted Score")
    ax1.set_title("Actual vs Predicted", fontweight="bold")
    ax1.legend(fontsize=8)
    ax1.grid(True)

    # ── Plot 2 : Residuals ────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    residuals = y_test - y_pred
    ax2.scatter(y_pred, residuals, alpha=0.7, color=WARNING, s=40, edgecolors="white", linewidths=0.3)
    ax2.axhline(0, color=ACCENT2, linewidth=1.8, linestyle="--")
    ax2.set_xlabel("Predicted Score")
    ax2.set_ylabel("Residual (Actual − Predicted)")
    ax2.set_title("Residual Plot", fontweight="bold")
    ax2.grid(True)

    # ── Plot 3 : Residual Distribution ───────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.hist(residuals, bins=20, color=ACCENT, edgecolor="#0f0f1a", alpha=0.85)
    ax3.axvline(0, color=ACCENT2, linewidth=2, linestyle="--")
    ax3.set_xlabel("Residual Value")
    ax3.set_ylabel("Frequency")
    ax3.set_title("Residual Distribution", fontweight="bold")
    ax3.grid(True)

    # ── Plot 4 : Feature vs Score (study hours) ───────────
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.scatter(df["study_hours"], df["final_score"], alpha=0.6, color=POSITIVE, s=30, edgecolors="white", linewidths=0.3)
    m, b = np.polyfit(df["study_hours"], df["final_score"], 1)
    x_line = np.linspace(df["study_hours"].min(), df["study_hours"].max(), 100)
    ax4.plot(x_line, m * x_line + b, color=ACCENT2, linewidth=2)
    ax4.set_xlabel("Study Hours / Day")
    ax4.set_ylabel("Final Score")
    ax4.set_title("Study Hours vs Score", fontweight="bold")
    ax4.grid(True)

    # ── Plot 5 : Feature vs Score (attendance) ────────────
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.scatter(df["attendance"], df["final_score"], alpha=0.6, color=WARNING, s=30, edgecolors="white", linewidths=0.3)
    m, b = np.polyfit(df["attendance"], df["final_score"], 1)
    x_line = np.linspace(df["attendance"].min(), df["attendance"].max(), 100)
    ax5.plot(x_line, m * x_line + b, color=ACCENT2, linewidth=2)
    ax5.set_xlabel("Attendance (%)")
    ax5.set_ylabel("Final Score")
    ax5.set_title("Attendance vs Score", fontweight="bold")
    ax5.grid(True)

    # ── Plot 6 : Correlation Heatmap ─────────────────────
    ax6 = fig.add_subplot(gs[1, 2])
    corr_matrix = df.corr().round(2)
    cols = corr_matrix.columns.tolist()
    n    = len(cols)
    im   = ax6.imshow(corr_matrix.values, cmap="cool", vmin=-1, vmax=1, aspect="auto")
    ax6.set_xticks(range(n)); ax6.set_xticklabels(cols, rotation=35, ha="right", fontsize=7)
    ax6.set_yticks(range(n)); ax6.set_yticklabels(cols, fontsize=7)
    for i in range(n):
        for j in range(n):
            ax6.text(j, i, f"{corr_matrix.values[i, j]:.2f}",
                     ha="center", va="center", fontsize=8,
                     color="white" if abs(corr_matrix.values[i, j]) > 0.5 else "#333")
    plt.colorbar(im, ax=ax6, fraction=0.046, pad=0.04)
    ax6.set_title("Correlation Heatmap", fontweight="bold")

    plt.savefig("results/analysis_report.png", dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print("\n  📈  Plot saved → results/analysis_report.png")
    plt.show()


# ─────────────────────────────────────────────
# 6.  PREDICT NEW STUDENTS
# ─────────────────────────────────────────────
def predict_new_students(model, scaler):
    print("\n" + "="*55)
    print("   PREDICTIONS ON NEW STUDENTS")
    print("="*55)

    new_students = pd.DataFrame({
        "study_hours"   : [2,  5,  8,  1,  9],
        "attendance"    : [60, 75, 90, 55, 95],
        "previous_score": [40, 60, 80, 35, 88],
    })

    X_new  = scaler.transform(new_students.values)
    preds  = model.predict(X_new).clip(0, 100).round(1)
    new_students["predicted_score"] = preds

    grade_map = lambda s: (
        "A+" if s >= 90 else "A"  if s >= 80 else
        "B"  if s >= 70 else "C"  if s >= 60 else
        "D"  if s >= 50 else "F"
    )
    new_students["grade"] = new_students["predicted_score"].apply(grade_map)

    print("\n" + new_students.to_string(index=False))
    return new_students


# ─────────────────────────────────────────────
# 7.  MAIN
# ─────────────────────────────────────────────
def main():
    import os
    os.makedirs("results", exist_ok=True)

    print("\n" + "="*55)
    print("   STUDENT PERFORMANCE PREDICTOR")
    print("   Using Linear Regression")
    print("="*55)

    # Step 1 – Data
    print("\n[1/5]  Generating dataset …")
    df = generate_dataset(n_samples=200)
    df.to_csv("results/student_data.csv", index=False)
    print(f"       ✅  Dataset saved → results/student_data.csv")

    # Step 2 – EDA
    print("\n[2/5]  Exploratory Data Analysis …")
    explore_data(df)

    # Step 3 – Train
    print("\n[3/5]  Training Linear Regression model …")
    model, scaler, X_train, X_test, y_train, y_test, features = train_model(df)
    print(       "       ✅  Model trained successfully!")

    # Step 4 – Evaluate
    print("\n[4/5]  Evaluating model …")
    metrics, y_pred = evaluate_model(model, X_test, y_test, features)

    # Step 5 – Visualise
    print("\n[5/5]  Generating visualisation report …")
    plot_results(df, y_test, y_pred, model, scaler, features)

    # Bonus – Predict
    predict_new_students(model, scaler)

    print("\n" + "="*55)
    print("   ✅  All done! Check the 'results/' folder.")
    print("="*55 + "\n")


if __name__ == "__main__":
    main()
