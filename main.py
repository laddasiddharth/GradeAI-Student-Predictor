import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from utils import preprocess_data, plot_correlation
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import os
import requests

def fetch_real_data():
    """
    Downloads the real UCI Student Performance dataset.
    """
    url = "https://raw.githubusercontent.com/KunjalJethwani/StudentPerformance/master/student-mat.csv"
    filepath = "student_real.csv"
    
    print(f"Downloading real dataset from {url}...")
    response = requests.get(url)
    # The file is semicolon separated on GitHub
    from io import StringIO
    df = pd.read_csv(StringIO(response.content.decode('utf-8')), sep=';')
    
    # Save as standard comma-separated for project use
    df.to_csv(filepath, index=False)
    print(f"Real dataset saved as '{filepath}'.")
    return df

def main():
    print("Starting Student Performance Prediction pipeline...")
    
    # 0. Metadata / Paths
    artifact_dir = 'model_artifacts'
    if not os.path.exists(artifact_dir):
        os.makedirs(artifact_dir)

    # 1. Load Data from CSV
    print("Loading real student data...")
    filename = 'student_real.csv'
    try:
        # standard comma separator
        df = pd.read_csv(filename)
        print(f"Successfully loaded '{filename}'.")
    except FileNotFoundError:
        print(f"'{filename}' not found. Fetching real data...")
        df = fetch_real_data()
    
    # 2. EDA
    print("Performing EDA and plotting correlation...")
    plot_correlation(df, 'correlation_heatmap.png')
    
    # 3. Preprocess
    print("Preprocessing data...")
    X_train, X_test, y_train, y_test, feature_names, scaler = preprocess_data(df)
    
    # Save preprocessing metadata
    joblib.dump(scaler, os.path.join(artifact_dir, 'scaler.joblib'))
    joblib.dump(list(feature_names), os.path.join(artifact_dir, 'feature_names.joblib'))
    
    # Calculate and save feature means (to fill missing inputs in the app)
    # This ensures that for fields not in the UI, we use the 'average' student profile
    df_encoded = pd.get_dummies(df.drop('G3', axis=1, errors='ignore'), drop_first=True)
    feature_means = df_encoded.mean().to_dict()
    joblib.dump(feature_means, os.path.join(artifact_dir, 'feature_means.joblib'))
    
    # Save the original columns (before dummies)
    joblib.dump(list(df.drop('G3', axis=1, errors='ignore').columns), os.path.join(artifact_dir, 'original_columns.joblib'))
    
    # 4. Model 1: Linear Regression
    print("Training Linear Regression model...")
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    lr_preds = lr_model.predict(X_test)
    
    # 5. Model 2: Random Forest
    print("Training Random Forest model...")
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    rf_preds = rf_model.predict(X_test)
    
    # 6. Evaluation
    rf_mse = mean_squared_error(y_test, rf_preds)
    rf_r2 = r2_score(y_test, rf_preds)
    
    print("\n--- Model Evaluation (Target: Final Grade G3) ---")
    print(f"Linear Regression MSE: {mean_squared_error(y_test, lr_preds):.4f}")
    print(f"Linear Regression R2: {r2_score(y_test, lr_preds):.4f}")
    print(f"Random Forest MSE: {rf_mse:.4f}")
    print(f"Random Forest R2: {rf_r2:.4f}")
    
    # Save performance metrics for the web app
    metrics = {
        'rf_mse': rf_mse,
        'rf_r2': rf_r2,
        'accuracy_note': f"{rf_r2*100:.1f}%"
    }
    joblib.dump(metrics, os.path.join(artifact_dir, 'metrics.joblib'))
    
    # Save the best model
    print("Saving best model (Random Forest)...")
    joblib.dump(rf_model, os.path.join(artifact_dir, 'student_model.joblib'))
    
    # 7. Visualization of Results
    print("Visualizing results...")
    plt.figure(figsize=(15, 6))
    
    # Linear Regression Results
    plt.subplot(1, 2, 1)
    plt.scatter(y_test, lr_preds, alpha=0.5, color='blue')
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel('Actual Final Grade (G3)')
    plt.ylabel('Predicted Final Grade (G3)')
    plt.title('Linear Regression: Actual vs Predicted')
    
    # Random Forest Results
    plt.subplot(1, 2, 2)
    plt.scatter(y_test, rf_preds, alpha=0.5, color='green')
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel('Actual Final Grade (G3)')
    plt.ylabel('Predicted Final Grade (G3)')
    plt.title('Random Forest: Actual vs Predicted')
    
    plt.tight_layout()
    plt.savefig('performance_comparison.png')
    plt.close()
    
    # Feature Importance for Random Forest
    plt.figure(figsize=(10, 6))
    importances = rf_model.feature_importances_
    plt.barh(feature_names, importances)
    plt.xlabel('Importance')
    plt.ylabel('Features')
    plt.title('Random Forest Feature Importance')
    plt.tight_layout()
    plt.savefig('feature_importance.png')
    plt.close()

if __name__ == "__main__":
    main()
