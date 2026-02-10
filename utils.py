import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def preprocess_data(df):
    """
    Preprocesses the data: handles categorical encoding, scaling and train-test split.
    """
    # Detect target column (UCI dataset uses G3 as final grade)
    target_col = 'G3'
    
    # Handle categorical variables (One-Hot Encoding)
    df_encoded = pd.get_dummies(df, drop_first=True)
    
    X = df_encoded.drop(target_col, axis=1)
    y = df_encoded[target_col]
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, X.columns, scaler

def plot_correlation(df, filepath):
    """
    Plots and saves the correlation matrix heatmap.
    """
    plt.figure(figsize=(10, 8))
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Feature Correlation Heatmap')
    plt.tight_layout()
    plt.savefig(filepath)
    plt.close()
