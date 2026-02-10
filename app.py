from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import numpy as np
import os

app = Flask(__name__)

# Load model artifacts
MODEL_DIR = 'model_artifacts'
model = joblib.load(os.path.join(MODEL_DIR, 'student_model.joblib'))
scaler = joblib.load(os.path.join(MODEL_DIR, 'scaler.joblib'))
feature_names = joblib.load(os.path.join(MODEL_DIR, 'feature_names.joblib'))
feature_means = joblib.load(os.path.join(MODEL_DIR, 'feature_means.joblib'))
metrics = joblib.load(os.path.join(MODEL_DIR, 'metrics.joblib'))

@app.route('/')
def home():
    return render_template('index.html', confidence=metrics['accuracy_note'])

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get data from request
        data = request.json
        
        # Create a base dataframe with feature means (better default than just 0)
        input_df = pd.DataFrame([feature_means], columns=feature_names)
        
        # Mapping inputs from the UI to the dataframe
        # Numerical inputs
        numerical_cols = ['age', 'Medu', 'Fedu', 'studytime', 'failures', 'absences', 'G1', 'G2']
        for col in numerical_cols:
            if col in data and col in input_df.columns:
                input_df.at[0, col] = float(data[col])
        
        # Handle 'sex' specifically
        if 'sex' in data:
            if data['sex'] == 'M':
                if 'sex_M' in input_df.columns:
                    input_df.at[0, 'sex_M'] = 1
            else:
                if 'sex_M' in input_df.columns:
                    input_df.at[0, 'sex_M'] = 0
        
        # Scale the input
        input_scaled = scaler.transform(input_df)
        
        # Predict
        prediction = model.predict(input_scaled)[0]
        
        # Calculate dynamic certainty (Uncertainty among trees)
        # Random Forest is an ensemble of trees; we can check how much they agree
        tree_predictions = [tree.predict(input_scaled)[0] for tree in model.estimators_]
        prediction_std = np.std(tree_predictions)
        
        # Convert variance to a certainty percentage (Higher agreement = Higher Certainty)
        # A std of 2.0 (on a 20-point scale) is roughly 10% error
        certainty = max(70, min(99, 100 - (prediction_std * 5))) 
        
        # Clip to valid grade range [0, 20]
        prediction = max(0, min(20, prediction))
        
        return jsonify({
            'success': True,
            'prediction': f"{prediction:.1f}",
            'grade_percentage': f"{(prediction/20)*100:.0f}%",
            'certainty': f"{certainty:.1f}%"
        })
        
    except Exception as e:
        print(f"Prediction Error: {e}")
        return jsonify({'success': False, 'error': str(e)})

if __name__ == '__main__':
    print("Predictor App running on http://127.0.0.1:5000")
    app.run(debug=True)
