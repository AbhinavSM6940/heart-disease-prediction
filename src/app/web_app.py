from flask import Flask, request, jsonify, render_template
import numpy as np
import pandas as pd
import os
import sys
from sklearn.preprocessing import StandardScaler

# Add parent directory to path to make imports work
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# Adjust imports for both package and local execution
try:
    # Try package import first
    from src.preprocessing.preprocess import load_data, handle_missing_values, encode_features, normalize_features
    from src.models.classifier import LogisticRegressionModel, DecisionTreeModel, RandomForestModel, FeedforwardNN
except ImportError:
    # Fall back to relative import
    from preprocessing.preprocess import load_data, handle_missing_values, encode_features, normalize_features
    from models.classifier import LogisticRegressionModel, DecisionTreeModel, RandomForestModel, FeedforwardNN

# Set template directory correctly
template_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'templates')
app = Flask(__name__, template_folder=template_dir)

# Load and preprocess data
try:
    # Try to find the dataset in the correct location
    data_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data', 'dataset.csv')
    if not os.path.exists(data_path):
        # If not found, try alternative paths
        alternative_paths = [
            os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data', 'dataset.csv'),
            os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'dataset.csv'),
            'data/dataset.csv'
        ]
        for path in alternative_paths:
            if os.path.exists(path):
                data_path = path
                break
    
    print(f"Loading dataset from: {data_path}")
    data = load_data(data_path)
except FileNotFoundError:
    raise FileNotFoundError(f"Dataset file not found at '{data_path}'. Please check the path.")

try:
    data = handle_missing_values(data)
    data = encode_features(data)
    # Fit scaler on training data
    scaler = StandardScaler()
    numeric_cols = data.select_dtypes(include=["float64", "int64"]).columns
    if "target" in numeric_cols:
        numeric_cols = numeric_cols.drop("target")
    data[numeric_cols] = scaler.fit_transform(data[numeric_cols])
except Exception as e:
    raise RuntimeError(f"Error during data preprocessing: {e}")

if 'target' not in data.columns:
    raise ValueError("Dataset must contain a 'target' column.")

X, y = data.drop('target', axis=1), data['target']

# Initialize models
try:
    logistic_model = LogisticRegressionModel()
    decision_tree_model = DecisionTreeModel()
    random_forest_model = RandomForestModel()
    nn_model = FeedforwardNN()
except Exception as e:
    raise ImportError(f"Error initializing models: {e}")

# Train models
try:
    logistic_model.train(X, y)
    decision_tree_model.train(X, y)
    random_forest_model.train(X, y)
    nn_model.train(X, y)
except Exception as e:
    raise RuntimeError(f"Error training models: {e}")

@app.route('/')
def home():
    index_path = os.path.join(template_dir, 'index.html')
    if not os.path.exists(index_path):
        return "<h1>Error: index.html not found in templates folder.</h1>", 404
    try:
        return render_template('index.html')
    except Exception as e:
        return f"<h1>Error rendering template: {e}</h1>", 500

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get form data and convert to appropriate types
        input_data = request.form.to_dict()
        
        # Convert string values to numeric
        for key in input_data:
            try:
                input_data[key] = float(input_data[key])
            except ValueError:
                pass  # Keep as string if conversion fails
        
        print(f"Received input data: {input_data}")
        
        # Create DataFrame from input
        input_df = pd.DataFrame([input_data])

        # Apply preprocessing
        input_df = encode_features(input_df)
        input_df[numeric_cols] = scaler.transform(input_df[numeric_cols])

        # Ensure input has same columns as training data
        missing_cols = set(X.columns) - set(input_df.columns)
        for col in missing_cols:
            input_df[col] = 0
        
        # Ensure columns are in the same order
        input_df = input_df[X.columns]
        
        print(f"Processed input shape: {input_df.shape}")
        
        # Make predictions
        logistic_pred = logistic_model.predict(input_df)
        decision_tree_pred = decision_tree_model.predict(input_df)
        random_forest_pred = random_forest_model.predict(input_df)
        nn_pred = nn_model.predict(input_df)
        
        print(f"Predictions: LR={logistic_pred}, DT={decision_tree_pred}, RF={random_forest_pred}, NN={nn_pred}")

        # Ensure NN output is a class label
        if hasattr(nn_pred, "__len__") and len(nn_pred) > 0:
            if isinstance(nn_pred[0], (float, np.floating)):
                nn_pred = [1 if p >= 0.5 else 0 for p in nn_pred]
            elif isinstance(nn_pred[0], (np.ndarray, list)):
                nn_pred = [1 if p[0] >= 0.5 else 0 for p in nn_pred]

        # Format results
        results = {
            'Logistic Regression Prediction': int(logistic_pred[0]),
            'Decision Tree Prediction': int(decision_tree_pred[0]),
            'Random Forest Prediction': int(random_forest_pred[0]),
            'Neural Network Prediction': int(nn_pred[0])
        }
        
        # Add interpretation
        risk_level = "High" if sum([results[k] for k in results]) >= 2 else "Low"
        results['Risk Level'] = risk_level
        
        return jsonify(results)
    except Exception as e:
        import traceback
        print(f"Error in prediction: {e}")
        print(traceback.format_exc())
        return jsonify({'error': str(e)}), 400

def run_app():
    app.run(debug=True)

if __name__ == '__main__':
    run_app()