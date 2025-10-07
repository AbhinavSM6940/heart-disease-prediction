---
description: Repository Information Overview
alwaysApply: true
---

# Heart Disease Prediction Project Information

## Summary
This project aims to predict the risk of heart disease using various classification algorithms. It utilizes a dataset containing health-related features to train and evaluate different machine learning models including Logistic Regression, Decision Tree, Random Forest, and Neural Networks.

## Structure
- **data/**: Contains dataset files and dataset documentation
- **src/**: Main source code directory
  - **preprocessing/**: Data preprocessing modules
  - **eda/**: Exploratory data analysis scripts
  - **models/**: Machine learning model implementations
  - **evaluation/**: Model evaluation utilities
  - **app/**: Web application implementation
- **templates/**: HTML templates for the web interface
- **requirements.txt**: Project dependencies

## Language & Runtime
**Language**: Python
**Package Manager**: pip
**Web Framework**: Flask

## Dependencies
**Main Dependencies**:
- pandas: Data manipulation and analysis
- numpy: Numerical computing
- scikit-learn: Machine learning algorithms
- tensorflow: Neural network implementation
- flask: Web application framework
- matplotlib/seaborn: Data visualization

## Build & Installation
```bash
pip install -r requirements.txt
```

## Application Structure
**Main Entry Point**: src/app/web_app.py
**Data Processing Flow**:
1. Data loading (load_data)
2. Missing value handling (handle_missing_values)
3. Feature encoding (encode_features)
4. Feature normalization (normalize_features)
5. Model training and prediction

**Models Implemented**:
- LogisticRegressionModel
- DecisionTreeModel
- RandomForestModel
- FeedforwardNN (using MLPClassifier)

## Usage
**Run Web Application**:
```bash
python src/app/web_app.py
```

**Web Interface**:
- Accessible at http://localhost:5000
- Provides form for entering patient data
- Returns predictions from all four models

## Data Analysis
**EDA Functions**:
- plot_distributions: Visualize feature distributions
- calculate_correlations: Generate correlation matrix
- analyze_relationships: Analyze feature relationships with target

**Evaluation Metrics**:
- Accuracy, Precision, Recall, F1-Score, ROC-AUC
- Confusion Matrix visualization
- ROC Curve plotting