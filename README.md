# Heart Disease Prediction Project

This project aims to predict the risk of heart disease using various classification algorithms. It utilizes a dataset containing various health-related features to train and evaluate different machine learning models.

## Project Structure

```
heart-disease-prediction
├── data
│   └── README.md
├── src
│   ├── preprocessing
│   │   └── preprocess.py
│   ├── eda
│   │   └── eda.py
│   ├── models
│   │   └── classifier.py
│   ├── evaluation
│   │   └── evaluate.py
│   └── app
│       └── web_app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Dataset

The dataset used in this project is sourced from [insert dataset source here]. It contains the following features:

- Age
- Sex
- Chest Pain Type
- Resting Blood Pressure
- Serum Cholesterol
- Fasting Blood Sugar
- Resting ECG results
- Maximum Heart Rate Achieved
- Exercise Angina
- ST Depression
- Slope of the Peak Exercise ST Segment
- Number of Major Vessels
- Thalassemia
- Target Variable (Heart Disease: 0 = No, 1 = Yes)

## Features and Preprocessing

Before training the models, the data undergoes several preprocessing steps, including:

- Handling missing values
- Encoding categorical features
- Normalizing numeric features

These steps are implemented in the `src/preprocessing/preprocess.py` file.

## Exploratory Data Analysis (EDA)

Exploratory Data Analysis is performed to understand the dataset better. This includes visualizing distributions, calculating correlations, and analyzing relationships to the target variable. The EDA functions are located in `src/eda/eda.py`.

## Model Implementation

Various classification models are implemented in the `src/models/classifier.py` file. The models include:

- Logistic Regression
- Decision Tree
- Random Forest
- Feedforward Neural Network

Each model is trained and evaluated on the dataset.

## Model Evaluation

The models are evaluated using metrics such as accuracy, precision, recall, F1-Score, and ROC-AUC. Evaluation functions are defined in `src/evaluation/evaluate.py`.

## Web Application (Optional)

An optional web application is created using Streamlit or Flask to provide a user interface for predicting heart disease risk. The web app code is located in `src/app/web_app.py`.

## Requirements

To install the necessary dependencies, run:

```
pip install -r requirements.txt
```

## Usage

To run the web application, execute the following command:

```
python src/app/web_app.py
```

## License

This project is licensed under the MIT License.