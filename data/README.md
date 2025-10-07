# Heart Disease Prediction Dataset

This dataset is used for predicting heart disease using various classification algorithms. Below is the information regarding the dataset, its features, and preprocessing steps.

## Dataset Source

The dataset can be obtained from the UCI Machine Learning Repository or other relevant sources. Ensure to check the licensing and usage terms.

## Features

The dataset contains the following features:

- **Age**: Age of the patient
- **Sex**: Gender of the patient (1 = male; 0 = female)
- **Chest Pain Type**: Type of chest pain (0-3)
- **Resting Blood Pressure**: Blood pressure in mm Hg
- **Cholesterol**: Serum cholesterol in mg/dl
- **Fasting Blood Sugar**: Fasting blood sugar > 120 mg/dl (1 = true; 0 = false)
- **Resting ECG**: Resting electrocardiographic results (0-2)
- **Maximum Heart Rate**: Maximum heart rate achieved
- **Exercise Angina**: Exercise induced angina (1 = yes; 0 = no)
- **Oldpeak**: ST depression induced by exercise relative to rest
- **Slope**: Slope of the peak exercise ST segment (0-2)
- **Number of Major Vessels**: Number of major vessels (0-3) colored by fluoroscopy
- **Thalassemia**: Thalassemia (1 = normal; 0 = fixed defect; 2 = reversable defect)
- **Target**: Diagnosis of heart disease (1 = presence; 0 = absence)

## Preprocessing Steps

1. **Handling Missing Values**: Check for any missing values in the dataset and handle them appropriately (e.g., imputation).
2. **Encoding Categorical Features**: Convert categorical features into numerical format using techniques such as one-hot encoding or label encoding.
3. **Normalizing Numeric Features**: Scale numeric features to a standard range (e.g., using Min-Max scaling or Standardization) to improve model performance.

Ensure to follow these preprocessing steps before feeding the data into the classification models.