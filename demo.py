import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from imblearn.over_sampling import SMOTE

# Load dataset
df_symptoms = pd.read_csv('datasets/dataset.csv')
df_severity = pd.read_csv('datasets/Symptom-severity.csv')
df_description = pd.read_csv('datasets/symptom_Description.csv')
df_precaution = pd.read_csv('datasets/symptom_precaution.csv')


# Fill NaN values with empty string
df_symptoms.fillna("", inplace=True)

print("✅ Data Loaded Successfully")
# Convert symptoms to severity scores
severity_dict = dict(zip(df_severity['Symptom'], df_severity['weight']))

def convert_symptoms_to_severity(row):
    symptoms = row[1:].dropna().values  # Ignore Disease column
    return [severity_dict.get(symptom.strip(), 0) for symptom in symptoms]

# Apply the function
X = df_symptoms.apply(convert_symptoms_to_severity, axis=1)
X = X.apply(lambda x: x + [0] * (17 - len(x)))  # Pad shorter symptom lists with 0
X = np.array(X.tolist())  # Convert to NumPy array

# Encode disease labels
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(df_symptoms["Disease"])  # Convert disease names to numbers

print("✅ Symptoms Converted to Numeric Features")
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

print(f"✅ Data Balanced with SMOTE: {X_resampled.shape[0]} samples")
# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled, test_size=0.2, random_state=42)

# Train Random Forest Classifier
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print("✅ Model Trained Successfully")
def predict_disease(symptom_list):
    # Convert symptoms to severity scores
    input_vector = [severity_dict.get(symptom.strip(), 0) for symptom in symptom_list]
    input_vector += [0] * (17 - len(input_vector))  # Pad to fixed length

    # Predict disease
    prediction = model.predict([input_vector])[0]
    predicted_disease = label_encoder.inverse_transform([prediction])[0]

    # ===== Check Description =====
    if predicted_disease in df_description["Disease"].values:
        description = df_description[df_description["Disease"] == predicted_disease]["Description"].values[0]
    else:
        description = "❌ No description available for this disease."

    # ===== Check Precautions =====
    if predicted_disease in df_precaution["Disease"].values:
        row = df_precaution[df_precaution["Disease"] == predicted_disease]
        precautions = row[["Precaution_1", "Precaution_2", "Precaution_3", "Precaution_4"]].values[0]
        precautions = [p for p in precautions if pd.notna(p)]
    else:
        precautions = ["❌ No precautions available."]

    return predicted_disease, description, precautions
symptoms = ["itching", "skin_rash", "nodal_skin_eruptions"]

predicted_disease, description, precautions = predict_disease(symptoms)

print(f"🦠 Predicted Disease: {predicted_disease}")
print(f"📄 Description: {description}")
print(f"🩺 Precautions: {', '.join(precautions)}")

import pickle

# Train your model
# model = SomeClassifier().fit(X_train, y_train)

# Save the model
with open('trained_model.pkl', 'wb') as f:
    pickle.dump(model, f)
