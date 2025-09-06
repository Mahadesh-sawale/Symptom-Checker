from flask import Flask, request, jsonify, render_template, session
import pickle
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)
app.secret_key = 'supersecretkey'  # Needed for using session

# Load trained model
with open('trained_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Load label encoder
with open('label_encoder.pkl', 'rb') as f:
    label_encoder = pickle.load(f)

# Load CSV files
df_severity = pd.read_csv('datasets/Symptom-severity.csv')
df_description = pd.read_csv('datasets/symptom_Description.csv')
df_precaution = pd.read_csv('datasets/symptom_precaution.csv')

# Severity mapping
severity_dict = dict(zip(df_severity['Symptom'], df_severity['weight']))
symptom_list = sorted(df_severity['Symptom'].dropna().unique().tolist())

# Prepare similarity matrix
vectorizer = CountVectorizer().fit_transform(symptom_list)
similarity_matrix = cosine_similarity(vectorizer)

def get_similar_symptoms(symptom, top_n=5):
    if symptom not in symptom_list:
        return []
    index = symptom_list.index(symptom)
    sim_scores = list(enumerate(similarity_matrix[index]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:top_n+1]
    return [symptom_list[i] for i, score in sim_scores]

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/chat')
def chat():
    session['symptoms'] = []
    return render_template('chat.html', symptoms=symptom_list)

@app.route('/submit', methods=['POST'])
def submit():
    symptom = request.form['symptom']
    if 'symptoms' not in session:
        session['symptoms'] = []
    session['symptoms'].append(symptom)
    return next_question()

@app.route('/next', methods=['GET'])
def next_question():
    return predict_disease()

@app.route('/suggest', methods=['POST'])
def suggest():
    data = request.get_json()
    symptom = data.get('symptom', '')
    suggestions = get_similar_symptoms(symptom)
    return jsonify({'suggestions': suggestions})

def predict_disease():
    symptoms = session.get('symptoms', [])
    input_vector = [severity_dict.get(symptom.strip(), 0) for symptom in symptoms]
    input_vector += [0] * (17 - len(input_vector))  # Pad to 17

    probabilities = model.predict_proba([input_vector])[0]
    max_index = np.argmax(probabilities)
    predicted_disease = label_encoder.inverse_transform([max_index])[0]
    confidence = round(probabilities[max_index] * 100, 2)

    description = df_description[df_description["Disease"] == predicted_disease]["Description"].values
    description = description[0] if len(description) > 0 else "❌ No description available."

    row = df_precaution[df_precaution["Disease"] == predicted_disease]
    if not row.empty:
        precautions = row.iloc[0][["Precaution_1", "Precaution_2", "Precaution_3", "Precaution_4"]].dropna().tolist()
    else:
        precautions = ["❌ No precautions available."]

    return jsonify({
        'prediction': predicted_disease,
        'description': description,
        'precautions': precautions,
        'confidence': confidence
    })

if __name__ == '__main__':
    app.run(debug=True)
