from flask import Flask, request, jsonify, render_template, send_from_directory
import joblib
import os

app = Flask(__name__)

# Load model and vectorizer
MODEL_PATH = 'model.pkl'
VECTORIZER_PATH = 'vectorizer.pkl'

try:
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
except Exception as e:
    print(f"Error loading model: {e}")
    model, vectorizer = None, None

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not model or not vectorizer:
        return jsonify({'error': 'Model not loaded.'}), 500
        
    data = request.json
    text = data.get('text', '')
    
    if not text:
        return jsonify({'error': 'No text provided.'}), 400
        
    # Vectorize and predict
    text_vec = vectorizer.transform([text])
    prediction = model.predict(text_vec)[0]
    
    result = "Spam" if prediction == 1 else "Ham"
    
    return jsonify({
        'text': text,
        'prediction': result
    })

@app.route('/images/<path:filename>')
def custom_static(filename):
    # Serve images from the root directory for graph analysis
    return send_from_directory('.', filename)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
