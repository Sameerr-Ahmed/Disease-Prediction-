from flask import Flask, request, render_template_string
import pickle
import numpy as np

app = Flask(__name__)

# Load models
def load_model(path):
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except:
        return None

heart_model = load_model("saved_models/heart__random_forest.pkl")
diabetes_model = load_model("saved_models/diabetes__random_forest.pkl")
cancer_model = load_model("saved_models/breast_cancer__random_forest.pkl")

HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>Disease Predictor</title>
    <style>
        body { font-family: Arial; padding: 20px; max-width: 600px; margin: auto; }
        input, select { margin: 5px 0; padding: 8px; width: 100%; }
        button { background: blue; color: white; padding: 10px; margin-top: 10px; cursor: pointer; }
        .result { margin-top: 20px; padding: 10px; background: #e0e0e0; }
    </style>
</head>
<body>
    <h1> Disease Prediction</h1>
    <form method="POST">
        <label>Select Disease:</label>
        <select name="disease">
            <option value="heart">Heart Disease</option>
            <option value="diabetes">Diabetes</option>
            <option value="cancer">Breast Cancer</option>
        </select>
        
        <h3>Heart Disease Inputs</h3>
        <input name="age" placeholder="Age" value="50">
        <select name="sex">
            <option value="0">Female</option>
            <option value="1">Male</option>
        </select>
        <input name="cp" placeholder="Chest pain type (0-3)" value="0">
        <input name="trestbps" placeholder="Resting BP" value="120">
        <input name="chol" placeholder="Cholesterol" value="200">
        <select name="fbs">
            <option value="0">Fasting blood sugar ≤120</option>
            <option value="1">Fasting blood sugar >120</option>
        </select>
        <input name="restecg" placeholder="Resting ECG (0-2)" value="0">
        <input name="thalach" placeholder="Max heart rate" value="150">
        <select name="exang">
            <option value="0">No exercise angina</option>
            <option value="1">Exercise angina</option>
        </select>
        <input name="oldpeak" placeholder="ST depression" value="1.0">
        <input name="slope" placeholder="Slope (0-2)" value="0">
        <input name="ca" placeholder="Major vessels (0-3)" value="0">
        <input name="thal" placeholder="Thalassemia (1-3)" value="1">
        
        <h3>Diabetes Inputs</h3>
        <input name="pregnancies" placeholder="Pregnancies" value="0">
        <input name="glucose" placeholder="Glucose" value="100">
        <input name="bloodpressure" placeholder="Blood Pressure" value="70">
        <input name="skinthickness" placeholder="Skin Thickness" value="20">
        <input name="insulin" placeholder="Insulin" value="80">
        <input name="bmi" placeholder="BMI" value="25">
        <input name="dpf" placeholder="Diabetes Pedigree Function" value="0.5">
        <input name="age2" placeholder="Age" value="30">
        
        <button type="submit">Predict</button>
    </form>
    
    {% if result %}
    <div class="result">
        <h3>Prediction: {{ result }}</h3>
        <p>Confidence: {{ confidence }}%</p>
    </div>
    {% endif %}
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    confidence = None
    
    if request.method == "POST":
        disease = request.form.get("disease")
        
        if disease == "heart" and heart_model:
            # Extract heart features
            features = np.array([[
                float(request.form.get("age", 50)),
                int(request.form.get("sex", 0)),
                int(request.form.get("cp", 0)),
                float(request.form.get("trestbps", 120)),
                float(request.form.get("chol", 200)),
                int(request.form.get("fbs", 0)),
                int(request.form.get("restecg", 0)),
                float(request.form.get("thalach", 150)),
                int(request.form.get("exang", 0)),
                float(request.form.get("oldpeak", 1.0)),
                int(request.form.get("slope", 0)),
                int(request.form.get("ca", 0)),
                int(request.form.get("thal", 1))
            ]])
            pred = heart_model.predict(features)[0]
            prob = heart_model.predict_proba(features)[0][1] * 100
            result = "Heart Disease Present" if pred == 1 else "No Heart Disease"
            confidence = round(prob, 1)
            
        elif disease == "diabetes" and diabetes_model:
            features = np.array([[
                float(request.form.get("pregnancies", 0)),
                float(request.form.get("glucose", 100)),
                float(request.form.get("bloodpressure", 70)),
                float(request.form.get("skinthickness", 20)),
                float(request.form.get("insulin", 80)),
                float(request.form.get("bmi", 25)),
                float(request.form.get("dpf", 0.5)),
                float(request.form.get("age2", 30))
            ]])
            pred = diabetes_model.predict(features)[0]
            prob = diabetes_model.predict_proba(features)[0][1] * 100
            result = "Diabetic" if pred == 1 else "Non-Diabetic"
            confidence = round(prob, 1)
            
        elif disease == "cancer" and cancer_model:
        
            features = np.zeros((1, 30))
            pred = cancer_model.predict(features)[0]
            prob = cancer_model.predict_proba(features)[0][1] * 100
            result = "Malignant" if pred == 1 else "Benign"
            confidence = round(prob, 1)
        else:
            result = "Model not found. Train the model first."
            confidence = 0
    
    return render_template_string(HTML, result=result, confidence=confidence)

if __name__ == "__main__":
    print("Starting Flask server at http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=True)