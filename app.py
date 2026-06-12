from flask import Flask, request, render_template_string
import pickle
import numpy as np

app = Flask(__name__)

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
        body { font-family: Arial; padding: 20px; max-width: 600px; margin: auto; background: #f0f0f0; }
        .container { background: white; padding: 20px; border-radius: 10px; }
        h1 { color: #2c3e50; text-align: center; }
        label { font-weight: bold; display: block; margin-top: 10px; }
        input, select { margin: 5px 0; padding: 8px; width: 100%%; box-sizing: border-box; }
        button { background: #2c3e50; color: white; padding: 10px; margin-top: 10px; cursor: pointer; border: none; border-radius: 5px; width: 100%%; }
        .result { margin-top: 20px; padding: 15px; background: #d4edda; border-radius: 5px; text-align: center; }
        .error { background: #f8d7da; }
        h3 { margin-top: 20px; border-bottom: 1px solid #ccc; padding-bottom: 5px; }
    </style>
</head>
<body>
    <div class="container">
        <h1>🩺 Disease Prediction from Medical Data</h1>
        <form method="POST">
            <label>Select Disease:</label>
            <select name="disease" onchange="this.form.submit()">
                <option value="heart" {% if selected == 'heart' %}selected{% endif %}>Heart Disease</option>
                <option value="diabetes" {% if selected == 'diabetes' %}selected{% endif %}>Diabetes</option>
                <option value="cancer" {% if selected == 'cancer' %}selected{% endif %}>Breast Cancer</option>
            </select>
            
            {% if selected == 'heart' %}
            <h3>Heart Disease Inputs</h3>
            <label>Age:</label> <input name="age" value="50">
            <label>Sex:</label> <select name="sex"><option value="0">Female</option><option value="1">Male</option></select>
            <label>Chest pain type (0-3):</label> <input name="cp" value="0">
            <label>Resting BP:</label> <input name="trestbps" value="120">
            <label>Cholesterol:</label> <input name="chol" value="200">
            <label>Fasting blood sugar >120:</label> <select name="fbs"><option value="0">No</option><option value="1">Yes</option></select>
            <label>Resting ECG (0-2):</label> <input name="restecg" value="0">
            <label>Max heart rate:</label> <input name="thalach" value="150">
            <label>Exercise angina:</label> <select name="exang"><option value="0">No</option><option value="1">Yes</option></select>
            <label>ST depression:</label> <input name="oldpeak" value="1.0">
            <label>Slope (0-2):</label> <input name="slope" value="0">
            <label>Major vessels (0-3):</label> <input name="ca" value="0">
            <label>Thalassemia (1-3):</label> <input name="thal" value="1">
            {% endif %}
            
            {% if selected == 'diabetes' %}
            <h3>Diabetes Inputs</h3>
            <label>Pregnancies:</label> <input name="pregnancies" value="0">
            <label>Glucose:</label> <input name="glucose" value="100">
            <label>Blood Pressure:</label> <input name="bloodpressure" value="70">
            <label>Skin Thickness:</label> <input name="skinthickness" value="20">
            <label>Insulin:</label> <input name="insulin" value="80">
            <label>BMI:</label> <input name="bmi" value="25">
            <label>Diabetes Pedigree Function:</label> <input name="dpf" value="0.5">
            <label>Age:</label> <input name="age2" value="30">
            {% endif %}
            
            {% if selected == 'cancer' %}
            <h3>Breast Cancer Inputs (First 5 features)</h3>
            <label>Mean radius:</label> <input name="radius" value="14">
            <label>Mean texture:</label> <input name="texture" value="19">
            <label>Mean perimeter:</label> <input name="perimeter" value="92">
            <label>Mean area:</label> <input name="area" value="650">
            <label>Mean smoothness:</label> <input name="smoothness" value="0.1">
            {% endif %}
            
            <button type="submit">Predict Disease</button>
        </form>
        
        {% if result %}
        <div class="result"><h3>{{ result }}</h3><p>Confidence: {{ confidence }}%</p></div>
        {% endif %}
        {% if error %}
        <div class="result error"><h3>{{ error }}</h3></div>
        {% endif %}
    </div>
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    confidence = None
    error = None
    selected = request.form.get("disease", "heart")
    
    if request.method == "POST":
        disease = request.form.get("disease")
        try:
            if disease == "heart" and heart_model:
                features = np.array([[float(request.form.get("age",50)), int(request.form.get("sex",0)), int(request.form.get("cp",0)),
                    float(request.form.get("trestbps",120)), float(request.form.get("chol",200)), int(request.form.get("fbs",0)),
                    int(request.form.get("restecg",0)), float(request.form.get("thalach",150)), int(request.form.get("exang",0)),
                    float(request.form.get("oldpeak",1.0)), int(request.form.get("slope",0)), int(request.form.get("ca",0)),
                    int(request.form.get("thal",1))]])
                pred = heart_model.predict(features)[0]
                prob = heart_model.predict_proba(features)[0][1]*100
                result = "Heart Disease Present" if pred==1 else "No Heart Disease"
                confidence = round(prob,1)
            elif disease == "diabetes" and diabetes_model:
                features = np.array([[float(request.form.get("pregnancies",0)), float(request.form.get("glucose",100)),
                    float(request.form.get("bloodpressure",70)), float(request.form.get("skinthickness",20)),
                    float(request.form.get("insulin",80)), float(request.form.get("bmi",25)),
                    float(request.form.get("dpf",0.5)), float(request.form.get("age2",30))]])
                pred = diabetes_model.predict(features)[0]
                prob = diabetes_model.predict_proba(features)[0][1]*100
                result = "Diabetic" if pred==1 else "Non-Diabetic"
                confidence = round(prob,1)
            elif disease == "cancer" and cancer_model:
                features = np.zeros((1,30))
                features[0,0] = float(request.form.get("radius",14))
                features[0,1] = float(request.form.get("texture",19))
                features[0,2] = float(request.form.get("perimeter",92))
                features[0,3] = float(request.form.get("area",650))
                features[0,4] = float(request.form.get("smoothness",0.1))
                pred = cancer_model.predict(features)[0]
                prob = cancer_model.predict_proba(features)[0][1]*100
                result = "Malignant" if pred==1 else "Benign"
                confidence = round(prob,1)
            else:
                error = f"Model for {disease} not found. Train first."
        except Exception as e:
            error = str(e)
    return render_template_string(HTML, result=result, confidence=confidence, error=error, selected=selected)

if __name__ == "__main__":
    print("="*50)
    print("🩺 Disease Prediction App")
    print("Open http://localhost:5000")
    print("="*50)
    app.run(host="0.0.0.0", port=5000, debug=True)
