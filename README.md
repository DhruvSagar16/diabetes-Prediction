
#  🩺 Diabetes Prediction using Machine Learning

## 📌 Problem Statement  
Diabetes is one of the most common chronic diseases worldwide. Early detection can help patients take preventive measures and manage their health better.  
However, diagnosis often requires costly tests and medical expertise.  

 This project solves the problem by building a **Machine Learning model** that predicts the likelihood of diabetes using basic medical attributes like **Glucose, Blood Pressure, BMI, Insulin, and Age**.  
It empowers healthcare workers, students, and individuals to get quick predictions with high accuracy.


Checkout: https://diabetes-predictions1.streamlit.app/
---

## 🚀 Project Overview  
- Performed **data preprocessing & cleaning** (handling missing values, outliers).  
- Conducted **Exploratory Data Analysis (EDA)** to understand trends and distributions.  
- Implemented **multiple ML algorithms** (Logistic Regression, Decision Tree, SVM, Random Forest).  
- Selected **Random Forest Classifier** as the best model with **98.7% accuracy**.  
- Built a **prediction function & app (app.py)** for real-time diabetes prediction.  

This project can be used as a **decision support tool** for early screening of diabetes.

---


### 2️⃣ Create & activate virtual environment (recommended)

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Mac/Linux
source venv/bin/activate
```

### 3️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

### 4️⃣ Run the app

If you are using **Streamlit**:

```bash
streamlit run app.py
```

Then open the link shown in terminal (usually [http://localhost:8501/](http://localhost:8501/)).

---

## 📊 Model Performance

* Accuracy (Test Set): **98.75%**
* Very few misclassifications as shown in the confusion matrix
* Balanced performance across both classes (diabetic vs non-diabetic)

---

## 🧑‍💻 Example Prediction

```python
from app import predict_diabetes

# Example input (Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DPF, Age)
prediction = predict_diabetes(2, 81, 72, 15, 76, 30.1, 0.547, 25)

if prediction == 1:
    print("⚠️ High chance of diabetes")
else:
    print("✅ Low chance of diabetes")
```

---

## 📌 Requirements

* Python 3.8+
* pandas, numpy, scikit-learn, matplotlib, seaborn, streamlit

Install all dependencies with:

```bash
pip install -r requirements.txt
```

---

## 🌍 Real-World Applications

* 🏥 **Hospitals/Clinics**: Quick screening tool before lab tests
* 👨‍👩‍👧 **Individuals**: Early warning system for lifestyle changes
* 📊 **Data Science learners**: Hands-on project for classification problems
* 💻 **Developers**: Base project for healthcare ML apps
