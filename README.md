# 🤖 AI Job Automation Risk Predictor

This project predicts the risk of jobs being automated using machine learning.  
It provides a dataset, notebook, trained model, and an interactive **Streamlit app**.

## 📂 Project Structure
- `AI_Job_Automation_Risk_Dataset.csv` – dataset (synthetic, ~750 records)
- `AI_Job_Automation_Risk_Predictor.ipynb` – Jupyter Notebook (EDA, ML pipeline, training, evaluation)
- `automation_risk_model.pkl` – trained ML model (generated after running notebook)
- `app.py` – Streamlit app for predictions
- `requirements.txt` – required Python libraries
- `AI_Job_Automation_Risk_Predictor_Report.pdf` – project report

## 🚀 How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Jupyter Notebook (first time only)
```bash
jupyter notebook AI_Job_Automation_Risk_Predictor.ipynb
```
This will generate `automation_risk_model.pkl`.

### 3. Launch Streamlit App
```bash
streamlit run app.py
```
Go to [http://localhost:8501](http://localhost:8501) in your browser.

## ✨ Features
- Predicts **Low / Medium / High** automation risk for jobs
- Interactive form to input job details
- Probability chart of predictions
- Example dataset with industries, skills, and salaries

## 📊 Use Cases
- Students exploring future career risk
- HR managers analyzing job roles
- Policymakers studying automation impact

---
👨‍💻 Developed as Capstone Project 2 by Shrikanth Dhangar
