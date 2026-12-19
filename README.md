# CardioGuard AI — Heart Disease Risk Predictor

A Machine Learning web application that predicts heart disease risk from clinical parameters using a tuned K-Nearest Neighbors (KNN) classifier wrapped in a Flask backend with a dark glassmorphism UI.

## Features
- Data preprocessing: median imputation for impossible zero values in `Cholesterol` and `RestingBP`, one-hot encoding, and `StandardScaler` normalization.
- Model comparison: Logistic Regression, KNN, Naive Bayes, Decision Tree, and SVM.
- Hyperparameter tuning via 5-fold `GridSearchCV` (Manhattan distance, `n_neighbors=13`, uniform weights).
- **Test Accuracy:** 86.96% | **Test F1 Score:** 0.8824 | **5-Fold CV F1:** 0.8793
- Flask web app with an animated dark UI and live risk probability bar.

## Project Structure
├── app.py
├── Heart_stroke.ipynb
├── heart.csv
├── heart_model.pkl
├── scaler.pkl
├── columns.pkl
├── requirements.txt
└── templates/
    └── index.html

## Run Locally
1. Clone the repository and enter the folder:
   git clone https://github.com/<your-username>/<your-repo-name>.git
   cd <your-repo-name>
2. Install dependencies:
   pip install -r requirements.txt
3. Start the Flask app:
   python app.py
4. Open `http://127.0.0.1:5000` in your browser.