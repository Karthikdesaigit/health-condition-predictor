# Health Condition Predictor

A Streamlit web app that predicts a possible health condition from a short text description of symptoms or experiences. It uses spaCy for text cleaning, a TF-IDF vectorizer for features, and a linear SVM classifier.

> **Disclaimer:** This app is not medical advice and must not be used to diagnose or treat any condition. Always consult a qualified healthcare professional.

## Conditions the model can predict

| Condition | Description |
|---|---|
| **Depression** | A mood disorder causing persistent feelings of sadness and loss of interest. |
| **Diabetes, Type 2** | A chronic condition affecting how your body processes blood sugar (glucose). |
| **High Blood Pressure** | A condition where the force of the blood against the artery walls is too high. |

Describe your symptoms in detail, and the app will predict a possible condition.

## How it works

1. The input text is cleaned with spaCy (lemmatization, removal of stopwords, punctuation, numbers, and symbols).
2. A TF-IDF vectorizer converts the cleaned text into numeric features.
3. A linear SVM model predicts one of the three conditions.

## Project files

| File | Purpose |
|---|---|
| `app.py` | Streamlit app |
| `model.pkl` | Trained SVM model |
| `vectorizer.pkl` | Fitted TF-IDF vectorizer |
| `requirements.txt` | Python dependencies |

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py


App link:[ https://healthconditionpredictor.streamlit.app/](https://healthconditionpredictor.streamlit.app/)
