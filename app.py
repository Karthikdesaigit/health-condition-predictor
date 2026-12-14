%%writefile app.py
import streamlit as st
import joblib
import spacy

# set_page_config must be the first Streamlit command
st.set_page_config(page_title="Health Condition Predictor", layout="centered")

@st.cache_resource
def load_nlp():
    return spacy.load("en_core_web_sm")

@st.cache_resource
def load_artifacts():
    model = joblib.load("model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")
    return model, vectorizer

nlp = load_nlp()
model, vectorizer = load_artifacts()

def preprocess_text(text):
    doc = nlp(text)
    return " ".join(
        t.lemma_.lower() for t in doc
        if not (t.is_stop or t.is_punct or t.like_num
                or t.is_space or t.is_bracket or t.pos_ == "SYM")
    )

condition_dict = {
    0: "Depression",
    1: "Diabetes, Type 2",
    2: "High Blood Pressure",
}


st.markdown(
    """
    <style>
    .title { font-size: 2.2em; color: #0066cc; text-align: center; margin-bottom: 1rem; }
    .sub { color: #555; text-align: center; margin-bottom: 2rem; }
    .footer { font-size: 0.8rem; text-align: center; margin-top: 3rem; color: #999; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown("<div class='title'>🩺 Health Condition Predictor</div>", unsafe_allow_html=True)
st.markdown("<div class='sub'>Describe your symptoms or health issue, and we’ll predict a possible condition.</div>", unsafe_allow_html=True)

user_input = st.text_area("💬 Describe your current symptoms or health issue:", height=150)

if st.button("🔍 Predict Condition"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter a health description.")
    else:
        clean = preprocess_text(user_input)
        prediction = model.predict(vectorizer.transform([clean]))[0]
        condition = condition_dict.get(int(prediction), "Unknown")
        st.success(f"🧠 **Predicted Condition**: `{condition}`")

st.markdown("<div class='footer'>Built with ❤️ using Streamlit and spaCy</div>", unsafe_allow_html=True)
