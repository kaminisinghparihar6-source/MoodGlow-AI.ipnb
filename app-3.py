import streamlit as st
import joblib
import html

st.set_page_config(
    page_title="MoodGlow AI",
    page_icon="✨",
    layout="centered"
)

# Colorful pastel background + animated title light rays
st.markdown("""
<style>
.stApp {
    background:
      radial-gradient(circle at 12% 15%, rgba(255,190,220,.75), transparent 28%),
      radial-gradient(circle at 88% 18%, rgba(160,220,255,.75), transparent 30%),
      radial-gradient(circle at 50% 90%, rgba(205,190,255,.8), transparent 35%),
      linear-gradient(135deg, #fff3f8 0%, #eef8ff 48%, #f5f0ff 100%);
    color: #30264a;
}
.block-container {padding-top: 2rem; max-width: 850px;}
h1, h2, h3, p, label, .stMarkdown {color: #30264a;}
.title-card {
    position: relative;
    overflow: hidden;
    text-align: center;
    padding: 30px 16px;
    border-radius: 26px;
    background: linear-gradient(120deg, rgba(255,255,255,.92), rgba(255,240,250,.9), rgba(235,248,255,.92));
    border: 1px solid rgba(255,255,255,.95);
    box-shadow: 0 12px 35px rgba(115,91,160,.16);
    margin-bottom: 24px;
}
.title-card:before {
    content: "";
    position: absolute;
    top: -80%;
    left: -35%;
    width: 45%;
    height: 260%;
    transform: rotate(28deg);
    background: linear-gradient(90deg, transparent, rgba(255,255,255,.9), transparent);
    animation: lightSweep 3.8s ease-in-out infinite;
}
@keyframes lightSweep {
    0% {left: -55%; opacity: 0;}
    20% {opacity: 1;}
    65% {left: 120%; opacity: .8;}
    100% {left: 120%; opacity: 0;}
}
.brand {
    position: relative;
    z-index: 1;
    font-size: clamp(2.1rem, 6vw, 3.4rem);
    font-weight: 850;
    letter-spacing: 1px;
    background: linear-gradient(90deg, #7c3aed, #ec4899, #0891b2, #7c3aed);
    background-size: 250% auto;
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent !important;
    animation: colorFlow 5s linear infinite, softGlow 2s ease-in-out infinite alternate;
}
@keyframes colorFlow {to {background-position: 250% center;}}
@keyframes softGlow {
    from {filter: drop-shadow(0 0 2px rgba(236,72,153,.18));}
    to {filter: drop-shadow(0 0 12px rgba(124,58,237,.35));}
}
.subtitle {position:relative; z-index:1; color:#665879 !important; font-size:1rem;}
.result-card {
    text-align:center;
    padding:25px 16px;
    border-radius:24px;
    background:rgba(255,255,255,.88);
    border:1px solid rgba(255,255,255,.95);
    box-shadow:0 12px 30px rgba(115,91,160,.15);
    margin-top:18px;
}
.result-emoji {
    font-size:82px;
    animation: emojiFloat 2s ease-in-out infinite, emojiGlow 1.6s ease-in-out infinite alternate;
}
@keyframes emojiFloat {0%,100% {transform:translateY(0);} 50% {transform:translateY(-9px);}}
@keyframes emojiGlow {
    from {filter:drop-shadow(0 0 5px rgba(255,190,80,.25));}
    to {filter:drop-shadow(0 0 22px rgba(236,72,153,.65));}
}
.stButton > button {
    width:100%;
    border:0;
    border-radius:14px;
    padding:.75rem 1rem;
    color:white;
    font-weight:750;
    background:linear-gradient(90deg,#8b5cf6,#ec4899,#0ea5e9);
    box-shadow:0 7px 18px rgba(139,92,246,.22);
}
.stTextArea textarea {
    background:rgba(255,255,255,.95);
    color:#30264a;
    border:1px solid #d9cafa;
    border-radius:14px;
}
div[data-testid="stAlert"] {border-radius:14px;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return joblib.load("MoodGlow.pkl")

st.markdown("""
<div class="title-card">
  <div class="brand">✨ MoodGlow AI ✨</div>
  <p class="subtitle">AI Mood Detection & Glowing Emoji Prediction System</p>
</div>
""", unsafe_allow_html=True)

try:
    model = load_model()
except Exception as error:
    st.error("Model load nahi hua. MoodGlow.pkl ko app.py ke same folder mein rakhein.")
    st.caption(f"Technical detail: {error}")
    st.stop()

emoji_map = {
    "happy": "😊", "happiness": "😊",
    "sad": "😢", "sadness": "😢",
    "anger": "😡", "angry": "😡",
    "love": "❤️", "fear": "😨",
    "surprise": "😮", "surprised": "😮",
    "neutral": "😐"
}

st.subheader("💬 Apna sentence likhiye")
user_text = st.text_area(
    "Aaj aap kaisa feel kar rahe hain?",
    placeholder="Example: I am feeling very happy today...",
    height=130
)

if st.button("✨ Predict My Mood"):
    if not user_text.strip():
        st.warning("Please pehle apna sentence enter karein.")
    else:
        try:
            prediction = str(model.predict([user_text])[0]).strip().lower()
            emoji = emoji_map.get(prediction, "✨")
            mood_label = html.escape(prediction.replace("_", " ").title())
            st.markdown(f"""
            <div class="result-card">
              <div class="result-emoji">{emoji}</div>
              <h2>{mood_label} Mood</h2>
              <p>Your text is predicted as <b>{mood_label}</b>.</p>
            </div>
            """, unsafe_allow_html=True)
        except Exception as error:
            st.error("Prediction nahi ho payi. Check karein ki MoodGlow.pkl mein text preprocessing aur model dono included hain.")
            st.caption(f"Technical detail: {error}")

st.markdown("---")
st.caption("MoodGlow AI | Machine Learning Classification Project")
st.caption("Note: The model predicts emotion expressed in text; it cannot know a person's actual feelings.")
