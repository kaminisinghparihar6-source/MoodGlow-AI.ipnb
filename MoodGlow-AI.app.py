from pathlib import Path
import joblib
import streamlit as st

st.set_page_config(page_title="MoodGlow AI", page_icon="✨", layout="centered")

# emotion: (emoji, color, message)
MOODS = {
    "happy":    ("😄", "#ffd23f", "You’re glowing. Enjoy the moment!"),
    "sadness":  ("😢", "#4ea8ff", "It’s okay to feel low. Be gentle with yourself."),
    "anger":    ("😠", "#ff4d5e", "Take one slow breath before you react."),
    "fear":     ("😨", "#a97bff", "One small step at a time."),
    "love":     ("🥰", "#ff5fb7", "That’s a warm feeling. Share it!"),
    "surprise": ("😲", "#2ee6c8", "Something unexpected, huh?"),
}

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;600;800&display=swap');
.stApp{background:#0c0822;color:#f2efff;font-family:'Sora',sans-serif}
.stApp::before{content:"";position:fixed;inset:-20%;pointer-events:none;
 background:radial-gradient(circle at 20% 25%,#ff3fa455,transparent 35%),
 radial-gradient(circle at 80% 30%,#2ee6c844,transparent 35%),
 radial-gradient(circle at 50% 85%,#7b5cff66,transparent 40%);
 animation:drift 14s ease-in-out infinite alternate}
@keyframes drift{to{transform:translate(6%,-5%) rotate(8deg)}}
header[data-testid="stHeader"]{background:transparent}
.title,.sub{text-align:center;background:linear-gradient(90deg,#ff5fb7,#ffd23f,#2ee6c8,#4ea8ff,#ff5fb7);
 background-size:300% 100%;-webkit-background-clip:text;background-clip:text;color:transparent;animation:flow 7s linear infinite}
.title{font-size:clamp(2.4rem,9vw,4rem);font-weight:800;line-height:1.3}
.sub{font-weight:600;margin-bottom:1.2rem}
@keyframes flow{to{background-position:300% 0}}
.stTextArea label p{color:#f2efff;font-weight:600}
.stTextArea textarea{background:#17112f!important;color:#fff!important;caret-color:#fff}
.stTextArea textarea::placeholder{color:#9d94c4}
.stButton button{width:100%;border:0;border-radius:40px;padding:.8rem;color:#12092b;
 background:linear-gradient(90deg,#ff5fb7,#ffd23f,#2ee6c8);box-shadow:0 0 22px #ff5fb766;transition:.25s}
.stButton button p{font-weight:800}
.stButton button:hover{color:#12092b;transform:translateY(-2px);box-shadow:0 0 36px #2ee6c8aa}
.card{text-align:center;border:2px solid var(--c);border-radius:28px;padding:1.5rem;margin:1.2rem 0;
 background:#17112fcc;box-shadow:0 0 40px var(--c);animation:pop .6s ease-out}
.card .e{font-size:5rem;animation:float 2.5s ease-in-out infinite}
.card h2{color:var(--c);text-transform:capitalize;text-shadow:0 0 18px var(--c)}
@keyframes pop{from{opacity:0;transform:scale(.8)}}
@keyframes float{50%{transform:translateY(-10px)}}
.row{display:flex;justify-content:space-between;text-transform:capitalize;margin-top:.7rem}
.bar{height:11px;border-radius:9px;background:#ffffff18}
.bar div{height:100%;border-radius:9px;animation:grow 1s ease-out}
@keyframes grow{from{width:0}}
@media (prefers-reduced-motion:reduce){*,*::before{animation:none!important}}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).with_name("MoodGlow.pkl"))


st.markdown('<div class="title">✨ MoodGlow AI</div>'
            '<div class="sub">Write how you feel and watch your mood light up</div>',
            unsafe_allow_html=True)

try:
    model = load_model()
except Exception as err:
    st.error(f"Model load nahi hua. MoodGlow.pkl ko app.py ke saath rakhein. ({err})")
    st.stop()

text = st.text_area("Your thoughts (in English)", height=130,
                    placeholder="I am so excited about my new job!")

if st.button("Detect my mood"):
    if not text.strip():
        st.warning("Pehle kuch likhiye.")
    elif model.named_steps["tfidf"].transform([text]).nnz == 0:
        st.warning("Model in words ko nahi pehchanta. English mein likhiye.")
    else:
        probs = model.predict_proba([text])[0]
        ranked = sorted(zip(model.classes_, probs), key=lambda x: x[1], reverse=True)
        mood, score = ranked[0]
        emoji, color, message = MOODS[mood]
        st.markdown(f'<div class="card" style="--c:{color}"><div class="e">{emoji}</div>'
                    f'<h2>{mood}</h2><p>{score:.0%} confidence</p><p>{message}</p></div>',
                    unsafe_allow_html=True)
        bars = "".join(
            f'<div class="row"><span>{MOODS[m][0]} {m}</span><span>{p:.1%}</span></div>'
            f'<div class="bar"><div style="width:{p*100:.1f}%;background:{MOODS[m][1]};'
            f'box-shadow:0 0 10px {MOODS[m][1]}"></div></div>' for m, p in ranked)
        st.markdown(bars, unsafe_allow_html=True)
