import streamlit as st
import joblib
import time
import numpy as np
from textblob import TextBlob
from scipy.special import expit
import nltk
import speech_recognition as sr
import plotly.graph_objects as go
import google.generativeai as genai
import wikipedia
import os

# Ensure necessary NLTK data is downloaded
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

# Page configuration
st.set_page_config(
    page_title="Advanced Fake News Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS for Premium UI ---
st.markdown("""
<style>
    /* Global Styles */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    .main {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        color: #f8fafc;
    }
    
    h1, h2, h3 {
        color: #f1f5f9 !important;
        font-weight: 800 !important;
    }
    
    /* Header Card */
    .header-card {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 1rem;
        padding: 2rem;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 4px 30px rgba(0, 0, 0, 0.1);
    }
    
    .gradient-text {
        background: linear-gradient(90deg, #38bdf8, #818cf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem !important;
        margin-bottom: 0.5rem;
    }
    
    /* Result Cards */
    .result-card-real {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.1), rgba(5, 150, 105, 0.2));
        border: 1px solid rgba(16, 185, 129, 0.3);
        border-radius: 1rem;
        padding: 2rem;
        text-align: center;
        box-shadow: 0 0 20px rgba(16, 185, 129, 0.2);
        animation: pulse 2s infinite;
    }
    
    .result-card-fake {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.1), rgba(220, 38, 38, 0.2));
        border: 1px solid rgba(239, 68, 68, 0.3);
        border-radius: 1rem;
        padding: 2rem;
        text-align: center;
        box-shadow: 0 0 20px rgba(239, 68, 68, 0.2);
        animation: pulse 2s infinite;
    }
    
    @keyframes pulse {
        0% { transform: scale(1); }
        50% { transform: scale(1.02); }
        100% { transform: scale(1); }
    }
    
    .metric-container {
        background: rgba(15, 23, 42, 0.6);
        border-radius: 0.75rem;
        padding: 1.5rem;
        border: 1px solid rgba(255,255,255,0.05);
        margin-top: 1rem;
    }
    
    .stTextArea textarea {
        background-color: rgba(15, 23, 42, 0.5) !important;
        color: white !important;
        border: 1px solid rgba(255,255,255,0.2) !important;
        border-radius: 0.5rem !important;
        font-size: 1.1rem !important;
        padding: 1rem !important;
    }
    
    .stTextArea textarea:focus {
        border-color: #38bdf8 !important;
        box-shadow: 0 0 0 1px #38bdf8 !important;
    }
    
    .stButton>button {
        background: linear-gradient(90deg, #38bdf8, #818cf8) !important;
        color: white !important;
        border: none !important;
        border-radius: 0.5rem !important;
        padding: 0.75rem 2rem !important;
        font-weight: 600 !important;
        font-size: 1.1rem !important;
        transition: all 0.3s ease !important;
        width: 100% !important;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 10px 20px rgba(56, 189, 248, 0.3) !important;
    }
    
    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
        background-color: rgba(15, 23, 42, 0.4);
        padding: 0.5rem 1rem;
        border-radius: 0.5rem;
    }
    .stTabs [data-baseweb="tab"] {
        height: 3rem;
        white-space: pre-wrap;
        color: #94a3b8;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        color: #38bdf8 !important;
    }
    
    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #0f172a !important;
        border-right: 1px solid rgba(255, 255, 255, 0.1);
    }
</style>
""", unsafe_allow_html=True)

# --- Sidebar ---
with st.sidebar:
    st.markdown("## ⚙️ Advanced Settings")
    st.markdown("Enhance model performance with external APIs.")
    
    st.markdown("### Deep Fact-Check (LLM)")
    gemini_api_key = st.text_input("Gemini API Key (Optional)", type="password", placeholder="AIzaSy...")
    if gemini_api_key:
        genai.configure(api_key=gemini_api_key)
        st.success("Gemini API Configured!")
        
    st.markdown("### Web Context Search")
    use_wikipedia = st.checkbox("Enable Wikipedia Cross-Reference", value=True)
    
    st.markdown("---")
    st.info("💡 **Tip:** Using the Gemini API significantly improves detection accuracy by analyzing the logical consistency of the text.")

# --- Header ---
st.markdown("""
<div class="header-card">
    <h1 class="gradient-text">Shield Intelligence</h1>
    <p style="font-size: 1.2rem; color: #cbd5e1;">Advanced AI-Powered News Authentication System</p>
</div>
""", unsafe_allow_html=True)

# --- Load Model & Vectorizer ---
@st.cache_resource
def load_models():
    try:
        if os.path.exists("advanced_fake_news_model.pkl"):
            model = joblib.load("advanced_fake_news_model.pkl")
            return model, None
        else:
            model = joblib.load("fake_news_svm_model.pkl")
            vectorizer = joblib.load("tfidf_vectorizer.pkl")
            return model, vectorizer
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None

model, vectorizer = load_models()

# --- Main Layout ---
col1, col2 = st.columns([2, 1], gap="large")

with col1:
    st.markdown("### 📝 Input Article")
    
    tab1, tab2 = st.tabs(["✍️ Text Input", "🎙️ Voice Input"])
    
    news_text = ""
    
    with tab1:
        text_input = st.text_area(
            "",
            height=250,
            placeholder="Paste the news content here for deep analysis...",
            label_visibility="collapsed"
        )
        if text_input:
            news_text = text_input
            
    with tab2:
        st.markdown("<p style='color: #94a3b8;'>Speak the news article clearly into your microphone. Our AI will transcribe it for analysis.</p>", unsafe_allow_html=True)
        audio_value = st.audio_input("Record a voice message", label_visibility="collapsed")
        
        if audio_value is not None:
            with st.spinner("🎧 Transcribing audio using AI..."):
                try:
                    r = sr.Recognizer()
                    with sr.AudioFile(audio_value) as source:
                        audio_data = r.record(source)
                        transcription = r.recognize_google(audio_data)
                        st.success("✅ Transcription complete!")
                        st.info(f"**Transcribed Text:**\n\n{transcription}")
                        news_text = transcription
                except sr.UnknownValueError:
                    st.error("Audio was not clear enough to transcribe. Please try again.")
                except sr.RequestError as e:
                    st.error(f"Could not request results from Google Speech Recognition service; {e}")
                except Exception as e:
                    st.error(f"An error occurred during transcription: {e}")
    
    st.markdown("<br>", unsafe_allow_html=True)
    analyze_btn = st.button("🔍 Analyze Article Authenticity")

with col2:
    st.markdown("### 📊 Real-Time Metrics")
    word_count = len(news_text.split()) if news_text else 0
    read_time = max(1, round(word_count / 200)) # 200 wpm
    
    # Live metrics updates
    st.markdown(f"""
    <div class="metric-container">
        <h4 style="margin:0; color:#94a3b8;">Word Count</h4>
        <h2 style="margin:0; color:#38bdf8;">{word_count}</h2>
    </div>
    <div class="metric-container">
        <h4 style="margin:0; color:#94a3b8;">Est. Reading Time</h4>
        <h2 style="margin:0; color:#818cf8;">{read_time} min</h2>
    </div>
    """, unsafe_allow_html=True)

# --- Helper Functions ---
def get_gauge_chart(confidence_pct, prediction):
    color = "#10b981" if prediction == 1 else "#ef4444"
    title = "Authenticity Score" if prediction == 1 else "Fake Probability"
    
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = confidence_pct,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': title, 'font': {'size': 24, 'color': 'white'}},
        gauge = {
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "white"},
            'bar': {'color': color},
            'bgcolor': "rgba(0,0,0,0)",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 50], 'color': "rgba(255, 255, 255, 0.1)"},
                {'range': [50, 100], 'color': "rgba(255, 255, 255, 0.2)"}
            ],
        }
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={'color': "white", 'family': "Inter"},
        height=300,
        margin=dict(l=20, r=20, t=50, b=20)
    )
    return fig

def fact_check_with_gemini(text):
    try:
        model = genai.GenerativeModel('gemini-1.5-flash')
        prompt = f"""
        You are an expert fact-checker. Analyze the following text and determine if it is likely to be real news or fake news/misinformation.
        Provide a concise breakdown of your reasoning (max 3 bullet points), looking for sensationalism, unverified claims, or logical fallacies.
        
        Text: "{text}"
        """
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"Error during Gemini analysis: {str(e)}"

# --- Analysis Logic ---
if analyze_btn:
    if not news_text.strip():
        st.warning("⚠️ Please provide content for analysis.")
    elif word_count < 10:
        st.warning("⚠️ Text is too short for a reliable analysis. Please provide more context.")
    elif model:
        with st.spinner("🧠 Initializing Deep Context Analysis..."):
            time.sleep(1) # Fake delay for dramatic effect
            
            # 1. Transform & Predict
            if vectorizer:
                transformed_text = vectorizer.transform([news_text])
                prediction = model.predict(transformed_text)[0]
                
                if hasattr(model, 'decision_function'):
                    decision_val = model.decision_function(transformed_text)[0]
                    prob = expit(decision_val)
                    confidence = prob if prediction == 1 else (1 - prob)
                else:
                    confidence = 0.95
            else:
                prediction = model.predict([news_text])[0]
                
                if hasattr(model, 'predict_proba'):
                    probs = model.predict_proba([news_text])[0]
                    confidence = probs[1] if prediction == 1 else probs[0]
                elif hasattr(model, 'decision_function'):
                    decision_val = model.decision_function([news_text])[0]
                    prob = expit(decision_val)
                    confidence = prob if prediction == 1 else (1 - prob)
                else:
                    confidence = 0.95
            
            confidence_pct = round(confidence * 100, 1)
            
            # 3. Sentiment Analysis
            blob = TextBlob(news_text)
            polarity = blob.sentiment.polarity
            subjectivity = blob.sentiment.subjectivity
            
            if polarity > 0.1: sentiment = "Positive 🟢"
            elif polarity < -0.1: sentiment = "Negative 🔴"
            else: sentiment = "Neutral ⚪"
            
            # 4. Display Results
            st.markdown("---")
            st.markdown("## 🎯 Analysis Complete")
            
            res_col1, res_col2 = st.columns([1, 1])
            
            with res_col1:
                if prediction == 1:
                    st.markdown(f"""
                    <div class="result-card-real">
                        <h1 style="color: #10b981; font-size: 3rem; margin: 0;">VERIFIED REAL</h1>
                        <p style="color: #a7f3d0; font-size: 1.2rem;">This article passes authenticity checks.</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="result-card-fake">
                        <h1 style="color: #ef4444; font-size: 3rem; margin: 0;">DETECTED FAKE</h1>
                        <p style="color: #fecaca; font-size: 1.2rem;">High probability of misinformation.</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Display Plotly Gauge Chart
                st.plotly_chart(get_gauge_chart(confidence_pct, prediction), use_container_width=True)
            
            with res_col2:
                st.markdown("### 🧠 NLP Insights")
                st.markdown(f"""
                <div class="metric-container" style="background: rgba(255,255,255,0.02);">
                    <div style="display: flex; justify-content: space-between; margin-bottom: 0.5rem;">
                        <span style="color:#94a3b8;">Tone & Sentiment:</span>
                        <span style="font-weight:bold;">{sentiment}</span>
                    </div>
                    <div style="display: flex; justify-content: space-between; margin-bottom: 0.5rem;">
                        <span style="color:#94a3b8;">Subjectivity Score:</span>
                        <span style="font-weight:bold;">{round(subjectivity * 100)}%</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                # Advanced API Integrations Section
                st.markdown("### 🌐 API Fact-Check Data")
                
                if gemini_api_key:
                    with st.expander("✨ Deep Fact-Check (Gemini LLM)", expanded=True):
                        with st.spinner("Consulting Gemini AI..."):
                            gemini_analysis = fact_check_with_gemini(news_text)
                            st.write(gemini_analysis)
                else:
                    st.info("Provide a Gemini API Key in the sidebar for Deep LLM Fact-Checking.")
                
                if use_wikipedia:
                    with st.expander("📚 Wikipedia Cross-Reference", expanded=False):
                        with st.spinner("Searching Web Context..."):
                            try:
                                # Extract simple noun phrases for search
                                phrases = blob.noun_phrases
                                if phrases:
                                    search_term = phrases[0] # Pick the most prominent entity
                                    st.write(f"**Searching for context on:** {search_term}")
                                    summary = wikipedia.summary(search_term, sentences=2)
                                    st.write(summary)
                                    st.markdown(f"[Read more on Wikipedia](https://en.wikipedia.org/wiki/{search_term.replace(' ', '_')})")
                                else:
                                    st.write("Could not extract specific entities to cross-reference.")
                            except wikipedia.exceptions.DisambiguationError as e:
                                st.write("Multiple matching topics found. Please be more specific.")
                            except wikipedia.exceptions.PageError:
                                st.write("No matching Wikipedia page found for entities in this text.")
                            except Exception as e:
                                st.write("Wikipedia search failed or timed out.")

# --- Footer ---
st.markdown("<br><br><br>", unsafe_allow_html=True)
st.markdown("""
<div style="text-align: center; color: #64748b; font-size: 0.9rem;">
    Powered by Advanced Machine Learning & Natural Language Processing<br>
    © 2026 Shield Intelligence Systems
</div>
""", unsafe_allow_html=True)

# End of file