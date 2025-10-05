import streamlit as st
import joblib
import pandas as pd
import re
import string
import os
import matplotlib.pyplot as plt
import seaborn as sns

# Set page configuration
st.set_page_config(
    page_title="SMS Spam Detector",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #424242;
        margin-bottom: 1rem;
    }
    .result-spam {
        font-size: 1.8rem;
        color: #D32F2F;
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #FFEBEE;
        text-align: center;
        margin: 1rem 0;
    }
    .result-ham {
        font-size: 1.8rem;
        color: #388E3C;
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #E8F5E9;
        text-align: center;
        margin: 1rem 0;
    }
    .probability-bar {
        margin: 1rem 0;
    }
    .footer {
        text-align: center;
        color: #757575;
        font-size: 0.8rem;
        margin-top: 2rem;
    }
</style>
""", unsafe_allow_html=True)

# Function to preprocess text (same as in model_training.py)
def preprocess_text(text):
    # Convert to lowercase
    text = text.lower()
    
    # Remove punctuation
    text = ''.join([char for char in text if char not in string.punctuation])
    
    # Remove numbers
    text = re.sub(r'\d+', '', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

# Load the trained model
@st.cache_resource
def load_model():
    # Find the model file
    model_files = [f for f in os.listdir() if f.endswith('.pkl')]
    if not model_files:
        st.error("No model file found. Please run model_training.py first.")
        return None
    
    # Load the first model file found
    model_file = model_files[0]
    model = joblib.load(model_file)
    return model, model_file

# Function to make predictions
def predict_spam(model, text):
    # Preprocess the text
    processed_text = preprocess_text(text)
    
    # Make prediction
    prediction = model.predict([processed_text])[0]
    probability = model.predict_proba([processed_text])[0]
    
    # Return prediction and probability
    if prediction == 'spam':
        return 'spam', probability[1]  # Probability of spam
    else:
        return 'ham', probability[0]  # Probability of ham

# Function to display example messages
def display_examples():
    examples = {
        "Example Spam Messages": [
            "URGENT! You have won a 1 week FREE membership in our £100,000 Prize Jackpot! Txt the word: CLAIM to No: 81010",
            "Congratulations! You've been selected for a free iPhone 12. Click here to claim your prize now!",
            "Free entry in 2 a weekly comp to win FA Cup final tkts 21st May 2005. Text FA to 87121 to receive entry question."
        ],
        "Example Ham Messages": [
            "Hey, what time are we meeting for dinner tonight?",
            "I'll be home in about 20 minutes. Do you need me to pick up anything?",
            "The meeting has been rescheduled to tomorrow at 10am. See you there."
        ]
    }
    
    return examples

# Function to display model information
def display_model_info(model_file):
    st.sidebar.markdown("### Model Information")
    st.sidebar.info(f"Loaded model: {model_file}")
    
    # Display dataset statistics if available
    try:
        df = pd.read_csv('spam.csv', encoding='latin-1')
        df = df.iloc[:, 0:2]
        df.columns = ['label', 'message']
        
        st.sidebar.markdown("### Dataset Statistics")
        st.sidebar.info(f"Total messages: {df.shape[0]}\n"
                       f"Spam messages: {df[df['label'] == 'spam'].shape[0]}\n"
                       f"Ham messages: {df[df['label'] == 'ham'].shape[0]}")
        
        # Create and display a pie chart of the class distribution
        fig, ax = plt.subplots(figsize=(4, 4))
        df['label'].value_counts().plot.pie(autopct='%1.1f%%', ax=ax, colors=['#4CAF50', '#F44336'])
        plt.title('Distribution of Ham vs Spam')
        st.sidebar.pyplot(fig)
    except Exception as e:
        st.sidebar.warning(f"Could not load dataset statistics: {e}")

# Main function
def main():
    # Load the model
    model_data = load_model()
    if model_data is None:
        return
    
    model, model_file = model_data
    
    # Display header
    st.markdown("<h1 class='main-header'>📱 SMS Spam Detector</h1>", unsafe_allow_html=True)
    st.markdown("<p class='sub-header'>Enter an SMS message to check if it's spam or not</p>", unsafe_allow_html=True)
    
    # Create tabs
    tab1, tab2 = st.tabs(["Spam Detector", "Example Messages"])
    
    with tab1:
        # Text input for the SMS message
        sms_input = st.text_area("Enter SMS message:", height=100)
        
        # Button to make prediction
        if st.button("Check Message"):
            if sms_input.strip() == "":
                st.warning("Please enter a message to check.")
            else:
                # Make prediction
                prediction, probability = predict_spam(model, sms_input)
                
                # Display result
                if prediction == 'spam':
                    st.markdown(f"<div class='result-spam'>This message is likely SPAM (Confidence: {probability:.2%})</div>", unsafe_allow_html=True)
                else:
                    st.markdown(f"<div class='result-ham'>This message is likely HAM (Confidence: {probability:.2%})</div>", unsafe_allow_html=True)
                
                # Display probability bar
                st.markdown("<p class='probability-bar'>Probability Distribution:</p>", unsafe_allow_html=True)
                prob_df = pd.DataFrame({
                    'Category': ['Ham', 'Spam'],
                    'Probability': [1-probability, probability] if prediction == 'spam' else [probability, 1-probability]
                })
                
                fig, ax = plt.subplots(figsize=(10, 2))
                sns.barplot(x='Probability', y='Category', data=prob_df, orient='h', 
                           palette=['#4CAF50', '#F44336'])
                ax.set_xlim(0, 1)
                st.pyplot(fig)
    
    with tab2:
        examples = display_examples()
        
        for category, messages in examples.items():
            st.markdown(f"### {category}")
            for i, message in enumerate(messages):
                with st.expander(f"Example {i+1}"):
                    st.write(message)
                    if st.button(f"Check this example", key=f"{category}_{i}"):
                        prediction, probability = predict_spam(model, message)
                        if prediction == 'spam':
                            st.markdown(f"<div class='result-spam'>This message is likely SPAM (Confidence: {probability:.2%})</div>", unsafe_allow_html=True)
                        else:
                            st.markdown(f"<div class='result-ham'>This message is likely HAM (Confidence: {probability:.2%})</div>", unsafe_allow_html=True)
    
    # Display model information in the sidebar
    display_model_info(model_file)
    
    # Footer
    st.markdown("<div class='footer'>SMS Spam Detection App | Created with Streamlit</div>", unsafe_allow_html=True)

# Run the app
if __name__ == "__main__":
    main()