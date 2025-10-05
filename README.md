# SMS Spam Detection System

This project implements an SMS spam detection system using machine learning. It analyzes text messages and classifies them as either spam or ham (legitimate messages).

## Features

- Data preprocessing and exploratory data analysis
- Training and evaluation of multiple machine learning models
- Ensemble model creation for improved accuracy
- Interactive Streamlit web application for real-time spam detection
- Visualization of prediction probabilities and model performance

## Project Structure

- `spam.csv`: The dataset containing SMS messages labeled as spam or ham
- `model_training.py`: Script for preprocessing data, training models, and saving the best model
- `app.py`: Streamlit application for the user interface
- `requirements.txt`: List of required Python packages
- `*.pkl`: Saved model file (generated after running model_training.py)
- `confusion_matrix_*.png`: Confusion matrix visualizations for model evaluation

## Installation

1. Clone this repository or download the files
2. Install the required packages:

```bash
pip install -r requirements.txt
```

## Usage

### Step 1: Train the Model

Run the model training script to preprocess the data, train multiple models, and save the best performing model:

```bash
python model_training.py
```

This will generate a `.pkl` file containing the trained model and confusion matrix images for visualization.

### Step 2: Launch the Streamlit App

Start the Streamlit application to interact with the trained model:

```bash
streamlit run app.py
```

The application will open in your default web browser, allowing you to:
- Enter SMS messages for spam detection
- View prediction results with confidence scores
- Explore example spam and ham messages
- See model and dataset statistics

## Model Details

The system evaluates several machine learning models:
- Logistic Regression
- Support Vector Machine (SVM)
- Random Forest
- Gradient Boosting

An ensemble model is also created by combining the top-performing models. The final model saved is either the best individual model or the ensemble model, depending on which achieves higher accuracy.

## Data Preprocessing

Text preprocessing steps include:
- Converting to lowercase
- Removing punctuation
- Removing numbers
- Removing extra whitespace

Feature extraction is performed using TF-IDF vectorization.

## License

This project is available for personal and educational use.

## Acknowledgements

The SMS Spam Collection dataset is a public dataset available from the UCI Machine Learning Repository.