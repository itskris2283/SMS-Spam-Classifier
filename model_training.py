import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import string
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
import joblib
import warnings
warnings.filterwarnings('ignore')

# Load the dataset
df = pd.read_csv('spam.csv', encoding='latin-1')

# Keep only the first two columns and rename them
df = df.iloc[:, 0:2]
df.columns = ['label', 'message']

# Add additional spam examples that might be missing from the dataset
additional_spam = [
    "Get cheap meds online! No prescription needed. Limited time offer!",
    "Buy medications online at discount prices! No doctor visit required.",
    "Discount pharmacy! All pills on sale now. Fast shipping worldwide.",
    "Online pharmacy special offer! 80% off all medications today only.",
    "Viagra, Cialis at lowest prices! Discreet packaging, overnight delivery.",
    "Cheap prescription drugs without prescription! Order now and save!",
    "Best online pharmacy deals! No prescription required for any medication.",
    "Discount meds from Canada! Save up to 90% on your prescriptions.",
    "Buy pills online now! No doctor approval needed. Fast shipping.",
    "Pharmacy clearance sale! All medications must go. Huge discounts!"
]

# Add these examples to the dataframe (using pd.concat instead of append which is deprecated)
additional_df = pd.DataFrame([{'label': 'spam', 'message': msg} for msg in additional_spam])
df = pd.concat([df, additional_df], ignore_index=True)

# Display basic information about the dataset
print(f"Dataset shape: {df.shape}")
print(f"Number of spam messages: {df[df['label'] == 'spam'].shape[0]}")
print(f"Number of ham messages: {df[df['label'] == 'ham'].shape[0]}")

# Text preprocessing function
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

# Apply preprocessing to the messages
df['clean_message'] = df['message'].apply(preprocess_text)

# Create a list of spam-related keywords to improve feature extraction
spam_keywords = [
    'cheap', 'discount', 'free', 'offer', 'limited', 'buy', 'price', 'sale', 
    'cash', 'credit', 'guarantee', 'refund', 'earn', 'money', 'winner', 'won', 
    'prize', 'claim', 'call', 'text', 'click', 'link', 'subscription', 'subscribe',
    'pharmacy', 'meds', 'medication', 'prescription', 'drug', 'pill', 'viagra', 'cialis',
    'online', 'order', 'shipping', 'delivery', 'discount', 'save', 'deal', 'clearance'
]

# Function to add keyword features
def add_keyword_features(text):
    text_lower = text.lower()
    return ' '.join([kw for kw in spam_keywords if kw in text_lower])

# Add keyword features to the messages
df['keyword_features'] = df['message'].apply(add_keyword_features)

# Combine original cleaned message with keyword features
df['enhanced_message'] = df['clean_message'] + ' ' + df['keyword_features']

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    df['enhanced_message'], 
    df['label'], 
    test_size=0.2, 
    random_state=42,
    stratify=df['label']  # Ensure balanced classes in train and test sets
)

# Create a TF-IDF vectorizer with improved parameters
tfidf_vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 3),  # Include bigrams and trigrams
    min_df=2,            # Minimum document frequency
    max_df=0.9,          # Maximum document frequency
    sublinear_tf=True    # Apply sublinear tf scaling
)

# Define the models to try
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, C=10.0, class_weight='balanced', random_state=42),
    'SVM': SVC(probability=True, C=10.0, gamma='scale', class_weight='balanced', random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=20, class_weight='balanced', random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=200, max_depth=5, learning_rate=0.1, random_state=42)
}

# Train and evaluate each model
results = {}
for name, model in models.items():
    print(f"\nTraining {name}...")
    
    # Create a pipeline with TF-IDF vectorizer and the model
    pipeline = Pipeline([
        ('tfidf', tfidf_vectorizer),
        ('classifier', model)
    ])
    
    # Train the model
    pipeline.fit(X_train, y_train)
    
    # Make predictions
    y_pred = pipeline.predict(X_test)
    
    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    results[name] = accuracy
    
    # Print results
    print(f"{name} Accuracy: {accuracy:.4f}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    
    # Plot confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['ham', 'spam'], yticklabels=['ham', 'spam'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(f'Confusion Matrix - {name}')
    plt.savefig(f'confusion_matrix_{name.replace(" ", "_").lower()}.png')

# Print the results summary
print("\nModel Accuracy Summary:")
for name, accuracy in sorted(results.items(), key=lambda x: x[1], reverse=True):
    print(f"{name}: {accuracy:.4f}")

# Create an ensemble model with the best performing models
best_models = sorted(results.items(), key=lambda x: x[1], reverse=True)[:3]
print(f"\nCreating ensemble with the top 3 models: {[model[0] for model in best_models]}")

# Create the voting classifier
ensemble_models = []
for name, _ in best_models:
    ensemble_models.append((name.replace(" ", "_").lower(), models[name]))

voting_classifier = VotingClassifier(
    estimators=ensemble_models,
    voting='soft'
)

# Create a pipeline with the voting classifier
ensemble_pipeline = Pipeline([
    ('tfidf', tfidf_vectorizer),
    ('classifier', voting_classifier)
])

# Train the ensemble model
ensemble_pipeline.fit(X_train, y_train)

# Make predictions with the ensemble model
y_pred_ensemble = ensemble_pipeline.predict(X_test)

# Calculate accuracy for the ensemble model
ensemble_accuracy = accuracy_score(y_test, y_pred_ensemble)
print(f"Ensemble Model Accuracy: {ensemble_accuracy:.4f}")
print("Classification Report:")
print(classification_report(y_test, y_pred_ensemble))

# Plot confusion matrix for the ensemble model
cm_ensemble = confusion_matrix(y_test, y_pred_ensemble)
plt.figure(figsize=(8, 6))
sns.heatmap(cm_ensemble, annot=True, fmt='d', cmap='Blues', xticklabels=['ham', 'spam'], yticklabels=['ham', 'spam'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix - Ensemble Model')
plt.savefig('confusion_matrix_ensemble.png')

# Compare the ensemble model with the best individual model
best_model_name = best_models[0][0]
best_model_accuracy = best_models[0][1]

print(f"\nBest Individual Model: {best_model_name} (Accuracy: {best_model_accuracy:.4f})")
print(f"Ensemble Model Accuracy: {ensemble_accuracy:.4f}")

# Choose the final model (either the ensemble or the best individual model)
if ensemble_accuracy > best_model_accuracy:
    print("\nEnsemble model performs better. Saving the ensemble model.")
    final_model = ensemble_pipeline
    model_filename = 'spam_detection_ensemble_model.pkl'
else:
    print(f"\n{best_model_name} performs better. Saving this model.")
    best_pipeline = Pipeline([
        ('tfidf', tfidf_vectorizer),
        ('classifier', models[best_model_name])
    ])
    best_pipeline.fit(X_train, y_train)
    final_model = best_pipeline
    model_filename = f'spam_detection_{best_model_name.replace(" ", "_").lower()}_model.pkl'

# Test the model on the specific example
test_message = "Get cheap meds online! No prescription needed. Limited time offer!"
test_prediction = final_model.predict([test_message])[0]
test_probability = final_model.predict_proba([test_message])[0]
print(f"\nTest message: {test_message}")
print(f"Prediction: {test_prediction}")
print(f"Probability: {test_probability}")

# Save the final model
joblib.dump(final_model, model_filename)
print(f"Model saved as {model_filename}")