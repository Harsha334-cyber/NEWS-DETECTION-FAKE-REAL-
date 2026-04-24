import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Ensure NLTK data is downloaded
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

class AdvancedFakeNewsTrainer:
    def __init__(self, data_path, text_column='text', label_column='label'):
        self.data_path = data_path
        self.text_column = text_column
        self.label_column = label_column
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
        self.pipeline = None

    def clean_text(self, text):
        """Advanced NLP text cleaning."""
        if not isinstance(text, str):
            return ""
        
        # Lowercase
        text = text.lower()
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        # Remove special characters and numbers
        text = re.sub(r'\@\w+|\#|\W|\d+', ' ', text)
        
        # Tokenize, remove stopwords, and lemmatize
        tokens = text.split()
        cleaned_tokens = [
            self.lemmatizer.lemmatize(word) 
            for word in tokens 
            if word not in self.stop_words and len(word) > 2
        ]
        
        return " ".join(cleaned_tokens)

    def load_and_preprocess_data(self):
        logging.info(f"Loading data from {self.data_path}...")
        try:
            df = pd.read_csv(self.data_path)
        except Exception as e:
            logging.error(f"Failed to load dataset: {e}")
            return None, None
            
        if self.text_column not in df.columns or self.label_column not in df.columns:
            logging.error(f"Columns {self.text_column} and/or {self.label_column} not found.")
            return None, None

        logging.info("Dropping missing values...")
        df = df.dropna(subset=[self.text_column, self.label_column])

        logging.info("Applying advanced NLP text cleaning (this may take a while)...")
        df['cleaned_text'] = df[self.text_column].apply(self.clean_text)

        X = df['cleaned_text']
        y = df[self.label_column]
        
        return X, y

    def train_and_evaluate(self, X, y):
        logging.info("Splitting data into train and test sets...")
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

        # Define an advanced pipeline
        # Logistic Regression is highly effective and fast for TF-IDF text features
        pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(max_features=10000, ngram_range=(1, 2))),
            ('clf', LogisticRegression(random_state=42, max_iter=1000, n_jobs=-1))
        ])

        # Hyperparameter tuning using GridSearchCV
        parameters = {
            'tfidf__max_df': [0.75, 1.0],
            'clf__C': [0.1, 1, 10],
        }

        logging.info("Starting GridSearchCV for hyperparameter tuning...")
        grid_search = GridSearchCV(pipeline, parameters, cv=3, n_jobs=-1, verbose=1)
        grid_search.fit(X_train, y_train)

        logging.info(f"Best parameters found: {grid_search.best_params_}")
        
        self.pipeline = grid_search.best_estimator_

        # Evaluation
        logging.info("Evaluating the best model...")
        y_pred = self.pipeline.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        logging.info(f"Test Accuracy: {acc * 100:.2f}%")
        
        print("\n--- Classification Report ---")
        print(classification_report(y_test, y_pred))
        
        print("\n--- Confusion Matrix ---")
        print(confusion_matrix(y_test, y_pred))

    def save_model(self, model_filename="advanced_fake_news_model.pkl"):
        if self.pipeline:
            logging.info(f"Saving the advanced pipeline to {model_filename}...")
            joblib.dump(self.pipeline, model_filename)
            logging.info("Model saved successfully. You can now load this single .pkl file in your Streamlit app.")
        else:
            logging.error("No model to save. Please run train_and_evaluate first.")

if __name__ == "__main__":
    print("="*50)
    print("🚀 Advanced Fake News Model Trainer")
    print("="*50)
    print("Please ensure you have a dataset (e.g., 'dataset.csv') with 'text' and 'label' columns.")
    print("Labels should be 1 for REAL and 0 for FAKE.")
    
    # Example usage (Uncomment and modify path to run)
    '''
    dataset_path = "your_dataset.csv" 
    trainer = AdvancedFakeNewsTrainer(dataset_path)
    X, y = trainer.load_and_preprocess_data()
    
    if X is not None and y is not None:
        trainer.train_and_evaluate(X, y)
        trainer.save_model("advanced_fake_news_model.pkl")
    '''
    print("\nScript ready. Edit the bottom of this file to provide your dataset path and run.")
