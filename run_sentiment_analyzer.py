#!/usr/bin/env python3
"""
Amazon Review Sentiment Analyzer - Training and Interactive Mode
This script trains the model and starts the interactive sentiment analysis.
"""

import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import nltk
import spacy
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import warnings
import pickle
warnings.filterwarnings('ignore')

def setup_resources():
    """Setup NLTK and spaCy resources."""
    print("🔧 Setting up NLTK and spaCy resources...")
    
    # Download required NLTK resources
    try:
        nltk.download('stopwords', quiet=True)
        nltk.download('punkt', quiet=True)
        nltk.download('punkt_tab', quiet=True)
        print("✅ NLTK resources downloaded successfully")
    except Exception as e:
        print(f"⚠️ NLTK download warning: {e}")

    # Download and load spaCy model
    try:
        spacy.cli.download("en_core_web_sm", quiet=True)
        nlp = spacy.load("en_core_web_sm")
        print("✅ spaCy model loaded successfully")
    except Exception as e:
        print(f"⚠️ spaCy warning: {e}")
        nlp = None

    # Get English stop words
    stop_words = set(stopwords.words('english'))
    print(f"✅ Stop words loaded: {len(stop_words)} words")
    
    return nlp, stop_words

def preprocess_text(text, nlp, stop_words):
    """Clean and preprocess a single text string."""
    if pd.isna(text) or text == '':
        return ''
    
    # Convert to string and remove HTML tags
    text = str(text)
    text = re.sub(r'<.*?>', '', text)
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove punctuation and numbers
    text = re.sub(r'[^a-z\s]', '', text)
    
    # Tokenize
    tokens = word_tokenize(text)
    
    # Remove stop words
    tokens = [word for word in tokens if word not in stop_words and len(word) > 2]
    
    # Lemmatization using spaCy
    if nlp:
        text = ' '.join(tokens)
        doc = nlp(text)
        lemmatized_tokens = [token.lemma_ for token in doc if not token.is_stop and len(token.lemma_) > 2]
        return ' '.join(lemmatized_tokens)
    else:
        return ' '.join(tokens)

def load_and_preprocess_data(nlp, stop_words):
    """Load and preprocess the dataset."""
    print("📁 Loading Amazon review dataset...")
    # Try to load the full dataset, fallback to sample if not available
    try:
        df = pd.read_csv('train.csv')
        print("✅ Loaded full dataset")
    except FileNotFoundError:
        print("⚠️ Full dataset not found, using sample dataset")
        df = pd.read_csv('sample_dataset.csv')
    
    print(f"📊 Dataset shape: {df.shape}")
    print(f"📋 Columns: {list(df.columns)}")
    
    # Rename columns for clarity
    if len(df.columns) >= 3:
        df.columns = ['rating', 'title', 'review']
        print("✅ Columns renamed to: rating, title, review")
    
    # Create sentiment labels based on rating
    def create_sentiment(rating):
        if rating <= 2:
            return 'negative'
        elif rating >= 4:
            return 'positive'
        else:
            return 'neutral'

    df['sentiment'] = df['rating'].apply(create_sentiment)
    
    # Remove neutral reviews for binary classification
    df_clean = df[df['sentiment'] != 'neutral'].copy()
    
    print(f"📊 Original dataset: {len(df):,} reviews")
    print(f"📊 After removing neutral: {len(df_clean):,} reviews")
    print(f"\n📈 Sentiment distribution:")
    print(df_clean['sentiment'].value_counts())
    
    # Sample data for faster processing
    sample_size = 10000  # Use 10K samples for training
    if len(df_clean) > sample_size:
        df_sample = df_clean.sample(n=sample_size, random_state=42)
        print(f"\n📊 Using {sample_size:,} samples for training")
    else:
        df_sample = df_clean.copy()
        print(f"\n📊 Using all {len(df_sample):,} samples for training")
    
    print(f"\n📈 Sample sentiment distribution:")
    print(df_sample['sentiment'].value_counts())
    
    # Preprocess text
    print("\n🧹 Preprocessing text data...")
    df_sample['cleaned_review'] = df_sample['review'].apply(lambda x: preprocess_text(x, nlp, stop_words))
    print("✅ Text preprocessing completed!")
    
    # Map sentiment labels to numeric values
    df_sample['sentiment_numeric'] = df_sample['sentiment'].map({'positive': 1, 'negative': 0})
    
    # Remove any rows with missing cleaned reviews
    df_sample = df_sample.dropna(subset=['cleaned_review'])
    df_sample = df_sample[df_sample['cleaned_review'] != '']
    
    print(f"📊 Final dataset size: {len(df_sample):,} reviews")
    
    # Define features and target
    X = df_sample['cleaned_review']
    y = df_sample['sentiment_numeric']
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\n📊 Training set size: {len(X_train):,}")
    print(f"📊 Testing set size: {len(X_test):,}")
    
    return X_train, X_test, y_train, y_test

def train_model(X_train, y_train):
    """Train the TF-IDF vectorizer and Logistic Regression model."""
    print("\n🔤 Fitting TF-IDF vectorizer...")
    tfidf = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95
    )
    
    X_train_tfidf = tfidf.fit_transform(X_train)
    print(f"✅ TF-IDF matrix shape: {X_train_tfidf.shape}")
    print(f"📊 Vocabulary size: {len(tfidf.vocabulary_):,} unique terms")
    
    print("\n🤖 Training Logistic Regression model...")
    model = LogisticRegression(
        solver='liblinear',
        random_state=42,
        max_iter=1000
    )
    
    model.fit(X_train_tfidf, y_train)
    print("✅ Model training completed!")
    
    return model, tfidf

def evaluate_model(model, tfidf, X_test, y_test):
    """Evaluate the trained model."""
    print("\n📊 Evaluating model...")
    X_test_tfidf = tfidf.transform(X_test)
    y_pred = model.predict(X_test_tfidf)
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"🎯 Model Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    print("\n📋 Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Negative', 'Positive']))
    
    return accuracy

def predict_sentiment(review_text, model, tfidf, nlp, stop_words):
    """Predict sentiment for a given review text."""
    # Preprocess the text
    cleaned_text = preprocess_text(review_text, nlp, stop_words)
    
    # Vectorize the text
    vectorized_text = tfidf.transform([cleaned_text])
    
    # Make prediction
    prediction = model.predict(vectorized_text)[0]
    probability = model.predict_proba(vectorized_text)[0]
    
    sentiment = 'Positive' if prediction == 1 else 'Negative'
    confidence = max(probability)
    
    return sentiment, confidence, probability

def interactive_analysis(model, tfidf, nlp, stop_words, accuracy):
    """Interactive sentiment analysis loop."""
    print("\n" + "="*60)
    print("🔄 INTERACTIVE SENTIMENT ANALYSIS")
    print("="*60)
    print("🎯 Enter Amazon reviews to analyze their sentiment.")
    print("📋 Available commands:")
    print("   • Type 'quit', 'exit', or 'q' to stop")
    print("   • Type 'sample' to see sample reviews")
    print("   • Type 'help' for more information")
    print("   • Type 'stats' to see model statistics")
    print("-" * 60)
    
    # Sample reviews for testing
    sample_reviews = [
        "This product is absolutely amazing! Great quality and fast shipping. Highly recommend!",
        "Terrible product. Broke after just one week. Waste of money. Very disappointed.",
        "The item arrived quickly and was exactly as described. Good value for money.",
        "Poor quality materials. Not worth the price. Would not buy again.",
        "Excellent customer service and the product works perfectly. Very satisfied with my purchase."
    ]
    
    # Counter for analysis statistics
    analysis_count = 0
    positive_count = 0
    negative_count = 0
    
    while True:
        try:
            review = input(f"\n📝 Enter your Amazon review (Analysis #{analysis_count + 1}): ").strip()
            
            # Handle exit commands
            if review.lower() in ['quit', 'exit', 'q']:
                print(f"\n📊 Analysis Summary:")
                print(f"   Total reviews analyzed: {analysis_count}")
                if analysis_count > 0:
                    print(f"   Positive predictions: {positive_count} ({positive_count/analysis_count*100:.1f}%)")
                    print(f"   Negative predictions: {negative_count} ({negative_count/analysis_count*100:.1f}%)")
                print("\n👋 Thank you for using Amazon Review Sentiment Analyzer!")
                break
            
            # Handle help command
            if review.lower() == 'help':
                print("\n📖 HELP - Available Commands:")
                print("   • Enter any text to analyze sentiment")
                print("   • 'sample' - Show sample reviews to try")
                print("   • 'stats' - Show model performance statistics")
                print("   • 'quit' - Exit the analysis")
                print("   • 'help' - Show this help message")
                continue
            
            # Handle sample command
            if review.lower() == 'sample':
                print("\n📋 Sample reviews to try:")
                for i, sample in enumerate(sample_reviews, 1):
                    print(f"   {i}. {sample}")
                continue
            
            # Handle stats command
            if review.lower() == 'stats':
                print(f"\n📊 Model Performance Statistics:")
                print(f"   🎯 Model Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
                print(f"   📊 Vocabulary size: {len(tfidf.vocabulary_):,}")
                print(f"   🔄 Reviews analyzed in this session: {analysis_count}")
                continue
            
            # Handle empty input
            if not review:
                print("❌ Please enter a review or type 'help' for commands.")
                continue
            
            # Make prediction
            print("🤖 Analyzing sentiment...")
            sentiment, confidence, probability = predict_sentiment(review, model, tfidf, nlp, stop_words)
            emoji = "😊" if sentiment == "Positive" else "😞"
            
            # Update counters
            analysis_count += 1
            if sentiment == "Positive":
                positive_count += 1
            else:
                negative_count += 1
            
            # Display results with enhanced formatting
            print(f"\n{'='*50}")
            print(f"🎯 SENTIMENT ANALYSIS RESULT")
            print(f"{'='*50}")
            print(f"📝 Review: {review[:100]}{'...' if len(review) > 100 else ''}")
            print(f"{emoji} Sentiment: {sentiment}")
            print(f"🎯 Confidence: {confidence:.2%}")
            print(f"📊 Detailed Probabilities:")
            print(f"   • Negative: {probability[0]:.2%}")
            print(f"   • Positive: {probability[1]:.2%}")
            print(f"📈 Session Stats: {positive_count} positive, {negative_count} negative")
            print(f"{'='*50}")
            
        except KeyboardInterrupt:
            print(f"\n\n📊 Final Analysis Summary:")
            print(f"   Total reviews analyzed: {analysis_count}")
            if analysis_count > 0:
                print(f"   Positive predictions: {positive_count} ({positive_count/analysis_count*100:.1f}%)")
                print(f"   Negative predictions: {negative_count} ({negative_count/analysis_count*100:.1f}%)")
            print("\n👋 Thank you for using Amazon Review Sentiment Analyzer!")
            break
        except Exception as e:
            print(f"\n❌ Error analyzing review: {e}")
            print("Please try again with a different review.")

def main():
    """Main function to run the sentiment analyzer."""
    print("🛒 AMAZON REVIEW SENTIMENT ANALYZER")
    print("="*60)
    print("Training model and starting interactive analysis...")
    print("="*60)
    
    # Setup resources
    nlp, stop_words = setup_resources()
    
    # Load and preprocess data
    X_train, X_test, y_train, y_test = load_and_preprocess_data(nlp, stop_words)
    
    # Train model
    model, tfidf = train_model(X_train, y_train)
    
    # Evaluate model
    accuracy = evaluate_model(model, tfidf, X_test, y_test)
    
    # Save model
    print("\n💾 Saving model...")
    with open('amazon_sentiment_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    with open('amazon_tfidf_vectorizer.pkl', 'wb') as f:
        pickle.dump(tfidf, f)
    print("✅ Model saved successfully!")
    
    # Start interactive analysis
    interactive_analysis(model, tfidf, nlp, stop_words, accuracy)

if __name__ == "__main__":
    main()
