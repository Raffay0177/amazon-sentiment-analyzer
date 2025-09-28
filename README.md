# Amazon Review Sentiment Analyzer

A powerful application for analyzing sentiment of Amazon product reviews using machine learning and natural language processing. Available as both a Python script and Jupyter notebook for maximum flexibility.

## 🚀 Features

- **Interactive Analysis**: Real-time sentiment prediction with while loop interface
- **Dual Format**: Both Python script and Jupyter notebook available
- **Confidence Scoring**: See how confident the model is in its predictions
- **Large Dataset Support**: Train on 3.6M+ Amazon reviews
- **Sample Testing**: Test the model with pre-written sample reviews
- **Model Persistence**: Save and load trained models
- **Visualization**: Confusion matrix and performance metrics

## 📋 Requirements

- Python 3.7+
- Required packages (see requirements.txt)

## 🛠️ Installation

1. **Clone or download this repository**
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Download NLTK and spaCy resources:**
   ```python
   import nltk
   nltk.download('stopwords')
   nltk.download('punkt')
   
   import spacy
   spacy.cli.download("en_core_web_sm")
   ```

## 🎯 Usage

### Option 1: Python Script (Recommended)
```bash
python run_sentiment_analyzer.py
```

### Option 2: Jupyter Notebook
```bash
jupyter notebook amazon_sentiment_analyzer.ipynb
```

### Main Menu Options

1. **🎯 Train model with your dataset**
   - Provide a CSV file with 'review' and 'sentiment' columns
   - Sentiment values should be 'positive' or 'negative'
   - Optionally specify sample size for faster training

2. **🔄 Load pre-trained model**
   - Load a previously trained model from disk
   - Default model file: `amazon_sentiment_model.pkl`

3. **🚀 Start analyzing reviews (Interactive Mode)**
   - Enter Amazon reviews one by one for sentiment analysis
   - Type 'quit' or 'exit' to stop
   - Type 'confidence' for detailed confidence scores

4. **📊 Test with sample reviews**
   - Test the model with pre-written sample reviews
   - Useful for verifying model performance

5. **❓ Help & Information**
   - View detailed help and usage information

## 📊 Dataset Format

Your CSV dataset should have the following structure:

```csv
review,sentiment
"This product is amazing! Great quality and fast shipping.",positive
"Terrible product. Broke after one week. Waste of money.",negative
"Good product overall, though it could be better.",positive
```

## 🔧 Technical Details

### Architecture
- **DataProcessor**: Handles text preprocessing, tokenization, and TF-IDF vectorization
- **ModelTrainer**: Manages model training, evaluation, and persistence
- **SentimentPredictor**: Provides prediction interface and interactive mode

### Text Preprocessing
1. HTML tag removal
2. Lowercase conversion
3. Punctuation and number removal
4. Tokenization
5. Stop word removal
6. Lemmatization using spaCy

### Machine Learning Pipeline
- **Algorithm**: Logistic Regression
- **Vectorization**: TF-IDF with 5000 most common features
- **Evaluation**: Accuracy, classification report, confusion matrix
- **Visualization**: Confusion matrix heatmap

## 📁 Project Structure

```
amazon-review-sentiment-analyzer/
├── run_sentiment_analyzer.py      # Main Python script (ready to run)
├── amazon_sentiment_analyzer.ipynb # Jupyter notebook version
├── requirements.txt                # Python dependencies
├── README.md                      # This file
├── sample_dataset.csv             # Sample dataset (10 reviews)
└── train.csv                      # Full dataset (3.6M+ reviews) - not included in repo
```

## 🎮 Interactive Commands

### During Interactive Mode:
- **Normal input**: Enter any Amazon review text
- **'quit' or 'exit'**: Stop the program
- **'confidence'**: Switch to confidence mode for detailed scores
- **'normal'**: Return to normal mode from confidence mode

### Confidence Mode Features:
- Shows prediction confidence percentage
- Displays probability scores for both positive and negative
- Helps assess prediction reliability

## 📈 Model Performance

The model provides:
- **Accuracy score**: Overall prediction accuracy
- **Classification report**: Precision, recall, F1-score for each class
- **Confusion matrix**: Visual representation of predictions vs actual labels
- **Confidence scores**: Individual prediction confidence levels

## 🔍 Example Usage

### Python Script:
```bash
$ python run_sentiment_analyzer.py

🛒 AMAZON REVIEW SENTIMENT ANALYZER
================================================================================
Training model and starting interactive analysis...
================================================================================

📁 Loading Amazon review dataset...
📊 Dataset shape: (3599999, 3)
📊 Using 10,000 samples for training
🤖 Training Logistic Regression model...
✅ Model training completed!

🔄 INTERACTIVE SENTIMENT ANALYSIS
================================================================================
🎯 Enter Amazon reviews to analyze their sentiment.
📋 Available commands:
   • Type 'quit', 'exit', or 'q' to stop
   • Type 'sample' to see sample reviews
   • Type 'help' for more information
   • Type 'stats' to see model statistics
----------------------------------------------------------------

📝 Enter your Amazon review (Analysis #1): This product is absolutely amazing!

🤖 Analyzing sentiment...

==================================================
🎯 SENTIMENT ANALYSIS RESULT
==================================================
📝 Review: This product is absolutely amazing!
😊 Sentiment: Positive
🎯 Confidence: 89.45%
📊 Detailed Probabilities:
   • Negative: 10.55%
   • Positive: 89.45%
📈 Session Stats: 1 positive, 0 negative
==================================================
```

### Jupyter Notebook:
- Open `amazon_sentiment_analyzer.ipynb` in Jupyter
- Run all cells to train the model
- Use the interactive while loop for sentiment analysis

## 🤝 Contributing

Feel free to submit issues, feature requests, or pull requests to improve this application.

## 📄 License

This project is open source and available under the MIT License.

---

**Happy analyzing! 🛒📊**
