# Sentiment Analysis using NLP

A Python-based Sentiment Analysis application that uses Natural Language Processing and machine learning to analyze text and classify sentiments as Positive, Negative, or Neutral.

## Project Overview

This project provides an interactive application for analyzing text sentiments. Users can enter text and receive a predicted sentiment along with a confidence score.

## Features

- Text-based sentiment prediction.
- Positive, Negative, and Neutral classification.
- Confidence score for predictions.
- Interactive Streamlit interface.
- Training, Prediction, and Feedback sections.
- Continual learning functionality.

## Technologies Used

- Python
- Natural Language Processing (NLP)
- Streamlit
- Machine Learning
- Pandas

## Project Structure

- `sentiment_analysis.py` – Main application.
- `check_save.py` – Supporting Python script.
- `test.csv` – Test dataset.
- `trained_sentiment_model/` – Model configuration and tokenizer files.

## Sample Output

**Input Text:**
`tuday is bad dey`

**Predicted Sentiment:** Negative

**Confidence:** 92.95%

## How to Run

1. Clone the repository:

   `git clone https://github.com/krupapatil32/Sentiment-Analysis-NLP.git`

2. Open the project folder.

3. Install the required Python dependencies according to the imports in the application.

4. Run the Streamlit application:

   `streamlit run sentiment_analysis.py`

5. Open the local URL displayed in the terminal.

## GitHub Repository

https://github.com/krupapatil32/Sentiment-Analysis-NLP

## Application Screenshot

![Sentiment Analysis Output](screenshots/prediction-output.png)