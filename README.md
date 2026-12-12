# 🛡️ Hinglish Hate Speech Detection

A Machine Learning classification project that detects hate speech in **Hinglish** (Hindi-English code-mixed) text using custom text normalization, feature engineering, TF-IDF vectorization, and Logistic Regression.

---

## ✨ Key Features

* **Masked Abuse Normalization:** Expands censored/obfuscated profanity (e.g., `f**`, `c**tiya`) into standard tokens prior to vectorization.
* **Text Preprocessing:** Cleans URLs, `@mentions`, `#hashtags`, punctuation, and repeated characters.
* **Custom Feature Engineering:** Combines **Word N-grams (1–2)** and **Character N-grams (2–5)** with custom **Abuse Score** and **Positive Word Score** features.
* **Class Imbalance Handling:** Uses `class_weight='balanced'` in `LogisticRegression` along with regularization tuning to prevent overfitting.
* **Visual Evaluation:** Generates a Confusion Matrix and Actual vs. Predicted distribution plots.

---

## 📊 Model Performance

Evaluated on a 20% test split (**957 samples**):

* **Accuracy:** ~80.4%
* **F1 Score:** ~0.59
* **Overfitting Check (Regularized Model):** Training Accuracy (`0.63`) vs. Testing Accuracy (`0.62`) — minimal variance (`0.01`).

---

## 🛠️ Technologies Used

* **Python 3**
* **Pandas & NumPy** – Data manipulation and filtering
* **Scikit-learn** – `TfidfVectorizer`, `LogisticRegression`, and evaluation metrics
* **SciPy** – Sparse matrix stacking (`hstack`, `csr_matrix`)
* **Matplotlib** – Confusion matrix and bar chart visualizations

---

## 📦 Installation & Usage

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd hinglish-hate-speech-detection
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the notebook:**
   Open `hate_speech_detection.ipynb` in **Jupyter Notebook**, **VS Code**, or **Google Colab** and run all cells.
