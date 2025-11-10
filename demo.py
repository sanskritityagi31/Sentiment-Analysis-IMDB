# demo.py — run from terminal inside venv
from tensorflow.keras.models import load_model
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences

print("Loading model (this may take a moment)...")
model = load_model("imdb_sentiment_lstm.h5")
print("Model loaded.")

print("Downloading/reading imdb word index (if needed)...")
word_index = imdb.get_word_index()
print("word_index length:", len(word_index))

VOCAB_SIZE = 10000
MAX_LEN = 200

def encode_review(text):
    words = text.lower().split()
    encoded = []
    for w in words:
        if w in word_index and word_index[w] < VOCAB_SIZE:
            encoded.append(word_index[w])
        else:
            encoded.append(2)
    return encoded

sample = input("Enter a short movie review: ")
enc = encode_review(sample)
pad = pad_sequences([enc], maxlen=MAX_LEN, padding='post', truncating='post')
pred = model.predict(pad)[0][0]
label = "Positive" if pred > 0.5 else "Negative"
print(f"Prediction: {label}  (confidence {pred*100:.2f}%)")
