import json
import random
from flask import Flask, render_template, request, jsonify
import nltk
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import MultinomialNB
import numpy as np

# Ensure required NLTK data 
nltk.download('punkt', quiet=True)
nltk.download('wordnet', quiet=True)

app = Flask(__name__)

# Load intents
INTENTS_FILE = "intents.json"
with open(INTENTS_FILE, 'r', encoding='utf-8') as f:
    intents_data = json.load(f)

# Prepare training data from intents 
corpus = []
labels = []
responses_map = {}

for intent in intents_data['intents']:
    tag = intent['tag']
    responses_map[tag] = intent.get('responses', [])
    for pattern in intent.get('patterns', []):
        corpus.append(pattern)
        labels.append(tag)

# If corpus is empty, add fallback
if not corpus:
    corpus = ["hello"]
    labels = ["greet"]
    responses_map["greet"] = ["Hello!"]

# Vectorize
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(corpus)

# Encode labels
encoder = LabelEncoder()
y = encoder.fit_transform(labels)

# Train model
model = MultinomialNB()
model.fit(X, y)


def chatbot_response(msg):
    msg = msg.strip()
    if msg == "":
        return "Please type a question."

    # Quick rule-based checks (common keywords)
    low = msg.lower()
    if any(x in low for x in ["phone", "call", "contact", "email", "info@"]):
        return responses_map.get("contact_general",
                                 ["Call +91 99528 87895 or email info@elysium.org"])[0]

    # ML prediction
    try:
        vec = vectorizer.transform([msg])
        pred = model.predict(vec)[0]
        tag = encoder.inverse_transform([pred])[0]

        # choose random response for variety
        resp_list = responses_map.get(tag, [])
        if resp_list:
            return random.choice(resp_list)
    except Exception as e:
        print("Prediction error:", e)

    # fallback
    return random.choice(responses_map.get(
        "unknown",
        ["Sorry, I didn't understand that. Please ask about courses, fees or contact info."]
    ))


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/get")
def get_bot_response():
    user_msg = request.args.get('msg', '')
    reply = chatbot_response(user_msg)
    return reply


# optional JSON API
@app.route("/api/chat", methods=["POST"])
def api_chat():
    data = request.get_json(force=True)
    text = data.get("message", "")
    return jsonify({"reply": chatbot_response(text)})


if __name__ == "__main__":
    # set host=0.0.0.0 when deploying to external server
    app.run(debug=True, host="127.0.0.1", port=5000)
