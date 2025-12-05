from flask import Flask, render_template, request
import pickle

# KHÔNG dùng MODEL_DIR nữa
# Vì file .pkl nằm cùng cấp với app.py

tfidf = pickle.load(open("tfidf.pkl", "rb"))

models = {
    "svm": pickle.load(open("svm.pkl", "rb")),
    "softmax": pickle.load(open("softmax.pkl", "rb")),
    "naive_bayes": pickle.load(open("nb.pkl", "rb"))
}

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None

    if request.method == "POST":
        text = request.form["input_text"]
        model_name = request.form["model"]

        X = tfidf.transform([text])
        model = models[model_name]
        pred = model.predict(X)[0]

        prediction = pred

    return render_template("index.html", prediction=prediction)


if __name__ == "__main__":
    app.run(debug=True)
