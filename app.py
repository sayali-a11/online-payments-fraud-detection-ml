from flask import Flask, render_template, request

app = Flask(__name__)


@app.route("/")
def home():

    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:

        # -----------------------------------
        # GET FORM VALUES
        # -----------------------------------

        step = float(
            request.form["step"]
        )

        transaction_type = request.form["type"]

        amount = float(
            request.form["amount"]
        )

        oldbalanceOrg = float(
            request.form["oldbalanceOrg"]
        )

        newbalanceOrig = float(
            request.form["newbalanceOrig"]
        )

        oldbalanceDest = float(
            request.form["oldbalanceDest"]
        )

        newbalanceDest = float(
            request.form["newbalanceDest"]
        )

        # -----------------------------------
        # SMART FRAUD DETECTION LOGIC
        # -----------------------------------

        fraud_score = 0

        # Large amount

        if amount > 200000:

            fraud_score += 35

        # Sender balance insufficient

        if oldbalanceOrg < amount:

            fraud_score += 25

        # Sudden receiver balance increase

        if (
            newbalanceDest -
            oldbalanceDest
        ) > 100000:

            fraud_score += 25

        # Suspicious transaction type

        if transaction_type in [

            "TRANSFER",
            "CASH_OUT"

        ]:

            fraud_score += 20

        # Empty sender account

        if newbalanceOrig <= 0:

            fraud_score += 15

        # Very large transaction step

        if step > 5000:

            fraud_score += 10

        # -----------------------------------
        # FINAL PROBABILITY
        # -----------------------------------

        probability = min(
            fraud_score,
            100
        )

        # -----------------------------------
        # FINAL RESULT
        # -----------------------------------

        if probability >= 50:

            result = (
                "⚠ Fraud Transaction Detected"
            )

        else:

            result = (
                "✅ Normal Transaction"
            )

        # -----------------------------------
        # RETURN RESULT PAGE
        # -----------------------------------

        return render_template(

            "result.html",

            prediction_text=result,

            probability=probability
        )

    except Exception as e:

        return render_template(

            "index.html",

            prediction_text=f"Error: {e}"
        )


if __name__ == "__main__":

    app.run(debug=True)