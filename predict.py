import logging
import pickle

logging.basicConfig(
    filename="mlops.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

try:
    with open("model/model.pkl", "rb") as f:
        model = pickle.load(f)

    marks = [[6]]
    result = model.predict(marks)

    print("Predicted Marks:", result[0])

    logging.info("Prediction: %s", result[0])

except Exception as e:
    logging.error(str(e))
    print("Error:", e)