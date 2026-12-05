import logging
import pickle
from sklearn.linear_model import LinearRegression

logging.basicConfig(
    filename="mlops.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

try:
    X = [[1], [2], [3], [4], [5]]
    y = [40, 50, 60, 70, 80]

    model = LinearRegression()
    model.fit(X, y)

    with open("model/model.pkl", "wb") as f:
        pickle.dump(model, f)

    logging.info("Model trained successfully")
    print("Model Training Completed")

except Exception as e:
    logging.error(str(e))
    print("Error:", e)