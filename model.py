import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib

def train_model():
    # Load dataset
    data = pd.read_csv("data5.csv")

    # Input features: distance and hour of day
    X = data[["distance_km", "hour_of_day"]]
    
    # Target: actual ETA in minutes
    y = data["actual_eta_min"]

    # Train model
    model = LinearRegression()
    model.fit(X, y)

    # Save model to file
    joblib.dump(model, "eta_model.pkl")
    print("✅ Model trained and saved as 'eta_model.pkl'")

# Run it directly
if __name__ == "__main__":
    train_model()
