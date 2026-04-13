from traffic_model import load_data, prepare_features, train_model, evaluate_model, predict_flow


def main() -> None:
    data = load_data("data/traffic_flow.csv")
    X, y = prepare_features(data)

    # Split the data into training and test sets
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

    model = train_model(X_train, y_train)
    metrics = evaluate_model(model, X_test, y_test)

    print("Traffic AI sample run")
    print("-----------------------")
    print(f"Training records: {len(X_train)}")
    print(f"Test records: {len(X_test)}")
    print(f"MAE: {metrics['mae']:.2f}")
    print(f"RMSE: {metrics['rmse']:.2f}")

    predicted_count = predict_flow(model, hour=18, day_of_week=4, weather_index=2, is_holiday=0)
    print(f"Predicted vehicle count for Friday 18:00 with moderate weather: {predicted_count:.0f}")


if __name__ == "__main__":
    main()
