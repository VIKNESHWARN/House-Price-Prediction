"""Run the complete training workflow and save the model and output."""
from pathlib import Path
from housing import (load_data, explore, split_data, train_model, evaluate,
                     important_features, predict_price, DEFAULT_HOME,
                     save_model, export_results, draw_charts)

BASE = Path(__file__).resolve().parent


def main():
    dataset = BASE / "data/housing.csv"
    data, audit = load_data(dataset)
    summary, correlations = explore(data)
    train, test = split_data(data)
    model = train_model(train)
    metrics, predictions = evaluate(model, train, test, audit)
    importance = important_features(model, test)
    example = predict_price(model, DEFAULT_HOME)
    save_model(model, metrics, BASE / "model", dataset)
    export_results(data, metrics, predictions, importance, summary, correlations, example, BASE / "outputs")
    draw_charts(data, metrics, predictions, importance, example, BASE / "outputs")
    print("\nModel, tables and charts saved successfully.")


if __name__ == "__main__":
    main()
