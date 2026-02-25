from src.data_preprocessing import load_data, preprocess_data, split_data
from src.train_model import train_model
from src.evaluate_model import evaluate_model
from src.visualize import plot_decision_tree, plot_feature_importance


def main():

    print("Step 1: Loading dataset...")
    data = load_data("data/bank.csv")

    print("Step 2: Preprocessing dataset...")
    data = preprocess_data(data)

    print("Step 3: Splitting dataset...")
    X, y = split_data(data)

    print("Step 4: Training model...")
    model, X_test, y_test = train_model(X, y)

    print("Step 5: Evaluating model...")
    evaluate_model(model, X_test, y_test)

    print("Step 6: Generating visualizations...")
    plot_decision_tree(model, X.columns)
    plot_feature_importance(model, X.columns)

    print("\nProject Completed Successfully ✅")


if __name__ == "__main__":
    main()