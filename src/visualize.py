import matplotlib.pyplot as plt
from sklearn.tree import plot_tree
import os


def plot_decision_tree(model, feature_names):

    os.makedirs("outputs", exist_ok=True)

    plt.figure(figsize=(20, 10))
    plot_tree(
        model,
        feature_names=feature_names,
        class_names=["No", "Yes"],
        filled=True
    )

    plt.title("Decision Tree Visualization")
    plt.savefig("outputs/decision_tree.png")
    plt.close()


def plot_feature_importance(model, feature_names):

    importance = model.feature_importances_

    plt.figure()
    plt.barh(feature_names, importance)
    plt.title("Feature Importance")
    plt.savefig("outputs/feature_importance.png")
    plt.close()