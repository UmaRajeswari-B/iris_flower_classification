
# Iris Flower Classification
# Using KNN, Decision Tree and Random Forest

# Step 1: Import libraries

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)


# Step 2: Load Iris Dataset

iris = load_iris()

X = iris.data
y = iris.target

# Convert dataset into DataFrame

df = pd.DataFrame(X, columns=iris.feature_names)
df["Species"] = y

print("First 5 rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nFlower Species:")
print(iris.target_names)


# Step 3: Split Dataset into Training and Testing

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining rows:", len(X_train))
print("Testing rows:", len(X_test))


# Step 4: Create Three Machine Learning Models

models = {
    "KNN": make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=5)
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=3,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}


# Step 5: Train and Evaluate Models

results = {}

for name, model in models.items():

    print("\n==============================")
    print(name)
    print("==============================")

    # Train model
    model.fit(X_train, y_train)

    # Predict test data
    y_pred = model.predict(X_test)

    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)

    results[name] = accuracy

    print("Accuracy:", accuracy * 100, "%")

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)

    print("\nConfusion Matrix:")
    print(cm)

    # Classification Report
    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=iris.target_names
        )
    )

    # Display Confusion Matrix
    plt.figure(figsize=(5, 4))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=iris.target_names,
        yticklabels=iris.target_names
    )

    plt.title(name + " - Confusion Matrix")
    plt.xlabel("Predicted Species")
    plt.ylabel("Actual Species")
    plt.tight_layout()
    plt.show()


# Step 6: Compare All Three Models

print("\n========== MODEL COMPARISON ==========")

comparison = pd.DataFrame(
    list(results.items()),
    columns=["Algorithm", "Accuracy"]
)

comparison["Accuracy"] = comparison["Accuracy"] * 100

print(comparison.to_string(index=False))


# Step 7: Find Best Performing Model

best_model = max(results, key=results.get)

print("\nBest Performing Model:", best_model)
print("Best Accuracy:", results[best_model] * 100, "%")


# Step 8: Predict a New Flower

sample = [[5.1, 3.5, 1.4, 0.2]]

prediction = models[best_model].predict(sample)

print("\nNew Flower Prediction:")
print("Predicted Species:", iris.target_names[prediction[0]])
