Bank Marketing Prediction using Decision Tree Classifier


Project Overview


This project builds a Machine Learning model using a Decision Tree Classifier to predict whether a customer will subscribe to a term deposit based on their demographic and behavioral data.

This is a supervised classification problem where the model learns from past customer data and predicts future customer responses.


Dataset Information


Dataset used: Bank Marketing Dataset
Source: UCI Machine Learning Repository


The dataset contains customer information such as:

Age
Job
Marital Status
Education
Balance
Housing Loan
Personal Loan
Contact Type
Campaign Details
Previous Campaign Outcome
Target Variable:
y = yes → Customer subscribed
y = no → Customer did not subscribe


Project Structure

Bank-Marketing-Prediction-Decision-Tree/
data/
 bank.csv
src/
 data_preprocessing.py
 train_model.py
 evaluate_model.py
 visualize.py
models/
 decision_tree_model.pkl
outputs/
 confusion_matrix.png
 decision_tree.png
 feature_importance.png
main.py
requirements.txt
README.md
.gitignore


Technologies Used

Python
Pandas
NumPy
Scikit-learn
Matplotlib
Seaborn
Joblib
Visual Studio Code
GitHub


Machine Learning Workflow


Data Collection
Data Preprocessing
Encoding Categorical Features
Splitting Training and Testing Data
Training Decision Tree Classifier
Model Evaluation
Model Saving
Visualization


Model Used


Decision Tree Classifier

Advantages:
Easy to understand
Fast training
Good for classification problems
Provides feature importance

How to Run the Project

Step 1: Install dependencies
pip install -r requirements.txt
Step 2: Run the project
python main.py

Outputs Generated

Trained Machine Learning Model (.pkl)
Confusion Matrix Visualization
Decision Tree Visualization
Feature Importance Graph


Results


The Decision Tree model successfully predicts customer subscription based on input features.

Model performance is evaluated using:

Accuracy Score
Classification Report
Confusion Matrix

Applications

This system can be used in:
Banking sector for marketing prediction
Customer targeting
Business decision making
Marketing campaign optimization

Author

Akshaya Balakrishnan

Future Improvements

Hyperparameter tuning
Use Random Forest Classifier
Improve accuracy
Deploy as web application
Add cross validation

License

This project is for educational and learning purposes.