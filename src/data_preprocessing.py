import pandas as pd
from sklearn.preprocessing import LabelEncoder


def load_data(path):
    data = pd.read_csv(path, sep=';')
    return data


def preprocess_data(data):

    # Handle missing values if any
    data = data.copy()
    data.dropna(inplace=True)

    # Encode categorical columns
    label_encoder = LabelEncoder()

    for column in data.columns:
        if data[column].dtype == 'object':
            data[column] = label_encoder.fit_transform(data[column])

    return data


def split_data(data):
    X = data.drop('y', axis=1)
    y = data['y']
    return X, y