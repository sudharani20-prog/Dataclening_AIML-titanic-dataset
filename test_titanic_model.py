import pytest
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


@pytest.fixture
def sample_data():
    """Create sample Titanic-like data for testing"""
    data = {
        'Pclass': [1, 2, 3, 1, 2],
        'Sex': [0, 1, 0, 1, 0],
        'Age': [25.0, 35.0, 30.0, 40.0, 22.0],
        'SibSp': [1, 0, 1, 0, 1],
        'Parch': [0, 1, 0, 1, 2],
        'Fare': [71.0, 51.0, 8.0, 120.0, 13.0],
        'Survived': [1, 0, 0, 1, 0]
    }
    return pd.DataFrame(data)


def test_data_shape(sample_data):
    """Test that data has correct shape"""
    assert sample_data.shape == (5, 7)


def test_train_test_split(sample_data):
    """Test data splitting"""
    X = sample_data[['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare']]
    y = sample_data['Survived']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    assert len(X_train) + len(X_test) == len(X)


def test_model_training(sample_data):
    """Test model training"""
    X = sample_data[['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare']]
    y = sample_data['Survived']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = LogisticRegression(max_iter=200)
    model.fit(X_train, y_train)
    
    assert model is not None


def test_accuracy(sample_data):
    """Test accuracy calculation"""
    X = sample_data[['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare']]
    y = sample_data['Survived']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = LogisticRegression(max_iter=200)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    assert 0 <= accuracy <= 1