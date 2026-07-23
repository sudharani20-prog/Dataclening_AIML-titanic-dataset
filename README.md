# Titanic Model Test Project

This repository contains a simple Python project for testing a Titanic-style machine learning workflow using pandas, scikit-learn, and pytest.

## Overview

The project builds a small sample dataset similar to the Titanic dataset and verifies that:
- the data has the expected shape
- the dataset can be split into training and testing sets
- a logistic regression model can be trained successfully
- prediction accuracy can be calculated

## Requirements

Make sure Python is installed on your system, then install the required packages:

```bash
pip install pandas scikit-learn pytest
```

## How to Run

Navigate to the project folder and run:

```bash
pytest -q test_titanic_model.py
```

## Project Files

- `test_titanic_model.py` - Contains the test cases for the Titanic-style model workflow
- `README.md` - Project documentation

## Example Output

```bash
....                                                                     [100%]
4 passed in 2.53s
```

## Notes

This project is intended as a basic example for learning and demonstration purposes. It can be uploaded to GitHub as-is for sharing or further development.
