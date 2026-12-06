# machine-learning
# Week 1 – Lesson 1: Introduction to Machine Learning

## 1. Lesson Overview

This lesson introduces the fundamental concepts of Machine Learning (ML), explains how machines learn from data, and establishes the foundation for building an end-to-end payment fraud detection platform.

We will start with the fundamentals before implementing machine learning algorithms in subsequent lessons.

### Learning Objectives

By the end of this lesson, you should be able to:

- Explain Artificial Intelligence, Machine Learning, and Deep Learning.
- Differentiate traditional programming from machine learning.
- Understand the basic machine learning lifecycle.
- Explain datasets, samples, features, labels, models, and predictions.
- Identify supervised, unsupervised, and reinforcement learning.
- Set up a Python-based machine learning development environment.
- Explore a sample payment transaction dataset using Pandas.
- Define the initial problem statement for a fraud detection product.

---

## 2. Core Concepts

### 2.1 Artificial Intelligence vs. Machine Learning vs. Deep Learning

These concepts are related but represent different levels of abstraction.

- **Artificial Intelligence (AI):** The broader field of building systems that perform tasks requiring human-like intelligence.
- **Machine Learning (ML):** A subset of AI in which systems learn patterns from data.
- **Deep Learning (DL):** A subset of ML that uses multi-layer neural networks to learn complex patterns.

Relationship:

```text
Artificial Intelligence
        |
        +-- Rule-based AI
        |
        +-- Machine Learning
                 |
                 +-- Traditional ML
                 |
                 +-- Deep Learning
```

### 2.2 Traditional Programming vs. Machine Learning

**Traditional programming**

A developer explicitly defines the rules.

```text
Input Data + Handwritten Rules
             |
             v
          Program
             |
             v
           Output
```

Example:

```python
if transaction_amount > 5000:
    flag_as_suspicious()
```

**Machine Learning**

The system learns patterns from historical examples.

```text
Historical Data + Known Outcomes
              |
              v
       ML Algorithm
              |
              v
        Trained Model
              |
              v
      New Transaction Data
              |
              v
        Prediction
```

Example: A model learns from historical fraudulent and legitimate transactions to estimate the probability that a new transaction is fraudulent.

### 2.3 Essential ML Terminology

| Term | Definition | Fraud Detection Example |
|---|---|---|
| Dataset | Collection of data | Historical transactions |
| Sample | One observation | One payment transaction |
| Feature | Input variable | Amount, country, device |
| Label | Known outcome | Fraud or legitimate |
| Model | Learned representation of patterns | Fraud classifier |
| Algorithm | Method used to learn | Logistic regression |
| Training | Learning from historical data | Learning fraud patterns |
| Inference | Applying a trained model | Scoring a new payment |
| Prediction | Model output | Fraud probability |
| Parameter | Value learned during training | Model weights |
| Hyperparameter | Configuration chosen before/during training | Learning rate |
| Loss | Measure of prediction error | Classification loss |
| Epoch | One pass through the training dataset | One training cycle |
| Generalization | Performance on unseen data | Detecting new fraud patterns |

Important notation:

- `X` represents input features.
- `y` represents the target label.

### 2.4 Types of Machine Learning

**Supervised Learning**

Learns from labeled examples.

Example: Predict whether a payment transaction is fraudulent.

**Unsupervised Learning**

Finds patterns in data without predefined labels.

Example: Identify unusual transaction behavior or discover customer segments.

**Reinforcement Learning**

An agent learns by taking actions and receiving rewards or penalties.

Example: An experimental adaptive decision-making system that learns a strategy from feedback.

For our fraud detection platform, supervised learning will be the primary approach. Unsupervised learning will be explored as an additional fraud detection capability. Reinforcement learning is an advanced, separate track.

---

## 3. Development Environment Setup

### Prerequisites

Install the following:

- Python 3.12
- Visual Studio Code
- Jupyter Notebook
- Git
- Python libraries: NumPy, Pandas, Matplotlib, Scikit-learn

### Create the Project

```bash
mkdir ml-fraud-detection-platform
cd ml-fraud-detection-platform

git init

python3 -m venv .venv
source .venv/bin/activate
```

For Windows:

```bash
.venv\Scripts\activate
```

### Install Dependencies

```bash
pip install numpy pandas matplotlib scikit-learn jupyter
```

### Verify Installation

```python
import numpy as np
import pandas as pd
import matplotlib
import sklearn

print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Matplotlib:", matplotlib.__version__)
print("Scikit-learn:", sklearn.__version__)
```

### Launch Jupyter

```bash
jupyter notebook
```

Create a notebook named:

```text
notebooks/week01_lesson01_intro_to_ml.ipynb
```

---

## 4. Hands-on Exercise: Explore Payment Transactions

### Objective

Create a small synthetic payment transaction dataset and explore its structure.

We are not training a model in this lesson. The objective is to understand the data that will eventually be used to train one.

### Step 1: Create a Dataset

```python
import pandas as pd

transactions = {
    "transaction_id": [
        "T001", "T002", "T003", "T004",
        "T005", "T006", "T007", "T008"
    ],
    "amount": [
        20, 50, 3000, 100,
        2500, 30, 4500, 75
    ],
    "frequency_10min": [
        1, 2, 15, 3, 12, 1, 20, 2
    ],
    "new_device": [
        0, 0, 1, 0, 1, 0, 1, 0
    ],
    "fraud_label": [
        0, 0, 1, 0, 1, 0, 1, 0
    ]
}

df = pd.DataFrame(transactions)

df.head()
```

### Step 2: Understand Dataset Structure

```python
# Number of rows and columns
df.shape

# Data types
df.dtypes

# Statistical summary
df.describe()

# Count fraud and legitimate transactions
df["fraud_label"].value_counts()
```

### Step 3: Analyze Transaction Amounts

```python
df.groupby("fraud_label")["amount"].mean()
```

Questions to consider:

- What is the average transaction amount for fraudulent transactions?
- What is the average transaction amount for legitimate transactions?
- Does transaction amount appear useful for detecting fraud?

### Step 4: Visualize the Data

```python
import matplotlib.pyplot as plt

df.groupby("fraud_label")["amount"].mean().plot(
    kind="bar",
    title="Average Transaction Amount by Fraud Label"
)

plt.xlabel("Fraud Label (0 = Legitimate, 1 = Fraud)")
plt.ylabel("Average Amount")
plt.tight_layout()
plt.show()
```

### Step 5: Separate Features and Labels

```python
X = df[
    ["amount", "frequency_10min", "new_device"]
]

y = df["fraud_label"]

print("Features:")
print(X.head())

print("Labels:")
print(y.head())
```

Interpretation:

- `X` contains the information used by a model to make predictions.
- `y` contains the known outcome the model will learn to predict.

**Do not train a model yet.** Model training, data splitting, and evaluation will be covered in later lessons.

---

## 5. Capstone Project: Initial Product Definition

### Product Name

Intelligent Payment Fraud Detection Platform

### Problem Statement

Payment systems process large volumes of transactions. Detecting fraudulent payments while minimizing unnecessary declines is a critical business challenge.

The platform will use machine learning to estimate fraud risk and support payment decision-making.

### Initial Product Requirements

| Component | Description |
|---|---|
| Primary user | Payment risk analyst |
| Input | Payment transaction attributes |
| ML approach | Supervised binary classification |
| Output | Fraud probability and risk category |
| Decision | Approve, review, or decline |
| Human oversight | Analysts can review flagged transactions |
| Initial data | Synthetic transaction dataset |

### Initial Data Contract

| Field | Description | Type |
|---|---|---|
| transaction_id | Unique transaction identifier | String |
| customer_id | Customer identifier | String |
| amount | Transaction amount | Numeric |
| country | Transaction country | String |
| frequency_10min | Transaction count in last 10 minutes | Integer |
| new_device | Whether the device is new | Boolean/Integer |
| fraud_label | Known fraud outcome | Integer (0 or 1) |

The initial dataset is intentionally small and synthetic. A production system will require larger, representative datasets, stronger data validation, and careful handling of class imbalance and data leakage.

### Initial Architecture

```text
        Synthetic Transactions
                 |
                 v
          Data Ingestion
                 |
                 v
       Python + Pandas Analysis
                 |
                 v
         Feature Exploration
                 |
                 v
         Feature / Label Split
                 |
                 v
       Future ML Model Training
```

---

## 6. Recommended Reading

| Resource | Purpose |
|---|---|
| [Google – Introduction to Machine Learning](https://developers.google.com/machine-learning/intro-to-ml) | Understand ML fundamentals |
| [Google ML Crash Course](https://developers.google.com/machine-learning/crash-course) | Structured foundational learning |
| [Scikit-learn Getting Started](https://scikit-learn.org/stable/getting_started.html) | Introduction to the Python ML ecosystem |
| [An Introduction to Statistical Learning](https://www.statlearning.com/) | Statistical foundations of ML |

Recommended book: *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* by Aurélien Géron.

---

## 7. Assessment

Answer these questions without referring to the lesson notes.

1. What is the fundamental difference between traditional programming and machine learning?
2. What is a feature in machine learning?
3. What is a label?
4. What is inference?
5. Which type of ML is most appropriate for our initial fraud classification problem?
6. How is deep learning related to machine learning?

**Target score:** 5 out of 6.

You should be able to explain the reasoning behind each answer, not just memorize definitions.

---

## 8. Practical Assignment

Complete the following tasks before moving to Lesson 2.

- [ ] Install Python, VS Code, and Jupyter.
- [ ] Create the `ml-fraud-detection-platform` Git repository.
- [ ] Create and activate a Python virtual environment.
- [ ] Install the required Python libraries.
- [ ] Create `week01_lesson01_intro_to_ml.ipynb`.
- [ ] Build the synthetic transaction dataset.
- [ ] Execute all four data exploration exercises.
- [ ] Separate features (`X`) and labels (`y`).
- [ ] Write a one-page explanation of AI vs. ML vs. Deep Learning.
- [ ] Explain traditional programming vs. ML in your own words.
- [ ] Complete the six-question assessment.

### Expected Deliverables

1. Git repository with initial project structure.
2. Executed Jupyter notebook.
3. One-page conceptual summary.
4. Assessment score.
5. Answers to the data exploration questions.

---

## 9. Definition of Done

Lesson 1 is complete when you can independently:

- Explain what machine learning is and how it differs from traditional programming.
- Describe the three main types of machine learning.
- Identify features and labels in a dataset.
- Set up and run a basic Python data science environment.
- Load and inspect a transaction dataset using Pandas.
- Explain how the fraud detection capstone will use machine learning.

---

## 10. Next Lesson

**Week 1 – Lesson 2: How Machines Learn — Data, Features, Labels, Models and Predictions**

We will go deeper into:

- How a model learns from examples.
- How features influence predictions.
- How labels guide supervised learning.
- Training versus inference.
- How models generalize to unseen data.
- A hands-on Python exercise using our fraud detection dataset.

The goal is to move from understanding the terminology to understanding the actual mechanics of machine learning.
