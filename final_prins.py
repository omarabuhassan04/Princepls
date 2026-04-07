# -*- coding: utf-8 -*-


import pandas as pd
df=pd.read_csv("/content/Housing.csv")
df

df = pd.get_dummies(df, columns=['mainroad', 'guestroom', 'basement', 'hotwaterheating', 'airconditioning', 'prefarea', 'furnishingstatus'])
from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()
df[['price', 'area', 'parking']] = scaler.fit_transform(df[['price', 'area','parking']])

import numpy as np

X = df.drop('price', axis=1).values
y = df['price'].values
X = np.hstack((np.ones((X.shape[0], 1)), X))
theta = np.linalg.inv(X.T.dot(X)).dot(X.T).dot(y)
predictions = X.dot(theta)
print(predictions)

from sklearn.model_selection import train_test_split
X = df.drop('price', axis=1)
y = df['price']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

lr=0.01
no_iter=100
m,n=X_train.shape
beta=np.zeros(n)
for i in range(no_iter):
    predictions = np.dot(X_train, beta)
    error = y_train-predictions
    gradients = -2*np.dot(X_train.T, error) / m
    beta -= lr * gradients

y_pred = np.dot(X_test,beta)
y_pred

y_mean = np.mean(y_test)
mse = ((y_pred - y_test) ** 2).mean()
print("The Mean Squared Error of the model is:", mse)

import matplotlib.pyplot as plt
plt.scatter(y_test, y_pred)
plt.plot(y_test, y_test, color='red')
plt.xlabel('True Values')
plt.ylabel('Predictions')
plt.show()

lr = 0.01
no_iter = 100
m, n = X_train.shape
beta = np.zeros(n)
beta1 = 0.9
beta2 = 0.999
epsilon = 1e-8
m_t = np.zeros(n)
v_t = np.zeros(n)
for i in range(no_iter):
    predictions = np.dot(X_train, beta)
    error = y_train - predictions
    gradients = -2 * np.dot(X_train.T, error) / m
    m_t = beta1 * m_t + (1 - beta1) * gradients
    v_t = beta2 * v_t + (1 - beta2) * (gradients ** 2)
    m_hat = m_t / (1 - beta1)
    v_hat = v_t / (1 - beta2)
    beta -= lr * m_hat / (np.sqrt(v_hat) + epsilon)
y_pred_adam = np.dot(X_test, beta)
mse_adam = ((y_pred_adam - y_test) ** 2).mean()
print("Mean Squared Error with Adam optimizer:", mse_adam)

plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred_adam, color='blue', label='Actual vs. Predicted')
max_val = max(y_test.max(), y_pred_adam.max())
plt.plot([0, max_val], [0, max_val], color='red', linestyle='--', label='Perfect predictions')
plt.title('Actual vs. Predicted using Adam Optimizer')
plt.xlabel('Actual Values')
plt.ylabel('Predicted Values')
plt.legend()
plt.grid(True)
plt.show()