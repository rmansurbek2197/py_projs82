import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn import metrics
import matplotlib.pyplot as plt

np.random.seed(0)

X = np.random.rand(100, 1)
y = 3 + 2 * X + np.random.randn(100, 1)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print('Mean Absolute Error:', metrics.mean_absolute_error(y_test, y_pred)) 
print('Mean Squared Error:', metrics.mean_squared_error(y_test, y_pred)) 
print('Root Mean Squared Error:', np.sqrt(metrics.mean_squared_error(y_test, y_pred)))

plt.scatter(X_test, y_test, label='Actual')
plt.scatter(X_test, y_pred, label='Predicted')
plt.legend()
plt.show()

X_new = np.array([[0.5]])
y_new = model.predict(X_new)

print('Predicted value for X = 0.5:', y_new)

X_range = np.linspace(0, 1, 100).reshape(-1, 1)
y_range = model.predict(X_range)

plt.plot(X_range, y_range, label='Linear Regression Line')
plt.scatter(X, y, label='Data Points')
plt.legend()
plt.show()