from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

actual = [12, 18, 24, 30, 36]
predicted = [10, 20, 22, 34, 35]

mae = mean_absolute_error(actual, predicted)
mse = mean_squared_error(actual, predicted)
rmse = np.sqrt(mse)

print("REGRESSION METRICS")
print("------------------")
print("MAE:", round(mae, 2))
print("MSE:", round(mse, 2))
print("RMSE:", round(rmse, 2))