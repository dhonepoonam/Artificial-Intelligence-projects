import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPRegressor

# Dataset
data = {
    'Year': [2020, 2021, 2022, 2023, 2024, 2025, 2026, 2027],
    'AI Growth': [20, 25, 35, 45, 60, 70, 80, 90],
    'Cloud Growth': [30, 35, 40, 50, 55, 65, 70, 75],
    'Technology Demand': [25, 30, 40, 50, 60, 70, 80, 90]
}

df = pd.DataFrame(data)

X = df[['Year', 'AI Growth', 'Cloud Growth']]
y = df['Technology Demand']

# ANN Model
model = MLPRegressor(hidden_layer_sizes=(10,), max_iter=5000,
                     random_state=42)
model.fit(X, y)

prediction = model.predict(X)

print("Predicted Technology Demand:", prediction.round(2))

# Graph
plt.plot(df['Year'], y, marker='o', label='Actual Demand')
plt.plot(df['Year'], prediction, marker='s', label='ANN Prediction')

plt.title("Technology Adoption Prediction using ANN")
plt.xlabel("Year")
plt.ylabel("Technology Demand")
plt.legend()
plt.grid()
plt.show()