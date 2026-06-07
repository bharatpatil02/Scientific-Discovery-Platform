import tensorflow as tf
import pandas as pd
import numpy as np

model = tf.keras.models.load_model(
    "pinn_model.keras"
)

x_values = np.linspace(
    0,
    10,
    100
)

predictions = model.predict(
    x_values
)

df = pd.DataFrame({
    "x": x_values,
    "prediction": predictions.flatten()
})

df.to_csv(
    "../../outputs/pinn_results.csv",
    index=False
)

print("PINN Results Saved")

