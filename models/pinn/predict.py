import tensorflow as tf
import numpy as np

model = tf.keras.models.load_model(
    "pinn_model.keras"
)

x = np.array([[5.0]])

prediction = model.predict(x)

print(
    "\nPredicted Value:"
)

print(
    prediction[0][0]
)

