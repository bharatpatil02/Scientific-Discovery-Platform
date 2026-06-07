import tensorflow as tf
import numpy as np

x = np.linspace(
    0,
    10,
    100
).reshape(-1, 1)

y = np.sin(x)

model = tf.keras.Sequential([
    tf.keras.layers.Dense(
        64,
        activation="tanh",
        input_shape=(1,)
    ),
    tf.keras.layers.Dense(
        64,
        activation="tanh"
    ),
    tf.keras.layers.Dense(1)
])

optimizer = tf.keras.optimizers.Adam(
    learning_rate=0.001
)

for epoch in range(1000):

    with tf.GradientTape() as tape:

        predictions = model(
            x,
            training=True
        )

        data_loss = tf.reduce_mean(
            tf.square(
                predictions - y
            )
        )

    gradients = tape.gradient(
        data_loss,
        model.trainable_variables
    )

    optimizer.apply_gradients(
        zip(
            gradients,
            model.trainable_variables
        )
    )

    if epoch % 100 == 0:

        print(
            f"Epoch {epoch} | Loss: {data_loss.numpy():.6f}"
        )

model.save(
    "pinn_model.keras"
)

print("\nPINN Model Saved")

