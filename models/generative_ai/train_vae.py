import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from vae import MoleculeVAE

X = np.load(
    "fingerprints.npy"
)

X = torch.tensor(
    X,
    dtype=torch.float32
)

model = MoleculeVAE()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

epochs = 100

print("\nTraining VAE...\n")

for epoch in range(epochs):

    optimizer.zero_grad()

    reconstructed, mu, logvar = model(X)

    reconstruction_loss = nn.functional.binary_cross_entropy(
        reconstructed,
        X,
        reduction="mean"
    )

    kl_loss = -0.5 * torch.mean(
        1 +
        logvar -
        mu.pow(2) -
        logvar.exp()
    )

    loss = reconstruction_loss + kl_loss

    loss.backward()

    optimizer.step()

    if epoch % 10 == 0:

        print(
            f"Epoch {epoch} | Loss: {loss.item():.4f}"
        )

torch.save(
    model.state_dict(),
    "vae_model.pth"
)

print("\nModel Saved")

