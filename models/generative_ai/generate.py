import torch
import pandas as pd

from vae import MoleculeVAE

model = MoleculeVAE()

model.load_state_dict(
    torch.load("vae_model.pth")
)

model.eval()

with torch.no_grad():

    z = torch.randn(
        20,
        64
    )

    generated = model.decode(z)

generated = generated.numpy()

results = []

for i, fp in enumerate(generated):

    active_bits = int(
        (fp > 0.2).sum()
    )

    results.append({
        "candidate": f"Molecule_{i+1}",
        "active_bits": active_bits
    })

df = pd.DataFrame(results)

print(df)

df.to_csv(
    "../../outputs/generated_fingerprints.csv",
    index=False
)

print("\nSaved generated_fingerprints.csv")

