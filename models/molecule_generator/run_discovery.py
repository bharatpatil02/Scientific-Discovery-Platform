import random
import joblib
import pandas as pd

from rdkit import Chem
from rdkit.Chem import Descriptors

print("=" * 50)
print("AUTONOMOUS SCIENTIFIC DISCOVERY")
print("=" * 50)

# Load trained model
model = joblib.load("../property_prediction/property_model.pkl")

base_molecules = [
    "CCO",
    "CCC",
    "CCN",
    "CCCC",
    "CCCO"
]

# Store only unique molecules
generated_molecules = set()

# Generate molecules
for _ in range(50):

    base = random.choice(base_molecules)

    mutation = random.choice([
        "O",
        "N",
        "C"
    ])

    generated_molecules.add(base + mutation)

# Convert set to list
generated_molecules = list(generated_molecules)

results = []

for smiles in generated_molecules:

    mol = Chem.MolFromSmiles(smiles)

    if mol:

        features = pd.DataFrame(
            [[
                Descriptors.MolWt(mol),
                mol.GetNumAtoms(),
                mol.GetNumBonds()
            ]],
            columns=[
                "molecular_weight",
                "num_atoms",
                "num_bonds"
            ]
        )

        prediction = model.predict(features)[0]

        results.append({
            "smiles": smiles,
            "score": prediction
        })

# Sort by score (highest first)
results = sorted(
    results,
    key=lambda x: x["score"],
    reverse=True
)

# Save results
results_df = pd.DataFrame(results)
results_df.to_csv(
    "../../outputs/discoveries.csv",
    index=False
)

print("\nTOP DISCOVERIES\n")

for i, item in enumerate(results[:10], start=1):
    print(
        f"{i}. {item['smiles']} --> {item['score']:.4f}"
    )

print("\nResults saved successfully!")
print("File: outputs/discoveries.csv")

