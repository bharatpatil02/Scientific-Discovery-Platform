import joblib
import pandas as pd

from rdkit import Chem
from rdkit.Chem import Descriptors

# Load trained model
model = joblib.load("../property_prediction/property_model.pkl")

generated_molecules = [
    "CCON",
    "CCCCO",
    "CCOO",
    "CCCN",
    "CCNO",
    "CCOC",
    "CCNN",
    "CCCC"
]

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
            "predicted_value": prediction
        })

# Sort by prediction
results = sorted(
    results,
    key=lambda x: x["predicted_value"],
    reverse=True
)

print("\nTop Molecules\n")

for item in results:
    print(
        f"{item['smiles']}  -->  {item['predicted_value']:.4f}"
    )

    