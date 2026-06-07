import joblib
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

# Load trained model
model = joblib.load("property_model.pkl")

# Get user input
smiles = input("Enter SMILES: ").strip()

# Validate molecule
mol = Chem.MolFromSmiles(smiles)

if mol:

    # Create features with column names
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

    # Predict
    prediction = model.predict(features)

    print("\n" + "=" * 40)
    print("Molecule Information")
    print("=" * 40)
    print(f"SMILES            : {smiles}")
    print(f"Molecular Weight  : {Descriptors.MolWt(mol):.2f}")
    print(f"Number of Atoms   : {mol.GetNumAtoms()}")
    print(f"Number of Bonds   : {mol.GetNumBonds()}")

    print("\nPredicted Experimental Value:")
    print(f"{prediction[0]:.4f}")

else:
    print("\n❌ Invalid SMILES!")
    print("\nTry examples:")
    print("CCO       (Ethanol)")
    print("CCC       (Propane)")
    print("CCN       (Ethylamine)")
    print("CCCCCCCO  (Octanol)")
    print("C1CCNC1   (Pyrrolidine)")

    