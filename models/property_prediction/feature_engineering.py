from rdkit import Chem
from rdkit.Chem import Descriptors
import pandas as pd

# Load dataset
df = pd.read_csv("../../data/molecules.csv")

features = []

for smiles in df["smiles"]:
    mol = Chem.MolFromSmiles(smiles)

    if mol:
        features.append({
            "molecular_weight": Descriptors.MolWt(mol),
            "num_atoms": mol.GetNumAtoms(),
            "num_bonds": mol.GetNumBonds()
        })

feature_df = pd.DataFrame(features)

print(feature_df.head())

