import pandas as pd
import numpy as np

from rdkit import Chem
from rdkit.Chem import AllChem

df = pd.read_csv("../../data/molecules.csv")

fingerprints = []

for smiles in df["smiles"]:

    mol = Chem.MolFromSmiles(smiles)

    if mol:

        fp = AllChem.GetMorganFingerprintAsBitVect(
            mol,
            radius=2,
            nBits=2048
        )

        fingerprints.append(list(fp))

X = np.array(fingerprints)

print("Dataset Shape:", X.shape)

np.save(
    "fingerprints.npy",
    X
)

print("Saved fingerprints.npy")

