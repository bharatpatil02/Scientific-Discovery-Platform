from rdkit import Chem

molecules = [
    "CCON",
    "CCCCO",
    "CCOO",
    "INVALID"
]

print("\nValidation Results:\n")

for smiles in molecules:

    mol = Chem.MolFromSmiles(smiles)

    if mol:
        print(f"{smiles}  -> VALID")
    else:
        print(f"{smiles}  -> INVALID")

        