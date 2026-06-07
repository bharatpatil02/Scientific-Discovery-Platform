import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

import joblib

# Load dataset
df = pd.read_csv("../../data/molecules.csv")

features = []

for smiles in df["smiles"]:
    mol = Chem.MolFromSmiles(smiles)

    if mol:
        features.append([
            Descriptors.MolWt(mol),
            mol.GetNumAtoms(),
            mol.GetNumBonds()
        ])
    else:
        features.append([0, 0, 0])

# Input features
X = pd.DataFrame(
    features,
    columns=[
        "molecular_weight",
        "num_atoms",
        "num_bonds"
    ]
)

# Target value
y = df["expt"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Prediction
predictions = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, predictions)

print("Model Training Completed")
print("Mean Absolute Error:", mae)

# Save model
joblib.dump(model, "../../models/property_prediction/property_model.pkl")

print("Model Saved Successfully")

