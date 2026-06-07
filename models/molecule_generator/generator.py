import random

base_molecules = [
    "CCO",
    "CCC",
    "CCN",
    "CCCC",
    "CCCO"
]

generated = []

for _ in range(20):

    base = random.choice(base_molecules)

    mutation = random.choice([
        "O",
        "N",
        "C"
    ])

    new_molecule = base + mutation

    generated.append(new_molecule)

print("\nGenerated Molecules:\n")

for molecule in generated:
    print(molecule)

    