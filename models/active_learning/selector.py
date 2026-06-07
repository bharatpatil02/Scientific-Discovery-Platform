import pandas as pd

def select_candidates(df, top_n=5):

    df["uncertainty"] = abs(
        df["score"] - df["score"].mean()
    )

    selected = df.sort_values(
        by="uncertainty",
        ascending=False
    )

    return selected.head(top_n)

if __name__ == "__main__":

    df = pd.read_csv(
        "../../outputs/discoveries.csv"
    )

    selected = select_candidates(df)

    print("\nMost Informative Molecules\n")
    print(selected)

    