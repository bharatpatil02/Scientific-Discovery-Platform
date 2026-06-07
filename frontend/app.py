from rdkit import Chem
from rdkit.Chem import Draw
import subprocess
import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="AI Scientific Discovery Platform",
    page_icon="🧪",
    layout="wide"
)

st.title("🧪 Autonomous Scientific Discovery Platform")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "🏠 Home",
    "🧬 Discovery",
    "🧠 Generative AI",
    "🤖 Reinforcement Learning",
    "⚛️ PINN",
    "📊 Analytics"
])

with tab1:

    st.header("Project Overview")

    st.markdown("""
    ### AI-Powered Scientific Discovery Platform

    Features:

    - Molecule Generation
    - Property Prediction
    - Active Learning
    - Generative AI (VAE)
    - Reinforcement Learning
    - Physics-Informed Neural Network
    - Discovery Ranking
    - Dashboard Analytics
    """)

    try:

        discovery_df = pd.read_csv("../outputs/discoveries.csv")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Discoveries",
                len(discovery_df)
            )

        with col2:
            st.metric(
                "Best Score",
                round(
                    discovery_df["score"].max(),
                    4
                )
            )

        with col3:
            st.metric(
                "Average Score",
                round(
                    discovery_df["score"].mean(),
                    4
                )
            )

    except:
        st.info("Run Discovery to generate results.")

with tab2:

    st.header("Molecule Discovery")

    if st.button("🚀 Run Discovery"):

        with st.spinner("Running Discovery Engine..."):

            subprocess.run(
                [
                    "python",
                    "../models/molecule_generator/run_discovery.py"
                ]
            )

        st.success("Discovery Completed")

    try:

        df = pd.read_csv("../outputs/discoveries.csv")

        search = st.text_input(
            "Search Molecule"
        )

        if search:

            df = df[
                df["smiles"].str.contains(
                    search,
                    case=False,
                    na=False
                )
            ]

        if len(df) > 0:

            min_score = st.slider(
                "Minimum Score",
                float(df["score"].min()),
                float(df["score"].max()),
                float(df["score"].min())
            )

            df = df[
                df["score"] >= min_score
            ]

            st.subheader("Top Candidates")

            st.dataframe(
                df,
                use_container_width=True
            )

            st.bar_chart(
                df.head(10).set_index(
                    "smiles"
                )["score"]
            )

            csv = df.to_csv(
                index=False
            )

            st.download_button(
                "⬇ Download Results",
                csv,
                "discoveries.csv",
                "text/csv"
            )

    except:
        st.warning(
            "No discovery results available."
        )

    st.divider()

    st.subheader(
        "🧪 Molecule Structure Viewer"
    )

    smiles_input = st.text_input(
        "Enter SMILES",
        value="CCO"
    )

    if smiles_input:

        mol = Chem.MolFromSmiles(
            smiles_input
        )

        if mol:

            img = Draw.MolToImage(
                mol,
                size=(500, 350)
            )

            st.image(
                img,
                caption=f"{smiles_input}"
            )

        else:

            st.error(
                "Invalid SMILES"
            )

with tab3:

    st.header(
        "Generative AI Results"
    )

    try:

        gen_df = pd.read_csv(
            "../outputs/generated_fingerprints.csv"
        )

        st.dataframe(
            gen_df,
            use_container_width=True
        )

        st.bar_chart(
            gen_df.set_index(
                "candidate"
            )["active_bits"]
        )

    except:

        st.warning(
            "generated_fingerprints.csv not found"
        )

with tab4:

    st.header(
        "Reinforcement Learning"
    )

    try:

        rl_df = pd.read_csv(
            "../outputs/rl_decisions.csv"
        )

        st.dataframe(
            rl_df,
            use_container_width=True
        )

        st.line_chart(
            rl_df.set_index(
                "step"
            )["reward"]
        )

    except:

        st.warning(
            "rl_decisions.csv not found"
        )

with tab5:

    st.header(
        "Physics-Informed Neural Network"
    )

    try:

        pinn_df = pd.read_csv(
            "../outputs/pinn_results.csv"
        )

        st.dataframe(
            pinn_df,
            use_container_width=True
        )

        st.line_chart(
            pinn_df.set_index(
                "x"
            )["prediction"]
        )

    except:

        st.warning(
            "pinn_results.csv not found"
        )

with tab6:

    st.header(
        "Platform Analytics"
    )

    try:

        discovery_df = pd.read_csv(
            "../outputs/discoveries.csv"
        )

        gen_df = pd.read_csv(
            "../outputs/generated_fingerprints.csv"
        )

        rl_df = pd.read_csv(
            "../outputs/rl_decisions.csv"
        )

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Discoveries",
                len(discovery_df)
            )

            st.metric(
                "Generated Molecules",
                len(gen_df)
            )

        with col2:

            st.metric(
                "RL Decisions",
                len(rl_df)
            )

            st.metric(
                "Best Discovery Score",
                round(
                    discovery_df["score"].max(),
                    4
                )
            )

        st.subheader(
            "Discovery Score Distribution"
        )

        st.bar_chart(
            discovery_df.set_index(
                "smiles"
            )["score"]
        )

    except:

        st.warning(
            "Analytics data not available."
        )
