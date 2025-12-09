import streamlit as st
import joblib
import requests

# --------- Page config ----------
st.set_page_config(
    page_title="CineVerse AI — Intelligent Movie Recommendations",
    page_icon="🎬",
    layout="wide",
)

# --------- Load models & data ----------
df = joblib.load("df.pkl")
vectors = joblib.load("vectors.pkl")
model = joblib.load("model.pkl")

OMDB_API_KEY = "42ce0350"   # apna key yaha rakho

# --------- Custom CSS for professional UI ----------
st.markdown(
    """
    <style>
    .main {
        padding-top: 0rem;
    }

    .cine-hero {
        margin-top: 1rem;
        margin-bottom: 1.5rem;
        padding: 1.8rem 2.2rem;
        border-radius: 1.5rem;
        background: linear-gradient(90deg, #4f46e5, #ec4899, #f97316);
        color: white;
        box-shadow: 0 18px 35px rgba(15, 23, 42, 0.35);
    }
    .cine-hero h1 {
        font-size: 2.0rem;
        margin-bottom: 0.3rem;
        font-weight: 800;
    }
    .cine-tagline {
        font-size: 0.95rem;
        opacity: 0.9;
        margin-bottom: 0.8rem;
    }
    .cine-author {
        font-size: 0.95rem;
        margin-bottom: 0.8rem;
    }
    .cine-author span {
        font-weight: 700;
    }
    .cine-buttons {
        display: flex;
        flex-wrap: wrap;
        gap: 0.7rem;
    }
    .cine-btn {
        padding: 0.45rem 1.1rem;
        border-radius: 999px;
        border: none;
        font-size: 0.9rem;
        font-weight: 600;
        text-decoration: none;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        cursor: pointer;
        background: rgba(15,23,42,0.12);
        color: white;
        backdrop-filter: blur(5px);
    }
    .cine-btn:hover {
        background: rgba(15,23,42,0.25);
    }
    .cine-btn.linkedin {
        border: 1px solid rgba(129, 230, 217, 0.7);
    }
    .cine-btn.github {
        border: 1px solid rgba(251, 191, 36, 0.7);
    }

    .section-title {
        font-size: 1.1rem;
        font-weight: 700;
        margin-top: 1.2rem;
        margin-bottom: 0.2rem;
    }
    .section-sub {
        font-size: 0.85rem;
        color: #6b7280;
        margin-bottom: 0.4rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --------- Sidebar always-visible sections ----------
with st.sidebar:
    st.header("🎬 CineVerse AI — Summary")
    st.caption("AI-powered content-based movie recommendation system.")

    # ⭐ ALWAYS VISIBLE: Developed By (New Feature)
    st.subheader("👨‍💻 Developed By")
    st.markdown(
        """
        - Sajid Ali
        - Contact: 6009588699
        - Email: 02sajidali07@gmail.com
        
        """
    )


    # Sliding project details (kept same as before)
    with st.expander("📌 Project Details", expanded=False):
        st.subheader("📂 Required Files")
        st.text("• df.pkl")
        st.text("• vectors.pkl")
        st.text("• model.pkl")
        st.text("• OMDb API key")
        st.code(OMDB_API_KEY, language="text")

        st.subheader("How it Works")
        st.markdown(
            """
            - movie text features are converted into TF-IDF vectors.  
            - Similarity is computed using a Nearest Neighbors model.  
            - Top matching movies are selected as recommendations  
            - Posters and details are fetched via OMDb API    
              
            """
        )

# --------- Top Hero Card ----------
st.markdown(
    """
    <div class="cine-hero">
        <h1>🎬 CineVerse AI — Intelligent Movie Recommendations</h1>
        <p class="cine-tagline">
            Discover movies similar to the ones you love — curated picks with posters and instant results.
        </p>
        <p class="cine-author">
            Created by <span>Sajid Ali</span>
        </p>
        <div class="cine-buttons">
            <a class="cine-btn linkedin" href="https://www.linkedin.com/in/sajid-ali-315697387/" target="_blank">
                🔗 LinkedIn
            </a>
            <a class="cine-btn github" href="https://github.com/Sajid-DataScience-AI" target="_blank">
                💻 GitHub
            </a>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --------- Search Movie ----------
st.markdown('<div class="section-title">🔍 Search for a movie</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-sub">Choose any movie from the list to get similar recommendations.</div>',
    unsafe_allow_html=True,
)

movie_name = st.selectbox(
    label="Choose a movie",
    options=sorted(df.name),
    index=None,
    placeholder="Type or select a movie...",
)

# --------- Number of Recommendations ----------
st.markdown('<div class="section-title">🎯 Number of recommendations</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-sub">Enter how many similar movies you want to see (default 5).</div>',
    unsafe_allow_html=True,
)

num_recs = st.number_input(
    "Enter number of recommendations",
    min_value=1,
    max_value=20,
    value=5,
    step=1,
)

# --------- Recommend Button ----------
if st.button("Recommend"):
    if not movie_name:
        st.warning("Please select a movie first.")
    else:
        st.markdown("### ⭐ Recommended Movies For You")

        index = df[df.name == movie_name].index[0]
        test_vector = vectors[index]

        scores, indexes = model.kneighbors([test_vector], n_neighbors=int(num_recs) + 1)
        rows = df.iloc[indexes[0][1:]]

        cols = st.columns(len(rows))

        for col, (name, mid) in zip(cols, zip(rows.name.values, rows.movie_id.values)):
            url = f"http://www.omdbapi.com/?i={mid}&apikey={OMDB_API_KEY}"
            resp = requests.get(url)
            data = resp.json()
            poster_url = data.get("Poster", "N/A")

            with col:
                st.caption(name)
                if poster_url != "N/A":
                    st.image(poster_url, use_container_width=True)
                else:
                    st.write("Poster not available")
