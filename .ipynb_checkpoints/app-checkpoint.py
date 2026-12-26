import pickle
import pandas as pd
import streamlit as st
import base64
import pickle
from pathlib import Path


st.set_page_config(page_title='Ai Job Salary Predictor')


IMAGE_PATH = Path(__file__).parent / "ai_jobs.png"


@st.cache_data
def get_image_base64(file_path):
    with open(file_path, "rb") as f:
        return base64.b64encode(f.read()).decode()


img = get_image_base64(IMAGE_PATH)

page = f"""
<style>
[data-testid="stAppViewContainer"] {{
    background-image:
        linear-gradient(rgba(255, 255, 255, 0.82), rgba(255, 255, 255, 0.82)),
        url("data:image/png;base64,{img}");
    background-size: cover;
    background-position: center;
    background-repeat: no-repeat;
    background-attachment: fixed;
}}
[data-testid="stAppViewContainer"] * {{
    color: #d00000 !important;
}}
* WHITE option boxes (selectboxes) with dark blue text */
[data-testid="stSelectbox"] div[data-baseweb="select"],
[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
[data-testid="stSelectbox"] div[data-baseweb="select"] > div > div,
[data-testid="stSelectbox"] div[data-baseweb="select"] input {{
    background-color: white !important;
    background: white !important;
    color: #0a7d2c !important;
    -webkit-text-fill-color: #0b2a5b !important;
}}
[data-testid="stSelectbox"] div[data-baseweb="select"] svg {{
    fill: #0a7d2c !important;
}}
/* White dropdown list that opens when you click a box */
div[data-baseweb="popover"],
div[data-baseweb="popover"] ul,
div[data-baseweb="popover"] li,
div[data-baseweb="popover"] [role="listbox"],
div[data-baseweb="popover"] [role="option"] {{
    background-color: white !important;
    color: red !important;
}}
div[data-baseweb="popover"] li:hover,
div[data-baseweb="popover"] [role="option"]:hover {{
    background-color: #dbe7ff !important;
}}
[data-testid="stHeader"] {{
    background: rgba(0, 0, 0, 0);
}}
</style>
"""

st.markdown(page, unsafe_allow_html=True)

st.title('Ai Job Salary Predictor')
st.write("Fill the job details and click **predict** to get the estimated annual salary (USD).")



# Load the saved model (cached so it loads only once)

@st.cache_resource
def load_bundle():
    with open('Ai_jobs_clean.pkl','rb') as f:
        return pickle.load(f)


bundle=load_bundle()
model=bundle['model']
opt=bundle['options']
rng = bundle['ranges']

col1,col2=st.columns(2)

with col1:
    job_title = st.selectbox("Job title", opt["job_title"])
    job_category = st.selectbox("Job category", opt["job_category"])
    experience_level = st.selectbox("Experience level", opt["experience_level"])
    education_required = st.selectbox("Education", opt["education_required"])
    industry = st.selectbox("Industry", opt["industry"])
    company_size = st.selectbox("Company size", opt["company_size"])
    remote_work = st.selectbox("Work mode", opt["remote_work"])
    salary_tier=st.selectbox("salary_tier",opt["salary_tier"])
with col2:
    country = st.selectbox("Country", opt["country"])
    city = st.selectbox("City", opt["city"])
    years = st.slider("Years of experience", int(rng["years_of_experience"][0]),
                      int(rng["years_of_experience"][1]), int(rng["years_of_experience"][2]))
    premium = st.slider("AI salary premium (%)", rng["ai_salary_premium_pct"][0],
                        rng["ai_salary_premium_pct"][1], rng["ai_salary_premium_pct"][2])
    demand = st.slider("Demand score", int(rng["demand_score"][0]),
                       int(rng["demand_score"][1]), int(rng["demand_score"][2]))
    growth = st.slider("Demand growth YoY (%)", rng["demand_growth_yoy_pct"][0],
                       rng["demand_growth_yoy_pct"][1], rng["demand_growth_yoy_pct"][2])
    benefits = st.slider("Benefits score (out of 10)", rng["benefits_score_10"][0],
                         rng["benefits_score_10"][1], rng["benefits_score_10"][2])

is_senior = st.checkbox("Senior role")
is_remote_friendly = st.checkbox("Remote friendly")
is_llm_role = st.checkbox("LLM related role")

if st.button("Predict salary"):
    new_data = pd.DataFrame([{
        "job_title": job_title,
        "job_category": job_category,
        "experience_level": experience_level,
        "education_required": education_required,
        "city": city,
        "country": country,
        "remote_work": remote_work,
        "company_size": company_size,
        "industry": industry,
        "years_of_experience": years,
        "ai_salary_premium_pct": premium,
        "demand_score": demand,
        "demand_growth_yoy_pct": growth,
        "benefits_score_10": benefits,
        "is_senior": int(is_senior),
        "is_remote_friendly": int(is_remote_friendly),
        "is_llm_role": int(is_llm_role),
        "salary_tier":salary_tier,
    }])

    expected = list(model.feature_names_in_)
    missing = [c for c in expected if c not in new_data.columns]
    if missing:
        st.error(
            "The saved model was trained with columns this app does not have: "
            + ", ".join(missing)
            + ". Delete Ai_jobs_clean.pkl, run 'python train_salary_model.py' "
            "again, then restart the app."
        )
        st.stop()

    new_data = new_data[expected]
    salary = model.predict(new_data)[0]
    st.success(f"Estimated annual salary: ${salary:,.0f}")