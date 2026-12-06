"""Deploy the original Mammal Explorer HTML on Streamlit Community Cloud."""
import streamlit as st
from website_source import original_html

st.set_page_config(page_title="Mammal Explorer", layout="wide")
st.markdown("""<style>
.block-container {max-width: none; padding: 0 0 1rem;}
</style>""", unsafe_allow_html=True)
st.iframe(original_html(), height="content", width="stretch", alt="Mammal Explorer interactive wildlife dashboard")
