import os
import streamlit as st
from dotenv import load_dotenv

from pypdf import PdfReader
from sklearn.metrics.pairwise import cosine_similarity

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI


# --------------------------------------------------
# ENV SETUP (ONLY GEMINI USES API KEY)
# --------------------------------------------------
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY not found in .env file")


# --------------------------------------------------
# LOAD LOCAL EMBEDDINGS 
# --------------------------------------------------
@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

embeddings = load_embeddings()


# --------------------------------------------------
# PDF → TEXT (RESUME)
# --------------------------------------------------
def read_resume(pdf_file):
    reader = PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text
    return text


# --------------------------------------------------
# MATCH SCORE (COSINE SIMILARITY)
# --------------------------------------------------
def calculate_match_score(resume_text, job_description):
    resume_vector = embeddings.embed_query(resume_text)
    job_vector = embeddings.embed_query(job_description)

    score = cosine_similarity(
        [resume_vector],
        [job_vector]
    )[0][0]

    return round(score * 100, 2)


# --------------------------------------------------
# GEMINI PROMPT + LLM
# --------------------------------------------------
def get_gemini_llm():
    prompt_template = """
You are an AI Resume Analyzer.

Analyze the resume based ONLY on the provided resume text
and compare it with the job description.

Instructions:
1. Answer strictly in bullet points.
2. Each bullet must be concise (max 80 words).
3. Mention missing information clearly.

Resume:
{resume}

Job Description:
{job_description}

Provide:
- Resume Match Summary
- Strengths
- Weaknesses
- Missing Skills
- Improvement Suggestions
- ATS Optimization Tips
"""

    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["resume", "job_description"]
    )

    llm = ChatGoogleGenerativeAI(
        model="models/gemini-2.5-flash",
        temperature=0.3
    )

    return prompt, llm


# --------------------------------------------------
# GEMINI ANALYSIS
# --------------------------------------------------
def analyze_with_gemini(resume_text, job_description):
    prompt, llm = get_gemini_llm()

    final_prompt = prompt.format(
        resume=resume_text,
        job_description=job_description
    )

    response = llm.invoke(final_prompt)
    return response.content


# --------------------------------------------------
# STREAMLIT APP
# --------------------------------------------------
def main():
    st.set_page_config(page_title="AI Resume Analyzer ")
    st.header("🤖 AI Resume Analyzer")

    resume_file = st.file_uploader(
        "📄 Upload Resume (PDF)",
        type=["pdf"]
    )

    job_description = st.text_area(
        "📝 Paste Job Description",
        height=250
    )

    if st.button("🔍 Analyze Resume"):
        if not resume_file or not job_description:
            st.warning("Please upload a resume and paste the job description.")
            return

        with st.spinner("Analyzing resume..."):
            resume_text = read_resume(resume_file)

            match_score = calculate_match_score(
                resume_text,
                job_description
            )

            gemini_feedback = analyze_with_gemini(
                resume_text,
                job_description
            )

        st.success("Analysis Complete ✅")

        # MATCH SCORE
        st.metric("📊 Resume Match Score", f"{match_score}%")
        st.progress(min(int(match_score), 100))

        # GEMINI FEEDBACK
        st.subheader("🧠 AI Resume Feedback")
        st.write(gemini_feedback)


if __name__ == "__main__":
    main()
