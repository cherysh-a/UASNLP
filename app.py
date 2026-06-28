import streamlit as st
import logic

st.set_page_config(page_title="NLP Auto-Quiz Generator", layout="centered")

st.markdown("""
<style>
/* Teks judul profesional, rapi, dan proporsional */
.pro-title {
    font-size: 2.2rem;
    font-weight: 700;
    color: #38BDF8; 
    margin-bottom: 5px;
    letter-spacing: -0.5px;
}

.pro-subtitle {
    font-size: 1rem;
    color: #94A3B8;
    margin-bottom: 25px;
}

/* Tombol minimalis dan profesional */
div.stButton > button:first-child {
    background-color: #38BDF8;
    color: #0B0F19;
    border: none;
    border-radius: 4px; /* Sudut lebih tegas/kotak */
    font-weight: 600;
    padding: 0.5rem 1.5rem;
    transition: all 0.2s ease;
}

div.stButton > button:first-child:hover {
    background-color: #7DD3FC; 
    color: #0B0F19;
    box-shadow: 0 2px 6px rgba(56, 189, 248, 0.2);
}

/* Kustomisasi metrik evaluasi agar lebih rapi */
div[data-testid="stMetricValue"] {
    color: #38BDF8;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="pro-title">NLP Auto-Quiz Generator</div>', unsafe_allow_html=True)
st.markdown('<div class="pro-subtitle">System for automated question generation and scoring based on Named Entity Recognition (NER).</div>', unsafe_allow_html=True)

context_text = st.text_area("Source Text", placeholder="Enter the context or story here...", height=200)

if st.button("Generate Quiz"):
    if context_text:
        with st.spinner('Analyzing text and generating questions...'):
            questions = logic.generate_answer_key(context_text)
            st.session_state['questions'] = questions
            st.success(f"Successfully generated {len(questions)} questions.")

if 'questions' in st.session_state:
    questions = st.session_state['questions']
    user_answers = []
    
    st.markdown("---")
    st.markdown("### Questionnaire")
    for i, q in enumerate(questions):
        ans = st.text_input(f"Question {i+1}: {q['question']}", key=f"q_{i}")
        user_answers.append(ans)
        
    st.write("") 
    if st.button("Submit and Evaluate"):
        with st.spinner('Evaluating responses...'):
            quiz_result = logic.evaluate_quiz(questions, user_answers)
            
            st.markdown("---")
            st.markdown("### Evaluation Results")
            
            col1, col2, col3 = st.columns(3)
            col1.metric("Total Questions", quiz_result['total'])
            col2.metric("Correct Answers", quiz_result['correct'])
            col3.metric("Final Score", f"{quiz_result['score_pct']}%")
            
            st.write("")
            for r in quiz_result['results']:
                status = "Correct" if r['is_correct'] else "Incorrect"
                with st.expander(f"Question {r['no']}: {r['question']} - {status}"):
                    st.write(f"**User Response:** {r['user_ans']}")
                    st.write(f"**Answer Key:** {r['correct_ans']}")
                    st.caption(f"NER Type: {r['correct_ner']} | Similarity Score: {r['similarity']}")