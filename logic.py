import streamlit as st
import pickle
import spacy
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# use cache, so don't need to load it for sec time
@st.cache_resource
def load_models():
    # Load spacy
    nlp_model = spacy.load("en_core_web_sm")
    # Load model klasifikasi NER (SVM)
    classifier_model = pickle.load(open("model/model.pkl", "rb"))
    return nlp_model, classifier_model

nlp, ner_model = load_models()

NER_PRIORITY = {
    "PERSON": 1, "NORP": 2,     "ORG": 3,
    "GPE"   : 4, "LOC" : 5,     "FAC": 6,
    "DATE"  : 7, "TIME": 8, "CARDINAL": 9,
    "MONEY" : 10, "QUANTITY": 11
}

NER_TO_QWORD = {
    "PERSON"  : "Who",
    "NORP"    : "Who",
    "ORG"     : "What organization",
    "GPE"     : "Where",
    "LOC"     : "Where",
    "FAC"     : "Where",
    "DATE"    : "When",
    "TIME"    : "When",
    "CARDINAL": "How many",
    "MONEY"   : "How much",
    "QUANTITY": "How much",
}

def split_paragraphs(text):
    return [p.strip() for p in text.split("\n") if len(p.strip()) > 30]

def extract_candidates(paragraph):
    doc  = nlp(paragraph)
    seen = set()
    candidates = []

    for ent in doc.ents:
        if ent.label_ not in NER_PRIORITY:
            continue
        if ent.text.lower() in seen:
            continue
        if ent.label_ in ["CARDINAL", "ORDINAL"] and len(ent.text.split()) == 1:
            continue
        seen.add(ent.text.lower())
        candidates.append({
            "answer"  : ent.text,
            "ner_type": ent.label_,
            "priority": NER_PRIORITY[ent.label_],
            "qword"   : NER_TO_QWORD.get(ent.label_, "What")
        })

    return sorted(candidates, key=lambda x: x["priority"])[:3]

def to_base_form(sentence):
    doc    = nlp(sentence)
    result = []
    for token in doc:
        if token.pos_ == "VERB" and token.tag_ == "VBD":
            result.append(token.lemma_)
        else:
            result.append(token.text)
    return " ".join(result)

def form_question(sentence, answer, qword):
    sentence = re.sub(r"^(One day|Once|Long ago|At that time|In those days)[,\s]+", "", sentence, flags=re.IGNORECASE).strip()
    sentence = to_base_form(sentence)
    blanked = sentence.replace(answer, "").strip()
    blanked = re.sub(r"\s+", " ", blanked)
    blanked = re.sub(r"^[,\.]\s*", "", blanked).strip()
    blanked = blanked.rstrip(".")

    if qword == "Who":
        return f"Who {blanked}?"
    elif qword == "Where":
        blanked = re.sub(r"\s+in\s*$|\s+at\s*$|\s+to\s*$", "", blanked).strip()
        return f"Where did {blanked}?"
    elif qword == "When":
        blanked = re.sub(r"\s+in\s*$|\s+at\s*$|\s+on\s*$", "", blanked).strip()
        return f"When did {blanked}?"
    elif qword == "What organization":
        return f"What organization {blanked}?"
    elif qword == "How many":
        return f"How many {blanked}?"
    elif qword == "How much":
        return f"How much {blanked}?"
    return f"What {blanked}?"

def generate_answer_key(passage):
    paragraphs   = split_paragraphs(passage)
    result       = []
    used_answers = set()

    for i, para in enumerate(paragraphs):
        candidates  = extract_candidates(para)
        used_qwords = set()
        doc         = nlp(para)
        sentences   = [s.text.strip() for s in doc.sents]

        for c in candidates:
            if c["qword"] in used_qwords:
                continue
            if c["answer"].lower() in used_answers:
                continue

            source = next(
                (s for s in sentences if c["answer"].lower() in s.lower()),
                sentences[0]
            )

            question = form_question(source, c["answer"], c["qword"])

            result.append({
                "paragraph_index": i + 1,
                "paragraph"      : para,
                "question"       : question,
                "answer"         : c["answer"],
                "ner_type"       : c["ner_type"]
            })
            used_qwords.add(c["qword"])
            used_answers.add(c["answer"].lower())

    return result

def evaluate_answer(user_answer: str, correct_answer: str) -> dict:
    if not user_answer or not user_answer.strip():
        return {
            'is_correct': False, 'score': 0.0, 'similarity': 0.0,
            'user_ner': 'EMPTY',
            'correct_ner': ner_model.predict([correct_answer])[0],
            'ner_match': False
        }

    user_ner    = ner_model.predict([user_answer])[0]
    correct_ner = ner_model.predict([correct_answer])[0]
    ner_match   = (user_ner == correct_ner)

    tfidf   = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    vectors = tfidf.fit_transform([
        user_answer.lower().strip(),
        correct_answer.lower().strip()
    ])
    similarity = float(cosine_similarity(vectors[0], vectors[1])[0][0])

    score = similarity
    if ner_match:
        score = max(score, 0.5)
    score = round(score, 4)

    is_correct = ner_match or (similarity >= 0.5)

    return {
        'is_correct':  is_correct,
        'score':       score,
        'similarity':  round(similarity, 4),
        'user_ner':    user_ner,
        'correct_ner': correct_ner,
        'ner_match':   ner_match,
    }

def evaluate_quiz(questions: list, user_answers: list) -> dict:
    results = []
    for i, (q, user_ans) in enumerate(zip(questions, user_answers)):
        correct_ans = q.get('answer', '')
        eval_result = evaluate_answer(user_ans, correct_ans)
        results.append({
            'no':          i + 1,
            'question':    q.get('question', ''),
            'correct_ans': correct_ans,
            'user_ans':    user_ans,
            'ner_type':    q.get('ner_type', ''),
            **eval_result
        })

    correct_count = sum(1 for r in results if r['is_correct'])
    avg_score     = float(np.mean([r['score'] for r in results])) if results else 0.0

    return {
        'results':   results,
        'total':     len(results),
        'correct':   correct_count,
        'score_pct': round(correct_count / len(results) * 100, 1) if results else 0,
        'avg_score': round(avg_score, 4),
    }