from jiwer import wer
from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer("all-MiniLM-L6-v2")

def compute_wer(reference, hypothesis):
    return wer(reference, hypothesis)

def semantic_similarity(reference, hypothesis):

    emb1 = model.encode(reference, convert_to_tensor=True)
    emb2 = model.encode(hypothesis, convert_to_tensor=True)

    score = util.cos_sim(emb1, emb2)

    return float(score)

def hallucination_rate(reference, response):

    similarity = semantic_similarity(reference, response)

    if similarity < 0.4:
        return 1
    else:
        return 0
