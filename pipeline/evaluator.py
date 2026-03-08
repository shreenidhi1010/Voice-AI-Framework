import json

from pipeline.transcribe import transcribe_audio
from pipeline.llm_response import get_llm_response
from pipeline.metrics import compute_wer, semantic_similarity, hallucination_rate


def evaluate(audio_path, ground_truth):

    transcription_result = transcribe_audio(audio_path)

    transcript = transcription_result["text"]
    latency = transcription_result["latency"]

    llm_output = get_llm_response(transcript)

    wer_score = compute_wer(ground_truth, transcript)

    semantic_score = semantic_similarity(ground_truth, transcript)

    hallucination = hallucination_rate(ground_truth, llm_output)

    report = {
        "transcription": transcript,
        "latency_seconds": latency,
        "metrics": {
            "WER": wer_score,
            "semantic_similarity": semantic_score,
            "hallucination_rate": hallucination
        },
        "llm_response": llm_output
    }

    with open("reports/evaluation.json", "w") as f:
        json.dump(report, f, indent=4)

    return report
