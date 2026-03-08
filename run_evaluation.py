from pipeline.evaluator import evaluate
AUDIO_FILE = "data/test.wav"
with open("data/ground_truth.txt") as f:
    ground_truth = f.read().strip()

result = evaluate(AUDIO_FILE, ground_truth)

print("\nEvaluation Results\n")
print(result)
import json

with open("reports/result.json", "w") as f:
    json.dump(result, f, indent=4)
