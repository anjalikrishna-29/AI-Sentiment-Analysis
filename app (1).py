import gradio as gr
from transformers import pipeline

# safer sentiment model (more stable than emotion one)
classifier = pipeline(
    "sentiment-analysis"
)

def analyze(text):
    if not text.strip():
        return "Enter text"

    result = classifier(text)[0]

    label = result["label"]
    score = round(result["score"] * 100, 2)

    return f"{label} ({score}%)"

demo = gr.Interface(
    fn=analyze,
    inputs=gr.Textbox(lines=4, placeholder="Enter text..."),
    outputs="text",
    title="AI Sentiment Analyzer"
)

demo.launch()