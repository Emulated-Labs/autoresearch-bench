import gradio as gr

def classify(text):
    return text

def summarize(text):
    return text

def embed(texts):
    return [[len(text) for text in texts]]

with gr.Blocks() as demo:
    text = gr.Textbox()
    out = gr.Textbox()
    gr.Button("Classify").click(classify, text, out, concurrency_id="model", concurrency_limit=2, api_name="classify")
    gr.Button("Summarize").click(summarize, text, out, concurrency_id="model", concurrency_limit=2, api_name="summarize")
    gr.Button("Embed").click(embed, text, out, batch=True, max_batch_size=4, api_name="embed")

demo.queue(default_concurrency_limit=1, max_size=11)
