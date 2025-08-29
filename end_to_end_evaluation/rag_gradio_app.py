import os
os.environ["GRADIO_TEMP_DIR"] = "./tmp"

import gradio as gr
from rag_with_reranker1 import RagLlamaIndex

# ---------- Initialize two RAG instances at startup ----------
RAGS = {
    "triviaqa": RagLlamaIndex(
        documents_path="./docs_triviaqa",
        use_reranker=True,
        persist_dir="./storage_triviaqa_cs256_ov20",
        retrieval_top_k=30,
        rerank_top_n=7,
        chunk_size=256,
        chunk_overlap=20,
    ),
    "fiqa": RagLlamaIndex(
        documents_path="./docs_fiqa",
        use_reranker=True,
        persist_dir="./storage_fiqa_cs256_ov20",
        retrieval_top_k=30,
        rerank_top_n=7,
        chunk_size=256,
        chunk_overlap=20,
    ),
}

def rag_chat(query: str, dataset_key: str):
    """Call the corresponding RAG engine based on the selected dataset"""
    query = (query or "").strip()
    if not query:
        return "Please enter a question."
    try:
        rag = RAGS.get(dataset_key, RAGS["triviaqa"])
        answer = rag.query(query)
        return str(answer)
    except Exception as e:
        return f"Error: {e}"

def set_dataset(to_key: str):
    """Switch the current dataset and return both display label and state value"""
    label = "TriviaQA" if to_key == "triviaqa" else "FiQA"
    return f"**Current dataset:** {label}", to_key


# ---------- Gradio UI ----------
CUSTOM_CSS = """
body {
    background-color: #f0f8ff !important; /* AliceBlue background */
}
.custom-btn, .switch-btn {
    background-color: #87CEFA !important; /* LightSkyBlue */
    color: white !important;
    border: none !important;
    font-weight: bold;
    padding: 10px 20px;
    border-radius: 8px;
}
.custom-btn:hover, .switch-btn:hover {
    background-color: #5dade2 !important; /* Slightly darker on hover */
}
h1, h2, h3, .gr-markdown {
    color: #1E90FF !important; /* DodgerBlue text */
}
.center-wrap { max-width: 900px; margin: 0 auto; }
.center-title { text-align: center; } /* Add this class for centering */
"""

with gr.Blocks(title="RAG QA System (TriviaQA & FiQA)", css=CUSTOM_CSS) as demo:
    # Use elem_classes="center-title" to center the markdown title
    gr.Markdown("## RAG-based Question Answering System", elem_classes="center-title")

    # State variable for currently selected dataset (default: triviaqa)
    current_dataset = gr.State("triviaqa")

    with gr.Column(elem_classes="center-wrap"):
        # Dataset switching section: two buttons
        gr.Markdown("**Switch Dataset**")
        with gr.Row():
            btn_trivia = gr.Button("Use TriviaQA", elem_classes="switch-btn")
            btn_fiqa = gr.Button("Use FiQA", elem_classes="switch-btn")

        # Show currently selected dataset
        ds_label = gr.Markdown("**Current dataset:** TriviaQA")

        # QA section
        user_input = gr.Textbox(
            label="Enter your question",
            placeholder="Type your question here...",
        )
        submit_btn = gr.Button("Get Answer", elem_classes="custom-btn")
        output_box = gr.Textbox(label="System Answer", lines=6)

    # Button events: switch dataset
    btn_trivia.click(
        fn=lambda: set_dataset(to_key="triviaqa"),
        inputs=[],
        outputs=[ds_label, current_dataset],
    )
    btn_fiqa.click(
        fn=lambda: set_dataset(to_key="fiqa"),
        inputs=[],
        outputs=[ds_label, current_dataset],
    )

    # Submit question: use the currently selected dataset
    submit_btn.click(
        fn=rag_chat,
        inputs=[user_input, current_dataset],
        outputs=[output_box],
        api_name="rag_query"
    )

# Launch the app
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
