# rag_with_reranker1.py
import os
from typing import List
from pydantic import Field

from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    StorageContext,
    load_index_from_storage,
    Settings,
)
from llama_index.core.llms import (
    LLM, ChatMessage, ChatResponse, CompletionResponse, LLMMetadata
)
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core.prompts import PromptTemplate, SelectorPromptTemplate, PromptType
from llama_index.core.node_parser import SentenceSplitter
from openai import OpenAI
from sentence_transformers import CrossEncoder


def _auto_device():
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


class CustomOpenAI(LLM):
    model: str
    base_url: str = Field(default="http://localhost:8000/v1")

    def __init__(self, model: str, base_url: str):
        super().__init__(model=model, base_url=base_url)
        self._client = OpenAI(api_key="EMPTY", base_url=base_url)

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(
            context_window=4096,
            num_output=32,
            is_chat_model=True,
            model_name=self.model,
        )

    def chat(self, messages: List[ChatMessage], **kwargs) -> ChatResponse:
        messages_dict = [{"role": m.role.value, "content": m.content} for m in messages]
        res = self._client.chat.completions.create(
            model=self.model,
            messages=messages_dict
        )
        return ChatResponse(message=ChatMessage(role="assistant", content=res.choices[0].message.content))

    def complete(self, prompt: str, **kwargs) -> CompletionResponse:
        # For compatibility with openai>=1.0: fallback to chat completion
        res = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
        )
        return CompletionResponse(text=res.choices[0].message.content)


    def stream_complete(self, prompt: str, **kwargs):
        raise NotImplementedError()
    async def achat(self, messages: List[ChatMessage], **kwargs) -> ChatResponse:
        raise NotImplementedError()
    async def acomplete(self, prompt: str, **kwargs) -> CompletionResponse:
        raise NotImplementedError()
    async def astream_chat(self, messages: List[ChatMessage], **kwargs):
        raise NotImplementedError()
    async def astream_complete(self, prompt: str, **kwargs):
        raise NotImplementedError()
    def stream_chat(self, messages: List[ChatMessage], **kwargs):
        raise NotImplementedError()


class BGEReranker:
    def __init__(self, model_name="BAAI/bge-reranker-large", device: str | None = None):
        self.device = device or _auto_device()
        print(f"[Reranker] Using device: {self.device}")
        self.model = CrossEncoder(model_name, device=self.device)

    def rerank(self, query: str, docs: List[str], top_n: int = 20) -> List[str]:
        if not docs:
            return []
        pairs = [[query, doc] for doc in docs]
        scores = self.model.predict(pairs)
        sorted_indices = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)[:top_n]
        return [docs[i] for i in sorted_indices]


class RagLlamaIndex:
    def __init__(
        self,
        documents_path: str,
        embedding_model: str = "BAAI/bge-large-en-v1.5",
        vllm_server_url: str = "http://localhost:8000/v1",
        model_name: str = "qwen2.5-3b-instruct",
        use_reranker: bool = True,
        rerank_top_n: int = 5,          # After reranking, keep top-k = 5
        persist_dir: str = "./storage_triviaqa_cs512_ov20",  # New directory to avoid reusing old index
        retrieval_top_k: int = 50,      # Initial retrieval top-k = 50
        chunk_size: int = 512,          # chunk size = 512
        chunk_overlap: int = 20,        # overlap = 20
    ):
        print("==== Initializing RAG System ====")
        print("Step 1: Loading documents...")
        self.documents = SimpleDirectoryReader(documents_path).load_data()
        print(f"Step 2: Documents loaded: {len(self.documents)}")

        print("Step 3: Setting LLM via OpenAI-compatible interface...")
        Settings.llm = CustomOpenAI(model=model_name, base_url=vllm_server_url)
        print("Step 4: LLM set")

        print("Step 5: Loading embedding model & node parser...")
        Settings.embed_model = HuggingFaceEmbedding(model_name=embedding_model, device=_auto_device())
        # Set sentence splitter: 512 / 20
        Settings.node_parser = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        print(f"Step 6: Embedding loaded: {embedding_model}; chunk_size={chunk_size}, overlap={chunk_overlap}")

        self.persist_dir = persist_dir
        if os.path.exists(self.persist_dir):
            print("Loading existing index from disk...")
            storage_context = StorageContext.from_defaults(persist_dir=self.persist_dir)
            self.index = load_index_from_storage(storage_context)
        else:
            print("Building and saving new index to disk...")
            self.index = VectorStoreIndex.from_documents(self.documents)
            self.index.storage_context.persist(persist_dir=self.persist_dir)

        # Prompt template (option 1)
        # self.prompt_template = (
        #     "<think>\n"
        #     "You are given the following context information:\n"
        #     "---------------------\n"
        #     "{context_str}\n"
        #     "---------------------\n"
        #     "Answer the question based **only** on the given context. "
        #     "Do not use prior knowledge.\n"
        #     "If the answer is not in the context, say \"I don't know.\"\n"
        #     "Question: {query_str}\n"
        #     "Answer:"
        #     "\n</think>"
        # )

        # Prompt template (option 2)
        self.prompt_template = (
            "<think>\n"
            "You are given the following context information:\n"
            "---------------------\n"
            "{context_str}\n"
            "---------------------\n"
            "Answer the question based **only** on the given context.\n"
            "Give ONLY the exact short answer, without explanation or extra words.\n"
            "If the answer is not in the context, reply exactly: I don't know.\n"
            "Question: {query_str}\n"
            "Answer:"
            "\n</think>"
        )

        self.prompter = SelectorPromptTemplate(
            default_template=PromptTemplate(self.prompt_template, prompt_type=PromptType.QUESTION_ANSWER)
        )

        # Initial retrieval top-k = 100
        self.query_engine = self.index.as_query_engine(
            similarity_top_k=retrieval_top_k,
            text_qa_template=self.prompter,
        )
        print(f"Step 7: Query engine ready (retrieval_top_k={retrieval_top_k})")

        self.use_reranker = use_reranker
        self.rerank_top_n = rerank_top_n
        if self.use_reranker:
            print("Step 8: Loading BGE Reranker...")
            self.reranker = BGEReranker()
            print(f"Step 9: Reranker loaded (rerank_top_n={self.rerank_top_n})")

    def query(self, query_str: str):

        nodes = self.query_engine.retrieve(query_str)
        texts = [node.text for node in nodes]

        if self.use_reranker and texts:
            reranked_texts = self.reranker.rerank(query_str, texts, top_n=self.rerank_top_n)
            from llama_index.core.schema import TextNode, NodeWithScore
            nodes = [NodeWithScore(node=TextNode(text=t), score=1.0) for t in reranked_texts]

        # Generate the final response
        response = self.query_engine.synthesize(query_str, nodes)
        return response
