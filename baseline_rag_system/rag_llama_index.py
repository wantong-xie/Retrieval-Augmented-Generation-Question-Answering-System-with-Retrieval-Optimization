import os
import openai
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.core.llms import LLM, ChatMessage, ChatResponse, CompletionResponse, LLMMetadata



from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core.prompts import PromptTemplate, SelectorPromptTemplate, PromptType

from pydantic import Field
from typing import List
from openai import OpenAI

class CustomOpenAI(LLM):
    model: str
    base_url: str = Field(default="http://localhost:8000/v1")

    
    def __init__(self, model: str, base_url: str):
        super().__init__(model=model, base_url=base_url)
        self._client = OpenAI(api_key="EMPTY", base_url=base_url)


    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(
            context_window=8192,
            num_output=512,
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
        res = openai.Completion.create(model=self.model, prompt=prompt)
        return CompletionResponse(text=res["choices"][0]["text"])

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

class RagLlamaIndex:
    def __init__(self,
                 documents_path: str,
                 embedding_model: str = "BAAI/bge-base-en-v1.5",
                 vllm_server_url: str = "http://localhost:8000/v1",
                 model_name: str = "qwen2.5-3b-instruct",
                 use_reranker: bool = False):

        print("==== Initializing RAG System ====")
        print("Step 1: Loading documents...")
        self.documents = SimpleDirectoryReader(documents_path).load_data()
        print("Step 2: Documents loaded")

        print("Step 3: Setting LLM via OpenAI-compatible interface...")
        Settings.llm = CustomOpenAI(model=model_name, base_url=vllm_server_url)
        print("Step 4: LLM set")

        print("Step 5: Loading embedding model...")
        Settings.embed_model = HuggingFaceEmbedding(model_name=embedding_model, device="cuda")
        print("Step 6: Embedding model loaded")

        print("Step 7: Building index...")
        self.index = VectorStoreIndex.from_documents(self.documents)
        self.query_engine = self.index.as_query_engine()
        print("Step 8: Index built")

        self.prompt_template = (
            "You are given the following context information:\n"
            "---------------------\n"
            "{context_str}\n"
            "---------------------\n"
            "Answer the question based **only** on the given context. "
            "Do not use prior knowledge.\n"
            "If the answer is not in the context, say \"I don't know.\"\n"
            "Question: {query_str}\n"
            "Answer:"
        )

        self.prompter = SelectorPromptTemplate(default_template=PromptTemplate(
            self.prompt_template, prompt_type=PromptType.QUESTION_ANSWER
        ))

    def query(self, query_str: str):
        self.query_engine._get_prompt_modules()["response_synthesizer"].update_prompts(
            {"text_qa_template": self.prompter}
        )
        response = self.query_engine.query(query_str)
        return response
