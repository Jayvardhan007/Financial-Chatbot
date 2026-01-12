from langchain_core.documents import Document
import os
from dotenv import load_dotenv
from groq import Groq
import httpx
from typing import List, Dict

load_dotenv()

class FinancialAdvisor:
    def __init__(self, model_name="mistral-saba-24b"):
        try:
            self.client = Groq(
                api_key=os.getenv("GROQ_API_KEY"),
                http_client=httpx.Client(verify=False)  # Disable SSL verification
            )
            self.model_name = model_name
            self.conversation_history: List[Dict] = []
            self.max_history = 6
            # self.last_topic = None
        except Exception as e:
            raise RuntimeError(f"Failed to initialize Groq client: {str(e)}")

    def generate_response(self, question: str, documents: List[Document]) -> str:
        if not documents:
            return "No relevant financial information found. Please check official sources or upload related documents."

        # if self.last_topic and ("it" in question.lower() or "they" in question.lower()):
        #     question = f"{question} (referring to {self.last_topic})"

        formatted_docs = "\n\n".join(
            f"Source: {doc.metadata.get('source', 'Document')}\n"
            f"Content: {doc.page_content}\n"
            for doc in documents
        )

        # history = "\n".join(
        #     f"{'User' if msg['role'] == 'user' else 'Advisor'}: {msg['content']}"
        #     for msg in self.chat_history[-4:]    # Last two exchanges
        # )
        
        messages = [
            {
                "role": "system",
                "content": """You are a certified financial advisor. Follow these rules:
                1. Maintain conversation context
                2. Use previous messages to understand references like 'it' or 'they'
                3. Accurate advice based ONLY on provided documents
                4. Conservative recommendations
                5. Always keep track of user's last topic and refer to it in follow-up queries
                6. If the question is unrelated to finance, do not answer
                7. "I couldn't verify this" when unsure
                """
            }
        ]

        messages.extend(self.conversation_history[-self.max_history:])

        messages.extend([
            {
                "role": "user",
                "content": f"""DOCUMENTS:
                {formatted_docs}

                QUESTION:
                {question}
                """
            }
        ])

        try:
            response = self.client.chat.completions.create(
                messages = messages,
                model = self.model_name,
                temperature = 0.4,
                max_tokens = 1024,
                top_p = 0.9
            )

            response_content = response.choices[0].message.content
            self._update_chat_history(question, response_content)
            return response_content
        
        except Exception as e:
            return f"API Error: {str(e)}" 

    def _update_chat_history(self, question: str, response: str):
        self.conversation_history.extend([
            {"role": "user", "content": question},
            {"role": "assistant", "content": response}
        ])

        if len(self.conversation_history) > self.max_history:
            self.conversation_history = self.conversation_history[-self.max_history:]