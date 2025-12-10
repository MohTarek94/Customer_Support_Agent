import os
import chromadb
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


class CustomerSupportAgent:
    def __init__(self):
        self.embedding_model = "text-embedding-3-small"
        self.llm_model = "gpt-3.5-turbo"
        self.knowledge_base = self._create_knowledge_base()
        self.vector_db = self._initialize_vector_db()

    def _create_knowledge_base(self):
        return [
            # Products
            {
                "text": "Product: UltraPhone X | Price: $799 | Features: 6.5\" OLED display, 128GB storage, 12MP camera, Face Recognition | Colors: Black, Silver, Blue | Availability: In stock | Warranty: 1-year limited warranty",
                "category": "product"},
            # Policies (abbreviated for example)
            {
                "text": "Shipping Policy: Standard shipping (3-5 days) $4.99, Express (1-2 days) $12.99 | Free shipping on orders over $50 | No PO boxes",
                "category": "policy"},
            # Add all other products and policies...
        ]

    def _initialize_vector_db(self):
        chroma_client = chromadb.Client()
        collection = chroma_client.create_collection(name="knowledge_base")

        # Add documents to vector DB
        for idx, doc in enumerate(self.knowledge_base):
            # Generate embedding using the same model as retrieval
            embedding = self._get_embedding(doc["text"])
            collection.add(
                documents=[doc["text"]],
                embeddings=[embedding],
                metadatas=[{"category": doc["category"]}],
                ids=[str(idx)]
            )
        return collection

    def _get_embedding(self, text):
        return client.embeddings.create(
            input=[text], model=self.embedding_model
        ).data[0].embedding

    def retrieve_info(self, query):
        query_embedding = self._get_embedding(query)
        results = self.vector_db.query(
            query_embeddings=[query_embedding],
            n_results=3
        )
        return [doc for doc in results['documents'][0]]

    def generate_response(self, query):
        context = self.retrieve_info(query)
        prompt = f"""Answer the customer question using ONLY this context:
        {context}

        Question: {query}
        Answer:"""

        response = client.chat.completions.create(
            model=self.llm_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1
        )
        return response.choices[0].message.content

    def run_cli(self):
        print("Customer Support Agent: How can I help you today?")
        while True:
            query = input("\nCustomer: ")
            if query.lower() in ["exit", "quit"]:
                break
            response = self.generate_response(query)
            print(f"\nAgent: {response}")


if __name__ == "__main__":
    agent = CustomerSupportAgent()
    agent.run_cli()