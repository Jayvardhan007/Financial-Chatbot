import os
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
import shutil

class DocumentRetriever:

    _vectorstore = None

    def __init__(self):
        self.data_dir = "./data"
        self.embeddings_dir = "./embeddings"
        self.embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    def clear_cache(self):
        if os.path.exists(self.embeddings_dir):
            shutil.rmtree(self.embeddings_dir)
        os.makedirs(self.embeddings_dir, exist_ok=True)
        DocumentRetriever._vectorstore = None

    def load_vectorstore(self):
        if DocumentRetriever._vectorstore is not None:
            return DocumentRetriever._vectorstore

        if os.path.exists(f"{self.embeddings_dir}/chroma-collections.parquet"):
            DocumentRetriever._vectorstore = Chroma(persist_directory=self.embeddings_dir, embedding_function=self.embeddings)
        else:
            DocumentRetriever._vectorstore = self._process_docs()

        return DocumentRetriever._vectorstore

    def _process_docs(self):
        documents = []
        for file in os.listdir(self.data_dir):
            try:
                path = os.path.join(self.data_dir, file)
                if file.endswith(".pdf"):
                    documents.extend(PyPDFLoader(path).load())
                elif file.endswith(".docx"):
                    documents.extend(Docx2txtLoader(path).load())
            except Exception as e:
                print(f"Skipped {file}: {str(e)}")

        if not documents:
            raise ValueError("No valid documents found in the data directory.")

        splits = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100).split_documents(documents)

        return Chroma.from_documents(splits, self.embeddings, persist_directory=self.embeddings_dir)

    def get_relevant_docs(self, query, k=3):
        try:
            vectorstore = self.load_vectorstore()
            return vectorstore.similarity_search(query, k=k)
        except Exception as e:
            print(f"Error retrieving documents: {e}")
            return []