import streamlit as st
from retriever import DocumentRetriever
from llm_pipeline import FinancialAdvisor
import os
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="Financial Chatbot", layout="centered")
st.title("Financial Advisory Chatbot")

retriever = DocumentRetriever()
advisor = FinancialAdvisor()

if "advisor" not in st.session_state:
   st.session_state.advisor = FinancialAdvisor(model_name="mistral-saba-24b")

if "messages" not in st.session_state:
   st.session_state.messages = []

with st.sidebar:   
   st.header("Upload Documents")
   uploaded_file = st.file_uploader(
      "Upload financial documents (PDF/DOCX)", 
      type=["pdf", "docx"],
      accept_multiple_files=False
   )

   if uploaded_file:
    try:
      os.makedirs("./data", exist_ok=True)
      file_path = os.path.join("./data", uploaded_file.name)
      with open(file_path, "wb") as f:
         f.write(uploaded_file.getbuffer())
      st.success("File uploaded successfully!")
    except Exception as e:
      st.error(f"Upload failed: {str(e)}") 
    
   if st.button("Clear Chat History"):
      st.session_state.messages = []
      st.success("History cleared!")

# if st.sidebar.button("Clear All Vector Data"):
#     if retriever.clear_cache():
#         st.sidebar.success("Vector cache cleared successfully!")
#     else:
#         st.sidebar.error("Failed to clear cache")

for message in st.session_state.messages:
   with st.chat_message(message["role"]):
      st.markdown(message["content"])

if prompt := st.chat_input("Ask a financial question:"):
   st.session_state.messages.append(
      {
        "role": "user",
        "content": prompt   
      }
    )
   
   with st.spinner("Analyzing documents..."):
      try:
         docs = retriever.get_relevant_docs(prompt, k=3)

         if not docs:
            st.warning("no relevant documents found!")
            st.stop()

         response = st.session_state.advisor.generate_response(prompt, docs)

         st.session_state.messages.append(
          {
            "role": "assistant",
            "content": response  
          }
        )
         
         st.rerun()

      except Exception as e:
         st.error(f"Error: {str(e)}")