import os
import time
import streamlit as st

from dotenv import load_dotenv

from langchain_community.llms import OpenAI
from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

from langchain.chains import RetrievalQAWithSourcesChain
from langchain.text_splitter import RecursiveCharacterTextSplitter


# Load environment variables
load_dotenv()

# Streamlit UI
st.title("News Research Tool 📈")
st.sidebar.title("News Article URLs")

# Collect URLs
urls = []
for i in range(3):
    url = st.sidebar.text_input(f"URL {i+1}")
    urls.append(url)

process_url_clicked = st.sidebar.button("Process URLs")

main_placeholder = st.empty()

# LLM
llm = OpenAI(temperature=0.9, max_tokens=500,openai_api_key=os.getenv("OPENAI_API_KEY"))

# Embeddings
embeddings = OpenAIEmbeddings()

# Folder name for FAISS storage
faiss_path = "faiss_store_openai"


# Process URLs
if process_url_clicked:

    # Load data
    loader = UnstructuredURLLoader(urls=urls)

    main_placeholder.text("Data Loading...Started...✅✅✅")

    data = loader.load()

    # Split text
    text_splitter = RecursiveCharacterTextSplitter(
        separators=['\n\n', '\n', '.', ','],
        chunk_size=1000
    )

    main_placeholder.text("Text Splitter...Started...✅✅✅")

    docs = text_splitter.split_documents(data)

    # Create FAISS index
    vectorstore_openai = FAISS.from_documents(docs, embeddings)

    main_placeholder.text("Embedding Vector Started Building...✅✅✅")

    time.sleep(2)

    # Save FAISS index locally
    vectorstore_openai.save_local(faiss_path)

    main_placeholder.text("FAISS Index Saved Successfully ✅")


# Question Input
query = st.text_input("Question: ")

if query:

    if os.path.exists(faiss_path):

        # Load FAISS index
        vectorstore = FAISS.load_local(
            faiss_path,
            embeddings,
            allow_dangerous_deserialization=True
        )

        # Create retrieval chain
        chain = RetrievalQAWithSourcesChain.from_llm(
            llm=llm,
            retriever=vectorstore.as_retriever()
        )

        # Get result
        result = chain(
            {"question": query},
            return_only_outputs=True
        )

        # Display Answer
        st.header("Answer")
        st.write(result["answer"])

        # Display Sources
        sources = result.get("sources", "")

        if sources:
            st.subheader("Sources:")

            sources_list = sources.split("\n")

            for source in sources_list:
                st.write(source)

    else:
        st.error("Please process URLs first.")

