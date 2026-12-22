"""Streamlit application for asking questions about news articles."""

import os
import time
import streamlit as st

from dotenv import load_dotenv

# LangChain components used for loading articles, splitting text, embedding,
# storing vectors, and retrieving answers with source citations.
from langchain_community.llms import OpenAI
from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

from langchain.chains import RetrievalQAWithSourcesChain
from langchain.text_splitter import RecursiveCharacterTextSplitter


# Load the OpenAI API key and any other configuration from a local .env file.
load_dotenv()

# Configure the Streamlit page and sidebar controls.
st.title("News Research Tool 📈")
st.sidebar.title("News Article URLs")

# Collect up to three article URLs from the sidebar.
urls = []
for i in range(3):
    url = st.sidebar.text_input(f"URL {i+1}")
    urls.append(url)

process_url_clicked = st.sidebar.button("Process URLs")

# Reserve an area for status messages shown while the article data is processed.
main_placeholder = st.empty()

# Configure the language model. Temperature 0.9 allows some variation while
# max_tokens limits the size of each generated answer.
llm = OpenAI(
    temperature=0.9,
    max_tokens=500,
    openai_api_key=os.getenv("OPENAI_API_KEY")
)

# OpenAI embeddings convert article text into vectors for similarity search.
embeddings = OpenAIEmbeddings()

# Store the local FAISS index in this directory so questions can be answered
# across Streamlit reruns without rebuilding it.
faiss_path = "faiss_store_openai"


# Run the document-loading and indexing pipeline only after the user submits URLs.
if process_url_clicked:

    # Ignore empty sidebar fields so the loader receives only valid URL entries.
    article_urls = [url.strip() for url in urls if url.strip()]

    if not article_urls:
        st.error("Please enter at least one news article URL.")
        st.stop()

    # Download each article and extract its readable text content.
    loader = UnstructuredURLLoader(urls=article_urls)

    main_placeholder.text("Data Loading...Started...✅✅✅")

    data = loader.load()

    # Split each article into appropriately sized chunks. Smaller chunks improve
    # retrieval relevance while preserving the surrounding article structure.
    text_splitter = RecursiveCharacterTextSplitter(
        separators=['\n\n', '\n', '.', ','],
        chunk_size=1000
    )

    main_placeholder.text("Text Splitter...Started...✅✅✅")

    docs = text_splitter.split_documents(data)

    # Convert document chunks to embeddings and build a searchable FAISS index.
    vectorstore_openai = FAISS.from_documents(docs, embeddings)

    main_placeholder.text("Embedding Vector Started Building...✅✅✅")

    # Give the status update enough time to be visible before saving.
    time.sleep(2)

    # Persist the index so the application can load and reuse it later.
    vectorstore_openai.save_local(faiss_path)

    main_placeholder.text("FAISS Index Saved Successfully ✅")


# Accept the user's natural-language question after article processing.
query = st.text_input("Question: ")

if query:

    # An index must exist before the retrieval chain can answer a question.
    if os.path.exists(faiss_path):

        # Reload the persisted vectors and allow deserialization of the trusted
        # local index created by this application.
        vectorstore = FAISS.load_local(
            faiss_path,
            embeddings,
            allow_dangerous_deserialization=True
        )

        # Retrieve relevant article chunks, send them to the LLM, and request
        # source attribution for the generated answer.
        chain = RetrievalQAWithSourcesChain.from_llm(
            llm=llm,
            retriever=vectorstore.as_retriever()
        )

        # Ask the chain the submitted question and keep only its output fields.
        result = chain(
            {"question": query},
            return_only_outputs=True
        )

        # Present the generated answer in the main Streamlit page.
        st.header("Answer")
        st.write(result["answer"])

        # Show each source returned by the chain on a separate line.
        sources = result.get("sources", "")

        if sources:
            st.subheader("Sources:")

            sources_list = sources.split("\n")

            for source in sources_list:
                st.write(source)

    else:
        st.error("Please process URLs first.")

