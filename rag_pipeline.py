import os
import fitz  
from langchain_community.llms import HuggingFacePipeline
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain_community.vectorstores import FAISS
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline


class RAGPipeline:
    def __init__(self, vectorstore_dir='vectorstores'):
        self.vectorstore_dir = vectorstore_dir
        os.makedirs(self.vectorstore_dir, exist_ok=True)
        self.embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.vectorstore = None
        self.qa_chain = None
        self.current_index_name = None
    
    def extract_text_from_pdf(self, pdf_path):
        doc = fitz.open(pdf_path)
        lines = []
        for page in doc:
            text = page.get_text()
            lines.extend([line for line in text.split('\n') if line.strip()])
        return lines

    def load_pdf(self, pdf_path):
        """Main method to process a new PDF file"""
        lines = self.extract_text_from_pdf(pdf_path)
        
        # Use filename as index name (without extension)
        filename = os.path.basename(pdf_path)
        index_name = os.path.splitext(filename)[0]
        
        # Build vector store
        self.build_vectorstore(lines, index_name)
        
        # Set up QA chain
        self.setup_qa_chain()
        
        return f"Processed {len(lines)} lines from {filename}"

    def build_vectorstore(self, lines, index_name="faiss_index"):
        index_path = os.path.join(self.vectorstore_dir, index_name)
        self.vectorstore = FAISS.from_texts(lines, embedding=self.embedding_model)
        self.vectorstore.save_local(index_path)
        self.current_index_name = index_name
        return index_path

    def load_vectorstore(self, index_name="faiss_index"):
        index_path = os.path.join(self.vectorstore_dir, index_name)
        if not os.path.exists(index_path):
            raise FileNotFoundError(f"Vector store not found at {index_path}")
        self.vectorstore = FAISS.load_local(index_path, embeddings=self.embedding_model, allow_dangerous_deserialization=True)
        self.current_index_name = index_name

    def setup_qa_chain(self, model_name="gpt2"):
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name)

        pipe = pipeline("text-generation", model=model, tokenizer=tokenizer,
                        max_length=250, top_k=50, temperature=0.5, truncation=True)

        llm = HuggingFacePipeline(pipeline=pipe)
        
        if self.vectorstore is None:
            raise ValueError("Vector store is not initialized. Load a PDF first.")
            
        retriever = self.vectorstore.as_retriever()
        self.qa_chain = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=retriever, return_source_documents=True)

    def ask(self, question):
        """Public method to ask a question"""
        if self.qa_chain is None:
            try:
                # Try to set up the QA chain if it's not initialized
                if self.vectorstore is None:
                    raise ValueError("No vectorstore is loaded. Please upload a PDF first.")
                self.setup_qa_chain()
            except Exception as e:
                raise ValueError(f"Failed to initialize QA chain: {str(e)}")
        
        result, sources = self.query(question)
        return {
            "answer": result,
            "sources": [{"page": src.metadata.get("page", "unknown"), 
                         "text": src.page_content[:100] + "..."} 
                        for src in sources[:3]]
        }

    def query(self, question):
        if self.qa_chain is None:
            raise ValueError("QA chain is not initialized. Load a PDF first.")
        
        result = self.qa_chain(question)
        return result['result'], result['source_documents']