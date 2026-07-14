from flask import Flask, request, jsonify
from flask_cors import CORS
from rag_pipeline import RAGPipeline
import os
import traceback
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, 
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = Flask(__name__)
# Keep flexible CORS for different localhost ports
CORS(app, supports_credentials=True, origins=["http://localhost:*"])

UPLOAD_FOLDER = "uploaded_pdfs"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Initialize the RAG pipeline
rag = RAGPipeline()

@app.route("/upload", methods=["POST"])
def upload_pdf():
    try:
        logger.info("PDF upload request received")
        
        if 'file' not in request.files:
            return jsonify({"error": "No file part in the request"}), 400
        
        file = request.files.get("file")
        if not file or not file.filename:
            return jsonify({"error": "No file selected"}), 400
            
        if not file.filename.endswith(".pdf"):
            return jsonify({"error": "Please upload a valid PDF file."}), 400

        file_path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(file_path)
        
        # Process the PDF through the RAG pipeline
        result = rag.load_pdf(file_path)
        logger.info(f"PDF processed successfully: {result}")
        
        return jsonify({
            "message": "PDF uploaded and processed successfully.",
            "details": result
        })
    except Exception as e:
        logger.error(f"Error processing PDF: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route("/ask", methods=["POST"])
def ask_question():
    try:
        data = request.get_json()
        if not data or not data.get("question"):
            return jsonify({"error": "Question is required."}), 400

        question = data.get("question")
        logger.info(f"Processing question: {question}")
        
        result = rag.ask(question)
        return jsonify(result)
    except Exception as e:
        logger.error(f"Error processing question: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route("/status", methods=["GET"])
def status():
    return jsonify({"status": "ok", "message": "Backend is running"})

if __name__ == "__main__":
    logger.info("Starting RAG PDF QA Backend Server")
    app.run(host="0.0.0.0", port=5000, debug=False)