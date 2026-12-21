Week 3 Assessment – Deep Learning and NLP

Objective

Implement neural networks, PyTorch training pipelines, classical NLP models, transformer fine-tuning and FastAPI model serving.

Task 1 – Neural Network Fundamentals

- Implemented a 2-4-1 neural network using NumPy for XOR classification.
- Implemented activation and loss functions.
- Calculated gradients manually and verified them using PyTorch Autograd.
- Compared different learning rates and generated loss curves.

Task 2 – PyTorch Training Pipeline

- Used the breast cancer dataset.
- Implemented custom Dataset and DataLoader classes.
- Built an MLP using ReLU, Dropout and Batch Normalization.
- Applied Adam optimization and early stopping.
- Saved and reloaded the model and compared it with Logistic Regression.

Task 3 – Classical NLP and Embeddings

- Created 450 synthetic customer support tickets.
- Applied text preprocessing and tokenization.
- Implemented TF-IDF with Logistic Regression.
- Loaded pretrained GloVe embeddings using NumPy.
- Compared TF-IDF and averaged word embeddings.

Task 4 – Transformers and FastAPI

- Implemented DistilBERT tokenization.
- Used sentiment analysis and named entity recognition pipelines.
- Fine-tuned DistilBERT using CPU.
- Compared DistilBERT with TF-IDF using accuracy, macro F1, training time and inference time.
- Implemented a FastAPI prediction endpoint with input validation.

Technologies Used

Python, NumPy, Pandas, Matplotlib, Scikit-learn, PyTorch, Hugging Face Transformers, GloVe and FastAPI.

Installation

pip install -r requirements.txt

Run the Application

python -m uvicorn task4_transformers.app:app --port 8000

API documentation: http://127.0.0.1:8000/docs

Limitations

The customer ticket dataset is synthetic and contains repeated sentence patterns. Model accuracy may not represent real-world performance. Transformer training was performed on CPU using a reduced dataset.

Conclusion

This assessment demonstrates the workflow from neural network fundamentals to NLP classification, transformer fine-tuning and model serving.
