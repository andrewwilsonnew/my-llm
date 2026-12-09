# Retrieval-augmented generation: get_rag_index.py splits your documents into passages and stores them, with their
# embeddings, in a Chroma collection; serve.py --rag searches it with each question and puts the best passages in
# front of the model before it replies. embed.py turns text into vectors, store.py talks to Chroma.
