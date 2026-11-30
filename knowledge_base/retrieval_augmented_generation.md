# Retrieval-Augmented Generation (RAG)

## Definition

Retrieval-augmented generation answers a question in two stages. A retriever first finds passages relevant to the question from a document collection, then a language model writes an answer using those passages as context. RAG lets a model use private or recent information it was never trained on and makes answers traceable to sources.

## Term-based retrieval

Term-based retrievers such as TF-IDF and BM25 score documents by how often query words appear, weighted by how rare those words are across the collection. BM25 also normalizes for document length. They need no training or GPU, are fast and transparent, and work well for exact names, codes and jargon. They miss synonyms and paraphrases.

## Embedding-based retrieval

Embedding retrievers turn queries and documents into vectors with an embedding model and return the nearest neighbours, usually through a vector database or an approximate nearest neighbour index. They capture meaning beyond exact words but cost more to build, can blur rare identifiers and are harder to debug.

## Hybrid retrieval and reranking

Hybrid systems combine term-based and embedding scores, for example with reciprocal rank fusion. A reranker, often a cross-encoder model, can then reorder the top candidates more accurately. Hybrid retrieval with reranking is a common production default.

## Chunking

Documents are split into chunks before indexing. Chunks that are too large dilute relevance and waste context; chunks that are too small lose meaning. Common strategies split by headings, pages, paragraphs or a fixed token count with overlap. Keeping metadata such as title, section and page number on each chunk makes citations precise.

## Evaluating RAG

Retrieval quality is measured with metrics such as recall at k and mean reciprocal rank on a labelled set of question and passage pairs. Answer quality is judged for faithfulness to the retrieved context and relevance to the question, often with a model acting as a judge plus human spot checks.
