
import chromadb
import hashlib

from sentence_transformers import SentenceTransformer

from LLMS.config import settings


class IncidentVectorStore:

    def __init__(self):

        settings.CHROMA_PERSIST_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        self.client = chromadb.PersistentClient(
            path=str(settings.CHROMA_PERSIST_DIR)
        )

        self.collection = self.client.get_or_create_collection(
            name=settings.CHROMA_COLLECTION,
            metadata={"hnsw:space": "cosine"}
        )

        self.encoder = SentenceTransformer(
            settings.EMBEDDING_MODEL
        )

    def add_documents(self, documents):

        if not documents:
            return 0

        ids = []
        texts = []
        metadatas = []

        for item in documents:

            record_id = str(item["id"])
            text = item["text"]

            digest = hashlib.sha1(
                text.encode("utf-8")
            ).hexdigest()[:10]

            # Stable unique ID for each video/event record
            ids.append(f"{record_id}-{digest}")

            texts.append(text)

            metadata = item["metadata"].copy()

            metadatas.append(metadata)

        embeddings = self.encoder.encode(
            texts,
            normalize_embeddings=True
        ).tolist()

        self.collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas
        )

        return len(ids)

    def search(self, query, top_k=5):

        if self.collection.count() == 0:
            return []

        embedding = self.encoder.encode(
            [query],
            normalize_embeddings=True
        ).tolist()

        results = self.collection.query(
            query_embeddings=embedding,
            n_results=min(
                top_k,
                self.collection.count()
            ),
            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )

        hits = []

        for i, document in enumerate(
            results["documents"][0]
        ):

            hits.append({

                "document": document,

                "metadata": results["metadatas"][0][i],

                "distance": results["distances"][0][i]

            })

        return hits
