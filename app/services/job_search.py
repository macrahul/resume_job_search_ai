from app.embeddings.embedding_service import EmbeddingService
from app.vector_store.faiss_store import FaissStore
from app.services.keyword_scorer import KeywordScorer
from app.ingestion.resume_parser import parse_resume

class JobSearchService:
    def __init__(self, model_name: str, index_path: str):
        # semantic embedder
        self.embedder = EmbeddingService(model_name)

        # vector store (FAISS)
        self.store = FaissStore(dim=384, index_path=index_path)

        # role-aware keyword scorer
        self.keyword_scorer = KeywordScorer()

        # hybrid weights (can be tuned per role later)
        self.semantic_weight = 0.65
        self.keyword_weight = 0.35

    def search(self, job_description: str, top_k: int = 5):
        """
        Returns top_k candidates using HYBRID scoring:
        semantic similarity + role-aware keyword score
        """

        # 1. Embed JD
        jd_vector = self.embedder.embed_text(job_description)

        # 2. Get semantic results (fetch more for reranking)
        semantic_results = self.store.search(
            jd_vector, top_k=top_k * 2
        )

        final_results = []

        for r in semantic_results:
            file_name = r["metadata"]["file_name"]
            resume_path = f"data/resumes/{file_name}"

            # 3. Load & parse resume text
            resume_text = parse_resume(resume_path)

            # 4. Keyword scoring (role-aware, section-aware)
            keyword_score, role_detected, matched_keywords = (
                self.keyword_scorer.score(job_description, resume_text)
            )

            # 5. Hybrid final score
            final_score = (
                self.semantic_weight * r["score"] +
                self.keyword_weight * keyword_score
            )

            final_results.append({
                "file_name": file_name,
                "semantic_score": round(r["score"], 3),
                "keyword_score": round(keyword_score, 3),
                "final_score": round(final_score, 3),
                "role_detected": role_detected,
                "matched_keywords": matched_keywords
            })

        # 6. Sort by final score
        final_results.sort(
            key=lambda x: x["final_score"],
            reverse=True
        )

        # 7. Deduplicate by file_name (safety)
        seen = set()
        unique_results = []
        for r in final_results:
            if r["file_name"] not in seen:
                unique_results.append(r)
                seen.add(r["file_name"])

        return unique_results[:top_k]
