import os
import numpy as np
from app.ingestion.resume_parser import parse_resume, split_sections
from app.embeddings.embedding_service import EmbeddingService
from app.vector_store.faiss_store import FaissStore


class ResumeIndexer:
    def __init__(self, model_name: str, index_path: str):
        self.embedding_service = EmbeddingService(model_name)
        self.store = FaissStore(dim=384, index_path=index_path)

    def index_resume(self, file_path: str, metadata: dict):
        text = parse_resume(file_path)
        sections = split_sections(text)

        weights = {
            "skills": 0.30,
            "experience": 0.35,
            "projects_responsibilities": 0.20,
            "education": 0.10,
            "certifications_tools": 0.05
        }

        vectors = []

        for section, weight in weights.items():
            content = sections.get(section)
            if content:
                vec = self.embedding_service.embed_text(content)
                vectors.append(weight * vec)

        if not vectors:
            return  # safety guard

        final_vector = np.sum(vectors, axis=0)

        self.store.add_vector(final_vector, metadata)
        self.store.save()

    def index_directory(self, dir_path: str, reset: bool = False):
        if reset:
            self.store.reset()

        for file in os.listdir(dir_path):
            if file.endswith((".pdf", ".docx")):
                full_path = os.path.join(dir_path, file)
                meta = {"file_name": file}
                self.index_resume(full_path, meta)
