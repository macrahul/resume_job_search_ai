def parse_job_description(text: str) -> str:
    """
    JD usually comes as plain text from UI or API
    """
    if not text:
        raise ValueError("Job description cannot be empty")
    return text.strip()
