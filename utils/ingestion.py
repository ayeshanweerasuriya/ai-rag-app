def load_document(file_path: str) -> str:
    """Reads a text file and returns its raw string content."""
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()