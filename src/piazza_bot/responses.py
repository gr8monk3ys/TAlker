class Response:
    """Text a handler wants to send, and the documents it came from."""

    def __init__(self, text: str, sources: list[str] | None = None):
        self.text = text
        self.sources = sources or []

    def __str__(self) -> str:
        return self.text

    def get_formatted_text(self) -> str:
        """Return the text with its type in front."""
        return f"{type(self).__name__}: {self.text}"


class Answer(Response):
    """Goes in the instructor's answer box."""


class Followup(Response):
    """Goes in the discussion under the question."""
