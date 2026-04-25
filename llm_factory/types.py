from enum import StrEnum


class Provider(StrEnum):
    OPENAI = "openai"
    LMSTUDIO = "lmstudio"
    OLLAMA = "ollama"

    @classmethod
    def normalize(cls, value: "Provider | str") -> "Provider":
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise TypeError("Provider value must be a string or Provider enum")
        return cls(value.strip().lower())
