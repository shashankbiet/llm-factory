class UnsupportedProviderError(ValueError):
    def __init__(self, provider: str, capability: str) -> None:
        super().__init__(f"Unsupported {capability} provider: {provider}")
