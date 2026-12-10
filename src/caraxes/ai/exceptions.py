"""Provider and AI-engine exceptions with safe user-facing messages."""


class AIProviderError(Exception):
    """Base class for expected provider failures."""

    user_message = "The AI provider could not complete the request."


class ProviderUnavailableError(AIProviderError):
    user_message = "The AI provider is unavailable. Check its connection and try again."


class ProviderAuthenticationError(AIProviderError):
    user_message = "Cloud AI authentication failed. Check OPENAI_API_KEY."


class ProviderRateLimitError(AIProviderError):
    user_message = "The AI provider is rate limited. Try again later."


class ProviderTimeoutError(AIProviderError):
    user_message = "The AI provider request timed out. Try again."


class ProviderRequestError(AIProviderError):
    user_message = "The AI provider returned an error. Check its configuration and try again."


class ConversationInputError(ValueError):
    """Raised when a conversation request cannot fit configured context limits."""
