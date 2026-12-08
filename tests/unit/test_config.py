import pytest

from verbatim.config import ConfigError, load_providers


def test_defaults_to_the_local_model() -> None:
    (provider,) = load_providers({})
    assert provider.name == "ollama"
    assert provider.model == "qwen3.5:4b"
    assert provider.api_key is None


def test_reads_a_chain_from_the_environment() -> None:
    env = {
        "VERBATIM_PROVIDERS": "mistral, ollama",
        "VERBATIM_MISTRAL_MODEL": "some-model",
        "MISTRAL_API_KEY": "k",
    }
    first, second = load_providers(env)
    assert (first.name, first.model, first.api_key) == ("mistral", "some-model", "k")
    assert second.name == "ollama"


@pytest.mark.parametrize(
    "env",
    [
        {"VERBATIM_PROVIDERS": "unknown"},
        {"VERBATIM_PROVIDERS": ""},
        {"VERBATIM_PROVIDERS": "groq", "GROQ_API_KEY": "k"},
        {"VERBATIM_PROVIDERS": "groq", "VERBATIM_GROQ_MODEL": "m"},
    ],
)
def test_rejects_incomplete_configuration(env: dict[str, str]) -> None:
    with pytest.raises(ConfigError):
        load_providers(env)
