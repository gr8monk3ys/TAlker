"""
Settings page for configuring RAG providers and parameters.
"""

import streamlit as st

from src.dashboard.providers import (
    EmbeddingProvider,
    LLMProvider,
    get_available_ollama_models,
    get_embeddings_by_provider,
    get_models_by_provider,
    takes_temperature,
    validate_api_keys,
)
from src.dashboard.ui import get_chain, require_login, show_usage

st.set_page_config(
    page_title="Settings",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

require_login()

st.title("Settings")
st.markdown("Configure your RAG system providers, models, and parameters.")

chain = get_chain()
if chain.setup_error:
    st.error(f"The search index could not be built. {chain.setup_error}")

# Provider status
st.markdown("## Provider Status")

api_status = validate_api_keys()
ollama_available = api_status.get("ollama", False)

cols = st.columns(5)
providers_display = [
    ("OpenAI", api_status.get("openai", False), "https://platform.openai.com/api-keys"),
    ("Anthropic", api_status.get("anthropic", False), "https://console.anthropic.com/"),
    (
        "Google",
        api_status.get("google", False),
        "https://aistudio.google.com/apikey",
    ),
    (
        "Cohere",
        api_status.get("cohere", False),
        "https://dashboard.cohere.com/api-keys",
    ),
    ("Ollama", ollama_available, "https://ollama.com"),
]

for col, (name, available, url) in zip(cols, providers_display, strict=False):
    with col:
        if available:
            st.success(f"**{name}**")
        else:
            st.error(f"**{name}**")
            st.caption(
                f"[{'Install' if name == 'Ollama' else 'Get an API key'}]({url})"
            )

# LLM Configuration
st.markdown("---")
st.markdown("## LLM Configuration")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### Select Provider")

    # Group models by provider
    provider_options = ["OpenAI", "Anthropic", "Google", "Cohere", "Ollama (Local)"]
    available_providers = []

    for p in provider_options:
        p_key = p.lower().replace(" (local)", "")
        if api_status.get(p_key, False):
            available_providers.append(p)

    if not available_providers:
        available_providers = ["Ollama (Local)"]  # Fallback

    selected_provider = st.selectbox(
        "Provider",
        available_providers,
        help="Only providers with an API key set (or a running Ollama) are shown.",
    )

    # Get models for selected provider
    provider_map = {
        "OpenAI": LLMProvider.OPENAI,
        "Anthropic": LLMProvider.ANTHROPIC,
        "Google": LLMProvider.GOOGLE,
        "Cohere": LLMProvider.COHERE,
        "Ollama (Local)": LLMProvider.OLLAMA,
    }

    provider_enum = provider_map.get(selected_provider, LLMProvider.OPENAI)
    provider_models = get_models_by_provider(provider_enum)

    model_options = {m.name: m for m in provider_models}
    if provider_enum == LLMProvider.OLLAMA and ollama_available:
        st.info(
            f"Installed in Ollama: {', '.join(get_available_ollama_models()) or 'none'}"
        )

    current_model = chain.config.llm_model
    OTHER = "Another model..."
    names = [*model_options, OTHER]
    current_provider = chain.config.provider_config.llm_provider
    if current_model in model_options:
        index = names.index(current_model)
    elif current_provider == provider_enum.value:
        index = names.index(OTHER)
    else:
        index = 0

    selected_model = st.selectbox(
        "Model", names, index=index, help="Select the LLM model to use"
    )
    selected_provider_name = None

    if selected_model == OTHER:
        selected_model = st.text_input(
            "Model name, as the provider writes it",
            value=current_model if current_provider == provider_enum.value else "",
        ).strip()
        selected_provider_name = provider_enum.value
        if provider_enum != LLMProvider.OLLAMA:
            st.caption("Cost: unknown, because this app has no price for it")
    else:
        model_info = model_options[selected_model]
        st.caption(model_info.description)
        st.caption(f"Context: {model_info.context_window:,} tokens")
        read, wrote = model_info.input_cost_per_1k, model_info.output_cost_per_1k
        if read is None or wrote is None:
            st.caption("Cost: unknown, the provider lists no price")
        elif not model_info.is_local:
            st.caption(
                f"Cost: \\${read * 1000:.2f} in, "
                f"\\${wrote * 1000:.2f} out, per 1M tokens"
            )

with col2:
    st.markdown("### Model Parameters")

    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=2.0,
        value=chain.config.temperature,
        step=0.1,
        disabled=not takes_temperature(provider_enum),
        help="Used by Cohere and Ollama models; the others do not take one",
    )

    use_query_expansion = st.checkbox(
        "Enable Query Expansion",
        value=chain.config.use_query_expansion,
        help="Search with several phrasings of the question. Costs one more model call.",
    )

    use_reranker = st.checkbox(
        "Enable Cross-Encoder Reranking",
        value=chain.config.use_reranker,
        help="Score every search result against the question with a small local model",
    )

# Embedding Configuration
st.markdown("---")
st.markdown("## Embedding Configuration")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### Select Embedding Provider")

    embedding_provider_options = [
        "OpenAI",
        "Cohere",
        "Ollama (Local)",
        "HuggingFace (Local)",
    ]
    available_embed_providers = []

    embed_provider_map = {
        "OpenAI": (EmbeddingProvider.OPENAI, "openai"),
        "Cohere": (EmbeddingProvider.COHERE, "cohere"),
        "Ollama (Local)": (EmbeddingProvider.OLLAMA, "ollama"),
        "HuggingFace (Local)": (EmbeddingProvider.HUGGINGFACE, None),
    }

    for p in embedding_provider_options:
        enum, key = embed_provider_map[p]
        if key is None or api_status.get(key, False) or "(Local)" in p:
            available_embed_providers.append(p)

    current_embed_provider = chain.config.provider_config.get_embedding_info().provider
    in_use = [
        i
        for i, name in enumerate(available_embed_providers)
        if embed_provider_map[name][0] == current_embed_provider
    ]
    selected_embed_provider = st.selectbox(
        "Embedding Provider",
        available_embed_providers,
        index=in_use[0] if in_use else 0,
        help="Select the embedding provider",
    )

    embed_enum, _ = embed_provider_map.get(
        selected_embed_provider, (EmbeddingProvider.OPENAI, None)
    )
    embed_models = get_embeddings_by_provider(embed_enum)

    embed_model_options = {m.name: m for m in embed_models}
    current_embed = chain.config.embedding_model

    selected_embed = st.selectbox(
        "Embedding Model",
        list(embed_model_options.keys()),
        index=(
            list(embed_model_options.keys()).index(current_embed)
            if current_embed in embed_model_options
            else 0
        ),
        help="Select the embedding model. Changing this will rebuild the vector index.",
    )

    # Show embedding info
    if selected_embed in embed_model_options:
        embed_info = embed_model_options[selected_embed]
        st.caption(embed_info.description)
        st.caption(f"Dimensions: {embed_info.dimensions}")
        if embed_info.cost_per_1k is None:
            st.caption("Cost: unknown, the provider lists no price")
        elif not embed_info.is_local:
            st.caption(f"Cost: \\${embed_info.cost_per_1k * 1000:.2f} per 1M tokens")

with col2:
    st.markdown("### Retrieval Parameters")

    initial_k = st.number_input(
        "Initial K (before reranking)",
        min_value=5,
        max_value=50,
        value=chain.config.initial_k,
        help="Number of documents to retrieve before reranking",
    )

    final_k = st.number_input(
        "Final K (after reranking)",
        min_value=1,
        max_value=20,
        value=chain.config.final_k,
        help="Number of documents to keep after reranking",
    )

    bm25_weight = st.slider(
        "BM25 Weight",
        min_value=0.0,
        max_value=1.0,
        value=chain.config.bm25_weight,
        step=0.1,
        help="Weight for keyword-based BM25 retrieval (semantic = 1 - BM25)",
    )

    similarity_threshold = st.slider(
        "Similarity Threshold",
        min_value=0.0,
        max_value=1.0,
        value=chain.config.similarity_threshold,
        step=0.05,
        help="Minimum similarity score for retrieved documents",
    )

# Chunking Configuration
st.markdown("---")
st.markdown("## Document Chunking")

col1, col2 = st.columns(2)

with col1:
    chunk_size = st.number_input(
        "Chunk Size",
        min_value=100,
        max_value=4000,
        value=chain.config.chunk_size,
        step=100,
        help="Size of text chunks in characters",
    )

with col2:
    chunk_overlap = st.number_input(
        "Chunk Overlap",
        min_value=0,
        max_value=500,
        value=chain.config.chunk_overlap,
        step=50,
        help="Overlap between consecutive chunks",
    )

# Apply Changes
st.markdown("---")

col1, col2, col3 = st.columns([1, 1, 2])

with col1:
    if st.button("Apply Changes", type="primary", disabled=not selected_model):
        with st.spinner("Applying configuration..."):
            try:
                chain.config.provider_config.temperature = temperature
                chain.config.use_query_expansion = use_query_expansion
                chain.config.use_reranker = use_reranker
                chain.config.initial_k = initial_k
                chain.config.final_k = final_k
                chain.config.bm25_weight = bm25_weight
                chain.config.similarity_threshold = similarity_threshold
                chain.config.chunk_size = chunk_size
                chain.config.chunk_overlap = chunk_overlap

                # Rebuilds the index if the embedding model or chunking changed.
                success = chain.switch_provider(
                    llm_model=selected_model,
                    embedding_model=selected_embed,
                    llm_provider=selected_provider_name,
                )

                if success:
                    st.success("Configuration applied successfully!")
                else:
                    st.error(
                        f"Failed to apply configuration. {chain.setup_error or ''}"
                    )

            except Exception as e:
                st.error(f"Error applying configuration: {e}")

with col2:
    if st.button("Rebuild Index"):
        with st.spinner("Rebuilding vector index..."):
            if chain.rebuild_index():
                st.success("Index rebuilt successfully!")
            else:
                st.error("Failed to rebuild index")

st.markdown("## Usage")
show_usage(chain.token_tracker)

# Current Configuration Summary
st.markdown("---")
st.markdown("## Current Configuration")

config_data = {
    "LLM Model": chain.config.llm_model,
    "Embedding Model": chain.config.embedding_model,
    "Temperature": chain.config.temperature,
    "Query Expansion": "Enabled" if chain.config.use_query_expansion else "Disabled",
    "Reranking": "Enabled" if chain.config.use_reranker else "Disabled",
    "Initial K": chain.config.initial_k,
    "Final K": chain.config.final_k,
    "BM25 Weight": f"{chain.config.bm25_weight:.1f}",
    "Semantic Weight": f"{chain.config.semantic_weight:.1f}",
    "Chunk Size": chain.config.chunk_size,
    "Chunk Overlap": chain.config.chunk_overlap,
}

col1, col2 = st.columns(2)
items = list(config_data.items())
mid = len(items) // 2

with col1:
    for key, value in items[:mid]:
        st.text(f"{key}: {value}")

with col2:
    for key, value in items[mid:]:
        st.text(f"{key}: {value}")

# Local Model Setup Guide
st.markdown("---")
with st.expander("Setting Up Local Models (Ollama)"):
    st.markdown("""
    ### Running Models Locally with Ollama

    Ollama allows you to run LLMs locally without any API costs.

    **Installation:**
    ```bash
    # macOS
    brew install ollama

    # Linux
    curl -fsSL https://ollama.com/install.sh | sh

    # Windows
    # Download from https://ollama.com/download
    ```

    **Start Ollama:**
    ```bash
    ollama serve
    ```

    **Pull Models:**
    ```bash
    # Recommended models for RAG
    ollama pull llama3.1:8b          # Great balance of speed/quality
    ollama pull mistral:7b           # Fast and efficient
    ollama pull nomic-embed-text     # For embeddings
    ollama pull mxbai-embed-large    # Better quality embeddings
    ```

    **Benefits of Local Models:**
    - No API costs
    - Data stays on your machine
    - Works offline
    - No rate limits

    **Recommended Local Setup:**
    - LLM: `llama3.1:8b` or `mistral:7b`
    - Embeddings: `nomic-embed-text` or `mxbai-embed-large`
    """)

# API Key Setup Guide
with st.expander("Setting Up API Keys"):
    st.markdown("""
    ### Configuring API Keys

    Add the following to your `.env` file:

    ```bash
    # OpenAI
    OPENAI_API_KEY=sk-...

    # Anthropic
    ANTHROPIC_API_KEY=sk-ant-...

    # Google
    GOOGLE_API_KEY=...

    # Cohere
    COHERE_API_KEY=...
    ```

    **Getting API Keys:**
    - OpenAI: https://platform.openai.com/api-keys
    - Anthropic: https://console.anthropic.com/
    - Google: https://aistudio.google.com/apikey
    - Cohere: https://dashboard.cohere.com/api-keys
    """)
