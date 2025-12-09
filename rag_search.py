from search import hybrid_search

# Get relevant context for summarization
query = "patienten med diabetes och högt blodtryck"
contexts = hybrid_search(query, limit=20)

# Prepare context for your LLM
combined_text = "\n\n---\n\n".join([
    f"[Source: {ctx['filename']}]\n{ctx['text'][:1000]}"
    for ctx in contexts[:10]
])

print("CONTEXT FOR LLM:")
print(combined_text)

# Now send combined_text to any LLM for summarization