"""Cost of a conversation from the usage fields."""


# region cost
def total_input(usage):
    """inputTokens counts only the non-cached tokens, so add the cache fields to get everything the model read."""
    return usage.get("inputTokens", 0) + usage.get("cacheReadInputTokens", 0) + usage.get("cacheWriteInputTokens", 0)


def cost_of(usages, price):
    """price: rupees or dollars per million tokens, from the Bedrock pricing page for your model:
    {"input": .., "output": .., "cache_read": .., "cache_write": ..}"""
    per_million = 1_000_000
    return sum(u.get("inputTokens", 0) * price["input"] + u.get("outputTokens", 0) * price["output"]
               + u.get("cacheReadInputTokens", 0) * price["cache_read"]
               + u.get("cacheWriteInputTokens", 0) * price["cache_write"] for u in usages) / per_million
# endregion cost
