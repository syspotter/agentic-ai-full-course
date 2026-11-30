"""Article 2: LLMs, just enough. Toy code, no AWS needed."""
import math
import random

# region temperature
SCORES = {"Paris": 5.0, "Lyon": 2.0, "a": 2.0, "the": 1.0, "Rome": 0.0}  # toy scores after "the capital of France is"


def probabilities(scores, temperature):
    """Divide the scores by the temperature, then turn them into probabilities (softmax)."""
    scaled = [s / temperature for s in scores.values()]
    top = max(scaled)                                  # subtract the max for numeric safety
    exps = [math.exp(s - top) for s in scaled]
    total = sum(exps)
    return {word: e / total for word, e in zip(scores, exps)}


def sample(scores, temperature, rng):
    probs = probabilities(scores, temperature)
    return rng.choices(list(probs), weights=list(probs.values()))[0]
# endregion temperature


# region tokens
INPUT_PRICE_PER_M = 3.00     # example prices in dollars per million tokens,
OUTPUT_PRICE_PER_M = 15.00   # not those of a real model


def estimate_tokens(text):
    """Rule of thumb for English: about 4 characters per token. Real counts come from the API."""
    return max(1, round(len(text) / 4))


def cost(input_tokens, output_tokens):
    return input_tokens / 1e6 * INPUT_PRICE_PER_M + output_tokens / 1e6 * OUTPUT_PRICE_PER_M
# endregion tokens


# region stateless
def toy_llm(messages):
    """Sees ONLY the messages it is given in this call, like a real model."""
    text = " ".join(m["content"] for m in messages)
    if "what is my name" in messages[-1]["content"].lower():
        if "my name is" in text.lower():
            return "Your name is " + text.lower().split("my name is ")[1].split()[0].capitalize() + "."
        return "I don't know your name."
    return "Nice to meet you."


def input_tokens_per_call(steps, added_per_step):
    """Each call re-sends everything so far, so the input grows by `added_per_step` every step."""
    return [added_per_step * step for step in range(1, steps + 1)]
# endregion stateless


if __name__ == "__main__":
    for t in (0.2, 1, 2):
        print(f"temperature {t}:", {w: f"{p:.0%}" for w, p in probabilities(SCORES, t).items()})
    rng = random.Random(3)
    print("10 samples at temperature 2:", [sample(SCORES, 2, rng) for _ in range(10)])

    print("--- no memory between calls")
    print("call 1:", toy_llm([{"role": "user", "content": "My name is Asha"}]))
    print("call 2, history NOT sent:", toy_llm([{"role": "user", "content": "What is my name?"}]))
    history = [{"role": "user", "content": "My name is Asha"},
               {"role": "assistant", "content": "Nice to meet you."},
               {"role": "user", "content": "What is my name?"}]
    print("call 2, history sent:    ", toy_llm(history))

    print("--- tokens and cost")
    print("tokens in 'The capital of France is Paris.':", estimate_tokens("The capital of France is Paris."))
    sent = input_tokens_per_call(10, 1000)
    print("input tokens per call:", sent, "total:", sum(sent))
    print(f"10 steps, history re-sent: ${cost(sum(sent), 10 * 200):.3f}")
    print(f"10 steps, if input did not grow: ${cost(10 * 1000, 10 * 200):.3f}")
