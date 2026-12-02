"""Pattern 3: parallelization.  Run: python3 parallel.py [your message]"""
from common import demo_client, demo_message, run_parallel, say


# region parallel
def analyze(client, message):
    """Sectioning: three different jobs that do not depend on each other."""
    return run_parallel({
        "summary": lambda: say(client, "Summarize this message in one short sentence.", message),
        "sentiment": lambda: say(client, "Answer with one word: happy, neutral or angry.", message),
        "language": lambda: say(client, "Answer with the language name only.", message)})


def majority(votes):
    """True when more than half of the votes are yes."""
    return sum(votes) * 2 > len(votes)


def is_yes(answer):
    return answer.strip().lower().startswith("yes")


def is_urgent(client, message, voters=3):
    """Voting: ask the same question several times and take the majority. Needs temperature above 0."""
    question = "Does this customer need help urgently, for example because of a deadline? Answer yes or no."
    votes = run_parallel({f"vote{n}": (lambda: is_yes(say(client, question, message, temperature=0.7)))
                          for n in range(voters)})
    return majority(votes.values()), list(votes.values())
# endregion parallel


if __name__ == "__main__":
    import sys
    client, message = demo_client(), demo_message(sys.argv)
    print("message:", message)
    print("analysis:", analyze(client, message))
    print("urgent (majority, votes):", is_urgent(client, message))
    print("model calls:", client.calls)
