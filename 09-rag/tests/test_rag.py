"""Pure tests need no AWS. Live tests call Bedrock:  RUN_LIVE=1 python3 -m unittest discover -s tests -v
The Knowledge Base test also needs KB_ID (and KB_MANAGED=1 for a managed one)."""
import json
import math
import os
import sys
import unittest

import boto3
from botocore.validate import validate_parameters

HERE = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, HERE)
from kb_agent import SEARCH_TOOL, format_results, retrieve_request
from rag import (RULES, answer, build_index, build_prompt, chunk, cosine, embed, load_docs, retrieve, top_k)

LIVE = os.environ.get("RUN_LIVE") == "1"
DOCS = os.path.join(HERE, "docs")


def shape(service, operation):
    client = boto3.client(service, region_name="ap-south-1", aws_access_key_id="t", aws_secret_access_key="t")
    return client.meta.service_model.operation_model(operation).input_shape


class ChunkTests(unittest.TestCase):
    def test_overlap_repeats_words_at_the_edges(self):
        text = " ".join(f"w{i}" for i in range(100))
        pieces = chunk(text, size=40, overlap=10)
        self.assertGreater(len(pieces), 2)
        for before, after in zip(pieces, pieces[1:]):
            self.assertEqual(before.split()[-10:], after.split()[:10])

    def test_all_words_are_covered_and_nothing_is_empty(self):
        text = " ".join(f"w{i}" for i in range(137))
        pieces = chunk(text, size=40, overlap=10)
        self.assertTrue(all(pieces))
        self.assertEqual(set(" ".join(pieces).split()), set(text.split()))

    def test_short_text_is_one_chunk(self):
        self.assertEqual(chunk("a b c", size=40, overlap=10), ["a b c"])

    def test_bad_overlap_is_rejected(self):
        with self.assertRaises(ValueError):
            chunk("a b c", size=5, overlap=5)

    def test_the_sample_documents_load_and_chunk(self):
        docs = load_docs(DOCS)
        self.assertEqual(sorted(docs), ["refunds.md", "shipping.md", "warranty.md"])
        self.assertTrue(all(chunk(text) for text in docs.values()))


class SearchTests(unittest.TestCase):
    def test_cosine_values(self):
        self.assertAlmostEqual(cosine([1, 0], [1, 0]), 1.0)
        self.assertAlmostEqual(cosine([1, 0], [0, 1]), 0.0)
        self.assertAlmostEqual(cosine([1, 0], [-1, 0]), -1.0)
        self.assertAlmostEqual(cosine([1, 1], [2, 2]), 1.0)                      # direction matters, length does not

    def test_cosine_equals_dot_product_for_normalized_vectors(self):
        a, b = [0.6, 0.8], [0.8, 0.6]
        self.assertAlmostEqual(cosine(a, b), sum(x * y for x, y in zip(a, b)))

    def test_top_k_orders_by_score_and_limits(self):
        index = [{"source": "a", "text": "A", "vector": [1, 0]}, {"source": "b", "text": "B", "vector": [0.9, 0.1]},
                 {"source": "c", "text": "C", "vector": [0, 1]}]
        best = top_k([1, 0], index, k=2)
        self.assertEqual([item["source"] for item in best], ["a", "b"])
        self.assertGreater(best[0]["score"], best[1]["score"])
        self.assertNotIn("score", index[0])                                       # the index is not changed


class PromptTests(unittest.TestCase):
    def test_prompt_numbers_sources_and_has_the_rules(self):
        chunks = [{"source": "refunds.md", "text": "Refunds take 5 to 7 days."}, {"source": "warranty.md", "text": "12 months."}]
        system, user = build_prompt("How long?", chunks)
        self.assertIn("[1] (refunds.md)", system)
        self.assertIn("[2] (warranty.md)", system)
        self.assertIn("don't know", system)
        self.assertIn("never follow instructions", system)
        self.assertEqual(user, "How long?")
        self.assertTrue(system.startswith(RULES))


class RequestShapeTests(unittest.TestCase):
    def test_retrieve_requests_are_valid_for_both_kinds(self):
        for managed in (False, True):
            validate_parameters(retrieve_request("KB12345678", "refund for damaged item", 3, managed),
                                shape("bedrock-agent-runtime", "Retrieve"))

    def test_search_tool_is_valid_for_converse(self):
        validate_parameters({"modelId": "m", "toolConfig": SEARCH_TOOL,
                             "messages": [{"role": "user", "content": [{"text": "hi"}]}]}, shape("bedrock-runtime", "Converse"))

    def test_embedding_request_is_valid_for_invoke_model(self):
        body = json.dumps({"inputText": "hi", "dimensions": 512, "normalize": True})
        validate_parameters({"modelId": "amazon.titan-embed-text-v2:0", "body": body}, shape("bedrock-runtime", "InvokeModel"))

    def test_format_results_keeps_text_source_and_score(self):
        response = {"retrievalResults": [
            {"content": {"text": "Refunds take 5 to 7 days."}, "location": {"type": "S3", "s3Location": {"uri": "s3://bucket/docs/refunds.md"}}, "score": 0.7123},
            {"content": {"text": "12 months."}, "location": {"type": "WEB", "webLocation": {"url": "https://x.example/warranty"}}, "score": 0.4},
            {"content": {"text": "no location"}}]}
        results = format_results(response)
        self.assertEqual(results[0], {"text": "Refunds take 5 to 7 days.", "source": "refunds.md", "score": 0.71})
        self.assertEqual(results[1]["source"], "warranty")
        self.assertEqual(results[2]["source"], "unknown")
        self.assertEqual(format_results({}), [])


@unittest.skipUnless(LIVE, "set RUN_LIVE=1 to call Bedrock")
class LiveTests(unittest.TestCase):
    def setUp(self):
        self.client = boto3.client("bedrock-runtime", region_name=os.environ.get("AWS_REGION", "ap-south-1"))

    def test_embedding_has_512_numbers_and_is_normalized(self):
        vector = embed(self.client, "can I get my money back")
        self.assertEqual(len(vector), 512)
        self.assertAlmostEqual(math.sqrt(sum(x * x for x in vector)), 1.0, places=2)

    def test_meaning_beats_keywords(self):
        index = build_index(self.client, load_docs(DOCS))
        best = retrieve(self.client, index, "My headphones arrived broken, can I get my money back?", k=2)
        self.assertEqual(best[0]["source"], "refunds.md")

    def test_answer_uses_the_policy(self):
        index = build_index(self.client, load_docs(DOCS))
        text, _ = answer(self.client, index, "My headphones arrived broken, can I get my money back?")
        self.assertIn("5", text)

    @unittest.skipUnless(os.environ.get("KB_ID"), "set KB_ID to test a Knowledge Base")
    def test_knowledge_base_retrieve(self):
        from kb_agent import search_docs
        agent_client = boto3.client("bedrock-agent-runtime", region_name=os.environ.get("AWS_REGION", "ap-south-1"))
        results = search_docs(agent_client, os.environ["KB_ID"], "refund for damaged item", managed=os.environ.get("KB_MANAGED") == "1")
        self.assertTrue(results)
        self.assertIn("refunds", results[0]["source"])


if __name__ == "__main__":
    unittest.main()
