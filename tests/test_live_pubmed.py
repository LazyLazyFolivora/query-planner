import json
from xml.etree import ElementTree

import pytest

from scripts.evaluate_live_pubmed import run_case, sample_questions, summarize
from src.datasets.objective import ObjectiveQuestion
from src.evaluation.pubmed_live import Document, fulltext_excerpt, parse_abstracts
from src.evaluation.pubmed_review import LocalJsonChatClient, _model_phrases, _query, validate_evidence_review


def test_pubmed_parses_pmcid_and_mixed_markup():
    root = ElementTree.fromstring("""
        <PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>123</PMID><Article>
        <ArticleTitle>A <i>specific</i> finding</ArticleTitle>
        <Abstract><AbstractText>It was <b>observed</b> today.</AbstractText></Abstract>
        </Article></MedlineCitation><PubmedData><ArticleIdList>
        <ArticleId IdType="pmc">PMC456</ArticleId></ArticleIdList></PubmedData>
        </PubmedArticle></PubmedArticleSet>
    """)
    assert parse_abstracts(root)["123"] == Document("123", "A specific finding", "It was observed today.", "PMC456")


def test_judge_only_uses_real_quotes_from_evidence():
    excerpt = fulltext_excerpt(ElementTree.fromstring("""
        <article><body><sec><p>This claim was not observed.</p>
        <p>A different result is described here.</p></sec></body></article>
    """), "What claim?")
    documents = {"D0": Document("1", "Title", excerpt, kind="fulltext")}
    review = validate_evidence_review({"claims": [{"claim": "The study reported a result", "supports": [
        {"document": "D0", "quote": "A different result is described here."},
        {"document": "D0", "quote": "The claim was observed."},
        {"document": "D0", "quote": "observed. […] A different result"},
        {"document": "D9", "quote": "A different result is described here."},
    ]}]}, documents)
    assert review["rejected_quotes"] == 3
    assert review["claims"][0]["supports"] == [
        {"document": "1:fulltext", "quote": "A different result is described here."},
    ]


def test_sampling_keeps_hard_questions_and_spreads_easy_questions():
    rows = [ObjectiveQuestion(f"{entity}{i}", "Question", entity, "easy", ())
            for entity in ("A", "B", "C") for i in range(4)]
    difficult = ObjectiveQuestion("hard", "Question", "A", "hard", ())
    rows.append(difficult)
    sample = sample_questions(rows, 4, 42)
    assert difficult in sample
    assert {question.entity_id for question in sample if question is not difficult} == {"A", "B", "C"}
    assert sample == sample_questions(list(reversed(rows)), 4, 42)


def test_literature_requests_only_accept_short_keyword_lists():
    assert _query(["TP53", "programmed cell death"]) == '"TP53" AND "programmed cell death"'
    for invalid in ("A complete question?", ["which protein"], ["12345678"], ["A[Title/Abstract]"], ["TP53 OR TP63"]):
        with pytest.raises(ValueError):
            _query(invalid)


def test_model_phrases_recover_short_terms_and_drop_unusable_output():
    assert _model_phrases([
        "S100A10 and its role in therapeutic responses to treatment", "β-catenin", "10007", "gene alias",
    ]) == ["S100A10", "therapeutic responses to treatment", "beta-catenin"]


def test_model_judgment_is_only_sent_to_loopback(monkeypatch):
    class LoopbackConnection:
        def __init__(self, host, port, timeout):
            assert host == "127.0.0.1" and port == 18761

        def request(self, method, url, body, headers):
            assert (method, url) == ("POST", "/v1/chat/completions")
            assert json.loads(body)["messages"][0]["content"] == "local review prompt"

        def getresponse(self):
            return type("Response", (), {
                "status": 200, "read": lambda _: b'{"choices":[{"message":{"content":"ok"}}]}',
            })()

        def close(self):
            pass

    monkeypatch.setattr("src.evaluation.pubmed_review.HTTPConnection", LoopbackConnection)
    assert LocalJsonChatClient(18761, "local").complete("local review prompt") == "ok"


def test_branches_have_equal_initial_state_and_separate_claim_scores():
    answer = ["the reviewed finding"]
    quote = "The study described the reviewed finding."

    class FakeModel:
        def request(self, prompt, validate):
            if "You plan two PubMed searches" in prompt:
                assert answer[0] not in prompt
                return validate({"primary": ["first query"], "fixed_next": ["fixed query"]})
            if "alternative second actions" in prompt:
                assert answer[0] not in prompt
                assert "Initial title" in prompt
                return validate({"alias_query": ["alias query"], "gap_query": ["gap query"], "read_slot": 0})
            reviewed = json.loads(prompt.split("\nInput: ", 1)[1])["documents"]
            return validate({"claims": [{"claim": "The finding", "supports": [
                {"document": document, "quote": quote} for document, text in reviewed.items() if quote in text
            ]}]})

    class FakePubMed:
        def search(self, query, _):
            return {'"first query"': ("1",), '"fixed query"': ("1", "2"),
                    '"alias query"': ("3",), '"gap query"': ("4",)}[query]

        def abstracts(self, pmids):
            evidence = {"1": Document("1", "Initial title", "Intro", "PMC1"),
                        "2": Document("2", "Irrelevant", "Unrelated"),
                        "3": Document("3", "Alternate source", quote),
                        "4": Document("4", "Original citation", "No decisive text")}
            return {pmid: evidence[pmid] for pmid in pmids}

        def fulltext(self, abstract, _):
            assert abstract.pmid == "1"
            return Document("1", abstract.title, quote, "PMC1", "fulltext")

    question = ObjectiveQuestion("q", "What did the study find?", "A", "easy", (("pubmed", "pmid:4"),))
    row = run_case(question, answer, FakeModel(), FakePubMed(), 3, 42)
    assert row["routes"]["fixed"]["new_evidence"] == ["2:abstract"]
    assert row["routes"]["fixed"]["coverage"] == 0
    assert row["routes"]["alias"]["coverage"] == 1
    assert row["routes"]["alias"]["citation_recall"] == 0
    assert row["routes"]["gap"]["citation_recall"] == 1
    assert row["routes"]["gap"]["coverage"] == 0
    assert row["routes"]["fulltext"]["coverage"] == 1
    assert summarize([row])["best_completes_where_fixed_did_not"] == 1
