from papers_qa.search import build_search_tool


def test_search_returns_top_hits_by_score():
    papers = {
        "P1": "knowledge distillation is great. knowledge distillation works.",
        "P2": "We talk about distillation briefly.",
        "P3": "Reinforcement learning only.",
    }
    tool = build_search_tool(papers)
    search = tool["search_papers"]["tool"]

    hits = search(keywords=["distillation"], top_k=10)
    assert [h["paper_id"] for h in hits] == ["P1", "P2"]
    assert hits[0]["score"] == 2
    assert hits[1]["score"] == 1


def test_search_is_case_insensitive():
    papers = {"P1": "ON-POLICY DISTILLATION OF LANGUAGE MODELS"}
    tool = build_search_tool(papers)
    search = tool["search_papers"]["tool"]
    hits = search(keywords=["distillation"], top_k=10)
    assert len(hits) == 1
    assert hits[0]["score"] == 1


def test_search_multiple_keywords_or():
    papers = {
        "P1": "teacher only",
        "P2": "student only",
        "P3": "no match",
    }
    tool = build_search_tool(papers)
    search = tool["search_papers"]["tool"]
    hits = search(keywords=["teacher", "student"], top_k=10)
    ids = {h["paper_id"] for h in hits}
    assert ids == {"P1", "P2"}


def test_search_returns_snippet_around_first_hit():
    text = "x" * 1000 + " DISTILLATION " + "y" * 1000
    papers = {"P1": text}
    tool = build_search_tool(papers)
    search = tool["search_papers"]["tool"]
    hits = search(keywords=["distillation"], top_k=10, snippet_chars=100)
    assert "DISTILLATION" in hits[0]["snippet"]
    assert len(hits[0]["snippet"]) <= 200


def test_search_paper_ids_filter():
    papers = {
        "P1": "distillation",
        "P2": "distillation",
        "P3": "distillation",
    }
    tool = build_search_tool(papers)
    search = tool["search_papers"]["tool"]
    hits = search(keywords=["distillation"], paper_ids=["P1", "P3"])
    assert {h["paper_id"] for h in hits} == {"P1", "P3"}


def test_search_top_k_limits():
    papers = {f"P{i}": "distillation" for i in range(10)}
    tool = build_search_tool(papers)
    search = tool["search_papers"]["tool"]
    hits = search(keywords=["distillation"], top_k=3)
    assert len(hits) == 3


def test_search_no_hits():
    papers = {"P1": "nothing relevant"}
    tool = build_search_tool(papers)
    search = tool["search_papers"]["tool"]
    hits = search(keywords=["distillation"])
    assert hits == []


def test_tool_has_description():
    tool = build_search_tool({})
    assert "description" in tool["search_papers"]
    assert "search" in tool["search_papers"]["description"].lower()
