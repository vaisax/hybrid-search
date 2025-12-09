from vespa.package import (
    ApplicationPackage,
    Document,
    Field,
    RankProfile,
    Schema,
    HNSW,
    GlobalPhaseRanking,
)

package = ApplicationPackage(
    name="medicalsearch",
    schema=[
        Schema(
            name="doc",
            document=Document(
                fields=[
                    Field(name="id", type="string", indexing=["summary", "attribute"]),
                    Field(name="filename", type="string", indexing=["summary", "attribute"], attribute=["fast-search"]),
                    Field(name="type", type="int", indexing=["summary", "attribute"], attribute=["fast-search"]),
                    Field(name="ocr_text", type="string", indexing=["index", "summary"], index="enable-bm25"),
                    Field(name="embedding", type="tensor(x[384])", indexing=["index", "attribute"], ann=HNSW(distance_metric="angular")),
                ]
            ),
            rank_profiles=[
                RankProfile(
                    name="bm25",
                    first_phase="bm25(ocr_text)",
                ),
                RankProfile(
                    name="semantic",
                    inputs=[("query(q)", "tensor(x[384])")],
                    first_phase="closeness(field, embedding)",
                ),
                RankProfile(
                    name="hybrid",
                    inputs=[("query(q)", "tensor(x[384])")],
                    first_phase="closeness(field, embedding)",
                    global_phase=GlobalPhaseRanking(
                        expression="reciprocal_rank_fusion(bm25(ocr_text), closeness(field, embedding))",
                        rerank_count=1000,
                    ),
                ),
            ],
        ),
    ],
)