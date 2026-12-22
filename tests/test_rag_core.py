"""Offline tests: no Milvus container, model downloads or API Key needed."""
import os
import sys
import tempfile
import types
import unittest
import numpy  # Load native modules before patch.dict(sys.modules) restores its snapshot.
import numpy  # Load native modules before patch.dict(sys.modules) restores its snapshot.
from pathlib import Path
from unittest.mock import patch

import rag_core
from agent_graph import safe_calculate
from tests.fakes import Iterator, matches


class Array:
    def __init__(self, values):
        self.values = values

    def tolist(self):
        return self.values


class Model:
    def get_sentence_embedding_dimension(self):
        return 512

    def encode(self, texts, **_):
        return [Array([0.1] * 512) for _ in texts]


class Request:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class Ranker:
    pass


class DB:
    def __init__(self):
        self.exists = True
        self.loaded = 0
        self.requests = []
        self.inserted = []
        self.dropped = False

    def has_collection(self, _):
        return self.exists

    def describe_collection(self, **_):
        return {"fields": [{"name": field} for field in
                ["text", "dense", "sparse", "doc_hash", "source", "page", 'chunk_index']]}

    def load_collection(self, _):
        self.loaded += 1

    def search(self, **params):
        self.requests.append(params)
        return [[{
            "id": 7,
            "distance": 0.86,
            "entity": {"text": "Milvus 存储向量", "source": "a.md", "page": 2},
        }]]

    def hybrid_search(self, **params):
        self.requests.append(params)
        return [[{
            "id": 9,
            "distance": 0.032,
            "entity": {"text": "Milvus 检索向量", "source": "b.md", "page": 1},
        }]]

    def query(self, **params):
        self.requests.append(params)
        return []

    def insert(self, **params):
        self.inserted.extend(params["data"])

    def query_iterator(self, **params):
        return Iterator([r for r in self.inserted if matches(r, params['filter'])])

    def drop_collection(self, _):
        self.dropped = True
        self.exists = False


class Uploaded:
    def __init__(self, name, content):
        self.name = name
        self.content = content

    def getvalue(self):
        return self.content


class RagCoreTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = patch.object(rag_core, 'ROOT', Path(folder.name))
        root.start()
        self.addCleanup(root.stop)
        model = patch.object(rag_core, 'embedding_model', return_value=Model())
        model.start()
        self.addCleanup(model.stop)

    def test_collection_schema_contains_bm25_function_and_both_indexes(self):
        class Schema:
            def __init__(self):
                self.fields = []
                self.functions = []

            def add_field(self, **kwargs):
                self.fields.append(kwargs)

            def add_function(self, function):
                self.functions.append(function)

        class Indexes:
            def __init__(self):
                self.indexes = []

            def add_index(self, **kwargs):
                self.indexes.append(kwargs)

        class FakeDb:
            def create_schema(self, **_):
                return Schema()

            def prepare_index_params(self):
                return Indexes()

            def create_collection(self, **kwargs):
                self.created = kwargs

        fake_milvus = types.SimpleNamespace(
            DataType=types.SimpleNamespace(INT64=5, VARCHAR=21, FLOAT_VECTOR=101,
                                           SPARSE_FLOAT_VECTOR=104),
            Function=lambda **kwargs: kwargs,
            FunctionType=types.SimpleNamespace(BM25=1),
        )
        db = FakeDb()
        with patch.dict(sys.modules, {"pymilvus": fake_milvus}):
            rag_core.create_hybrid_collection(db, 512)
        schema = db.created["schema"]
        fields = {f["field_name"]: f for f in schema.fields}
        self.assertEqual(fields["dense"]["dim"], 512)
        self.assertEqual(fields["text"]["analyzer_params"], {"tokenizer": "jieba"})
        self.assertEqual(schema.functions[0]["input_field_names"], ["text"])
        self.assertEqual(schema.functions[0]["output_field_names"], ["sparse"])
        self.assertEqual({x["field_name"] for x in db.created["index_params"].indexes},
                         {"dense", "sparse"})

    @patch.dict(sys.modules, {"pymilvus": types.SimpleNamespace(AnnSearchRequest=Request,
                                                                 RRFRanker=Ranker)})
    def test_hybrid_has_both_search_requests_and_rrf(self):
        db = DB()
        hits = rag_core.retrieve("Milvus 是什么", db=db, model=Model(), k=3)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["score_kind"], "RRF")
        self.assertEqual(db.loaded, 1)
        self.assertEqual([r.kwargs["anns_field"] for r in db.requests[0]["reqs"]],
                         ["dense", "sparse"])
        self.assertEqual(len(db.requests[0]["reqs"][0].kwargs["data"]), 1)
        self.assertIsInstance(db.requests[0]["ranker"], Ranker)

    @patch.dict(sys.modules, {"pymilvus": types.SimpleNamespace(AnnSearchRequest=Request,
                                                                 RRFRanker=Ranker)})
    def test_bm25_does_not_download_embedding(self):
        db = DB()
        result = rag_core.retrieve("关键字", db=db, mode="bm25", k=2)
        self.assertEqual(result[0]["score_kind"], "BM25")
        self.assertEqual(db.requests[0]["anns_field"], "sparse")
        self.assertEqual(db.requests[0]["data"], ["关键字"])

    @patch.dict(sys.modules, {"pymilvus": types.SimpleNamespace(AnnSearchRequest=Request,
                                                                 RRFRanker=Ranker)})
    def test_reranking_replaces_score_label(self):
        db = DB()

        class Reranker:
            def predict(self, pairs):
                self_pairs = pairs
                return [2.4] * len(self_pairs)

        hits = rag_core.retrieve("Milvus", db=db, model=Model(),
                                 rerank=True, reranker=Reranker())
        self.assertEqual(hits[0]["score"], 2.4)
        self.assertEqual(hits[0]["score_kind"], "CrossEncoder")
        self.assertEqual(hits[0]["previous_score"], 0.032)

    def test_staged_budgets_deduplicate_before_reranking(self):
        db = DB()
        def search(**kwargs):
            db.requests.append(kwargs)
            def row(text, identity):
                return {'id': identity, 'distance': 1., 'entity': {'source': 'a.md', 'page': 1, 'text': text}}
            return [[row('duplicate', 1), row('duplicate', 2), row('second', 3), row('third', 4), row('fourth', 5)]]
        db.search = search
        class Reranker:
            def predict(self, pairs):
                self.pairs = pairs
                return list(range(len(pairs)))
        ranker = Reranker()
        result = rag_core.retrieve('q', mode='bm25', db=db, k=2, recall_k=8, rerank_k=3,
                                   rerank=True, reranker=ranker)
        self.assertEqual(db.requests[0]['limit'], 8)
        self.assertEqual(len(ranker.pairs), 3)
        self.assertEqual([r['text'] for r in result], ['third', 'second'])

    def test_invalid_budgets_and_reranker_nan_fail(self):
        for options in ({'k': 5, 'recall_k': 4}, {'k': 2, 'recall_k': 6, 'rerank_k': 7}):
            with self.assertRaises(ValueError):
                rag_core.retrieve('q', db=DB(), **options)
        class Invalid:
            def predict(self, pairs):
                return [float('nan')]
        with self.assertRaises(ValueError):
            rag_core.retrieve('q', db=DB(), model=Model(), rerank=True, reranker=Invalid())

    def test_safe_upload_cannot_escape_data_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            obj = Uploaded("..\\..\\somewhere\\notes.md", b"Hello, Milvus")
            path = rag_core.save_uploaded_file(obj, folder)
            self.assertEqual(path.parent, folder)
            self.assertTrue(path.name.startswith("notes_"))
            self.assertEqual(path.read_bytes(), b"Hello, Milvus")
            self.assertEqual(rag_core.save_uploaded_file(obj, folder), path)
            with self.assertRaises(ValueError):
                rag_core.save_uploaded_file(Uploaded("code.exe", b"MZ"), folder)

    def test_ingest_does_not_delete_existing_collection(self):
        db = DB()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "note.txt"
            path.write_text("hello", encoding="utf-8")
            fake_chunks = [{"text": "hello", "source": "note.txt",
                            "page": 0, "chunk_index": 0, "doc_hash": '2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824'}]
            with patch.object(rag_core, "file_chunks", return_value=(fake_chunks[0]['doc_hash'], fake_chunks)):
                result = rag_core.ingest(data_dir=Path(tmp), paths=[path],
                                         model=Model(), db=db)
        self.assertEqual(result["chunks_added"], 1)
        self.assertFalse(db.dropped)
        self.assertEqual(db.inserted[0]["dense"], [0.1] * 512)

    def test_legacy_collection_cannot_be_overwritten_even_with_reset(self):
        db = DB()
        db.describe_collection = lambda **_: {"fields": [{"name": "vector"}]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "note.txt"
            path.write_text("hello", encoding="utf-8")
            with patch.object(rag_core, "file_chunks", return_value=("hash", [{"text": "hi", 'source': 'note.txt'}])):
                with self.assertRaisesRegex(ValueError, "禁止覆盖"):
                    rag_core.ingest(data_dir=Path(tmp), paths=[path],
                                    reset=True, model=Model(), db=db)
        self.assertFalse(db.dropped)

    def test_no_key_does_not_call_llm(self):
        hits = [{"source": "a.md", "page": 1, "text": "测试"}]
        with patch.dict(os.environ, {"LLM_API_KEY": ""}):
            self.assertIn("LLM_API_KEY", rag_core.generate_answer("测试", hits))

    def test_arithmetic_parser_rejects_code(self):
        self.assertEqual(safe_calculate("(25+5)/2"), "15.0")
        for expr in ["__import__('os').system('whoami')", "2**100", "[1, 2, 3]", "a+1"]:
            with self.subTest(expr=expr), self.assertRaises((ValueError, SyntaxError)):
                safe_calculate(expr)


if __name__ == "__main__":
    unittest.main()
