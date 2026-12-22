import json
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

from embedding_api import APIEmbedding, EmbeddingConfig, check_collection
from rag_core import create_hybrid_collection


class CollectionMetadataTests(unittest.TestCase):
    def test_description_fits_milvus_limit_without_weakening_identity_checks(self):
        model = APIEmbedding(EmbeddingConfig(api_key='synthetic', instruction='检索说明' * 1000))
        pipeline = SimpleNamespace(pipeline_id='a' * 64, manifest=lambda: {'large': 'x' * 10000})
        db = MagicMock()
        create_hybrid_collection(db, 2560, collection_name='isolated_test', secure=True, pipeline=pipeline, embedding=model)
        description = db.create_schema.call_args.kwargs['description']
        self.assertLessEqual(len(description.encode('utf-8')), 1024)
        self.assertEqual(json.loads(description)['pipeline_id'], pipeline.pipeline_id)
        check_collection({'description': description, 'fields': []}, model)
        self.assertNotIn('synthetic', description)
