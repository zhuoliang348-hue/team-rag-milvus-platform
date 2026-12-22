"""Small in-memory test doubles; integration tests use actual Milvus separately."""
import json


class Vector(list):
    def tolist(self):
        return list(self)


class Embedding:
    def get_sentence_embedding_dimension(self):
        return 512

    def encode(self, texts, **kwargs):
        return [Vector([0.1] * 512) for _ in texts]


def matches(row, expression):
    if not expression:
        return True
    tail = expression.removeprefix('source == ')
    source, end = json.JSONDecoder().raw_decode(tail)
    if row.get('source') != source:
        return False
    tail = tail[end:]
    if not tail:
        return True
    if tail.startswith(' and doc_hash == '):
        return row.get('doc_hash') == json.loads(tail.removeprefix(' and doc_hash == '))
    if tail.startswith(' and doc_hash != '):
        return row.get('doc_hash') != json.loads(tail.removeprefix(' and doc_hash != '))
    raise AssertionError('unexpected filter: ' + expression)


class Iterator:
    def __init__(self, rows, size=500):
        self.rows, self.size, self.closed = rows, size, False

    def next(self):
        batch, self.rows = self.rows[:self.size], self.rows[self.size:]
        return batch

    def close(self):
        self.closed = True


class MemoryDB:
    def __init__(self, rows=()):
        self.rows = [dict(r) for r in rows]
        self.operations = []
        self.insert_count = 0
        self.fail_insert_at = None
        self.fail_retire = False
        self.exists = True

    def has_collection(self, collection):
        return self.exists

    def load_collection(self, collection):
        pass

    def describe_collection(self, **kwargs):
        return {'fields': [{'name': k, 'params': {'dim': 512} if k == 'dense' else {}}
                           for k in ['text', 'source', 'page', 'dense', 'sparse', 'doc_hash', 'chunk_index']]}

    def query_iterator(self, **kwargs):
        return Iterator([dict(r) for r in self.rows if matches(r, kwargs['filter'])], kwargs.get('batch_size', 500))

    def insert(self, **kwargs):
        self.operations.append(('insert', kwargs['data'][0]['doc_hash']))
        self.insert_count += 1
        for row in kwargs['data']:
            self.rows.append({**row, 'id': len(self.rows) + 1})
        if self.insert_count == self.fail_insert_at:
            raise RuntimeError('simulated partial insert failure')

    def delete(self, **kwargs):
        expression = kwargs['filter']
        self.operations.append(('delete', expression))
        if 'doc_hash !=' in expression and self.fail_retire:
            self.fail_retire = False
            raise RuntimeError('simulated retirement failure')
        old = len(self.rows)
        self.rows[:] = [r for r in self.rows if not matches(r, expression)]
        return {'delete_count': old - len(self.rows)}
