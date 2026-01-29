import unittest

from src.hybrid_retrieval import mix_rrf


def mk(doc_id, chunk_id, text=""):
    return {
        "doc_id": doc_id,
        "chunk_id": chunk_id,
        "title": "",
        "text": text,
    }


class TestMixRrf(unittest.TestCase):
    def test_basic_merge(self):
        a = [mk("FIN1", 0, "a"), mk("FIN2", 0, "b")]
        b = [mk("FIN2", 0, "b"), mk("FIN3", 0, "c")]

        out = mix_rrf(a, b, k_final=5, rrf_k=0)

        top = out[0]
        self.assertEqual((top["doc_id"], top["chunk_id"]), ("FIN2", 0))

        # same chunk should not show up twice
        keys = [(x["doc_id"], x["chunk_id"]) for x in out]
        self.assertEqual(len(keys), len(set(keys)))

        self.assertTrue("tfidf" in top["from"])
        self.assertTrue("dense" in top["from"])

    def test_k_final(self):
        tf = [mk("A", 0), mk("B", 0), mk("C", 0)]
        dn = [mk("D", 0), mk("E", 0), mk("F", 0)]

        out = mix_rrf(tf, dn, k_final=2, rrf_k=60)
        assert len(out) == 2 

    def test_empty(self):
        out = mix_rrf([], [], k_final=3, rrf_k=60)
        self.assertEqual(out, [])


if __name__ == "__main__":
    unittest.main()
