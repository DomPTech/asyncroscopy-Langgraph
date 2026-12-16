import hashlib
import re
import sqlite3
import threading
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .library import Library
    from .settings import SearchSettings

import httpx2
import numpy as np

common = set("a an and any are as at be by can do does for from get give has have how i if in into is it its make me my of on one or so some than that the "
             "their them then there these this to use want what when where which will with you".split())
prefixes = {"nomic": ("search_query: ", "search_document: ")}
longest_text = 4000


Item = dict[str, Any]


def words(text: Any) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(text).lower().replace("_", " "))


def keyword_order(query: str, items: list[Item]) -> list[int]:
    wanted = [word for word in dict.fromkeys(words(query)) if word not in common]
    if not wanted:
        return []
    db = sqlite3.connect(":memory:")
    try:
        db.execute("create virtual table texts using fts5(name, about, body, tokenize='porter unicode61')")
        db.executemany("insert into texts(rowid, name, about, body) values(?,?,?,?)",
                       [(i, " ".join(words(item["name"])), item["about"].replace("_", " "), item["body"].replace("_", " ")) for i, item in enumerate(items)])
        found = []
        for joiner in (" AND ", " OR "):
            rows = db.execute("select rowid from texts where texts match ? order by bm25(texts, 3, 2, 1), rowid", (joiner.join(f'"{word}"' for word in wanted),))
            found += [row[0] for row in rows if row[0] not in found]
        return found
    finally:
        db.close()


def fuse(by_meaning: list[int], by_word: list[int], closeness: dict[int, float]) -> list[int]:
    scores = {}
    for order, start in ((by_meaning, 60 / 1.2), (by_word, 60 / 0.9)):
        for rank, item in enumerate(order):
            scores[item] = scores.get(item, 0.0) + 1 / (start + rank)
    top = max(scores.values(), default=1.0)
    return sorted(scores, key=lambda item: -(0.7 * scores[item] / top + 0.3 * closeness.get(item, 0.0)))


class Finder:
    def __init__(self, library: "Library", settings: "SearchSettings") -> None:
        self.library, self.settings = library, settings
        self.digest: str | None = None
        self.lock = threading.Lock()

    def _embed(self, texts: list[str], seconds: float) -> np.ndarray:
        got = httpx2.post(f"{self.settings.url.rstrip('/')}/api/embed", json={"model": self.settings.model, "input": texts, "truncate": True}, timeout=seconds)
        got.raise_for_status()
        return np.array(got.json()["embeddings"], dtype=np.float32)

    def _model(self) -> str:
        if self.digest is None:
            listing = httpx2.get(f"{self.settings.url.rstrip('/')}/api/tags", timeout=5)
            listing.raise_for_status()
            found = [one["digest"] for one in listing.json()["models"] if one["name"].split(":latest")[0] == self.settings.model.split(":latest")[0]]
            if not found:
                raise ValueError(f"the model server has no model {self.settings.model}")
            self.digest = f"{self.settings.model}@{found[0][:16]}"
        return self.digest

    def _prefix(self, document: int) -> str:
        return next((pair[document] for name, pair in prefixes.items() if self.settings.model.startswith(name)), "")

    def index(self, items: list[Item], seconds: float = 20.0) -> list[np.ndarray]:
        model = self._model()
        texts = {f"{item['kind']} {item['name']}": (self._prefix(1) + " ".join(words(item["name"])) + "\n" + item["about"] + "\n" + item["body"])[:longest_text] for item in items}
        hashes = {key: hashlib.sha256(text.encode()).hexdigest() for key, text in texts.items()}
        with self.lock:
            kept = self.library.vectors(model)
            stale = [key for key in texts if key not in kept or kept[key][0] != hashes[key]]
            for first in range(0, len(stale), 32):
                batch = stale[first:first + 32]
                made = self._embed([texts[key] for key in batch], seconds)
                self.library.save_vectors(model, [(key, hashes[key], vector.tobytes()) for key, vector in zip(batch, made)])
                kept.update({key: (hashes[key], vector) for key, vector in zip(batch, made)})
        return [kept[key][1] for key in texts]

    def rank(self, query: str, items: list[Item]) -> tuple[list[int], str]:

        if not items:
            return [], "by name"
        by_word = keyword_order(query, items)
        if not self.settings.model:
            return by_word, "by words only; no search model is set"
        try:
            vectors = np.array(self.index(items))
            asked = self._embed([self._prefix(0) + query[:longest_text]], 10.0)[0]
        except (httpx2.HTTPError, ValueError, KeyError) as problem:
            return by_word, f"by words only; the search model {self.settings.model} did not answer: {str(problem) or type(problem).__name__}"
        near = vectors @ asked / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(asked) + 1e-12)
        by_meaning = [int(i) for i in np.argsort(-near, kind="stable")]
        return fuse(by_meaning, by_word, {i: float(near[i]) for i in by_meaning}), "by meaning and words"
