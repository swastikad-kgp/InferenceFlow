
from collections import OrderedDict
from threading import Lock


CacheKey = tuple[str, str]
CacheValue = tuple[str, float]


class InferenceCache:

    def __init__(self, capacity: int = 1024):

        if capacity < 1:
            raise ValueError(
                "Cache capacity must be positive"
            )

        self.capacity = capacity

        self._cache: OrderedDict[
            CacheKey, CacheValue
        ] = OrderedDict()

        self._lock = Lock()

        self._hits = 0
        self._misses = 0
        self._evictions = 0

    def get(
        self, key: CacheKey
    ) -> CacheValue | None:

        with self._lock:

            if key not in self._cache:

                self._misses += 1

                return None

            self._hits += 1

            self._cache.move_to_end(key)

            return self._cache[key]

    def put(
        self,
        key: CacheKey,
        value: CacheValue
    ) -> None:

        with self._lock:

            self._cache[key] = value

            self._cache.move_to_end(key)

            if len(self._cache) > self.capacity:

                self._cache.popitem(last=False)

                self._evictions += 1

    def clear(self) -> None:

        with self._lock:

            self._cache.clear()

            self._hits = 0
            self._misses = 0
            self._evictions = 0

    def stats(self) -> dict:

        with self._lock:

            total = self._hits + self._misses

            hit_rate = (
                self._hits / total
                if total > 0
                else 0.0
            )

            return {
                "capacity": self.capacity,
                "size": len(self._cache),
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
                "hit_rate": hit_rate
            }
