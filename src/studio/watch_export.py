"""Export a signed shift. JSON-normalize array fields before the original comparison."""

from __future__ import annotations
import json
from fieldshift import Stream, DIR, freeze, release, text


class Export:
    def __init__(self):
        self.log = self
        self.source = Stream(DIR)

    def details(self, asset, t, include_raw=True):
        return json.loads(text(self.source.log.details(asset, t, include_raw=include_raw)))


if __name__ == "__main__":
    freeze()
    release(Export())
