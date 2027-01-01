"""Build two optional, offline-only script tags compatible with QStudio.file()."""
from pathlib import Path
import base64,json,gzip
DB=Path(__file__).resolve().parent/"records"


def data(name):
    return json.loads((DB/(name+".json")).read_text())


def emit(name,value):
    blob=json.dumps(value,ensure_ascii=False,separators=(",",":")).encode()
    text=base64.b64encode(gzip.compress(blob,mtime=0)).decode()
    (DB/(name+".js")).write_text('globalThis.QData??={};QData.'+name+'="'+text+'";\n')


if __name__=="__main__":
    emit("look",{k:data(k) for k in ("readers","overview","examples")})
    emit("proof",dict(**data("truth"),cells=list(gzip.decompress((DB/"truth.gz").read_bytes()))))
