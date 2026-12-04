"""Build DeepSelect @bfa4507d for sm_90a only: re-enable the commented sm_90a gencode, drop sm_100a/sm_103a."""
import sys
from pathlib import Path

path = Path(sys.argv[1]) / "setup.py"
src = path.read_text()
old90 = '# "-gencode", "arch=compute_90a,code=sm_90a",'
assert old90 in src, "sm_90a gencode line not found"
src = src.replace(old90, '"-gencode", "arch=compute_90a,code=sm_90a",')
for line in ('"-gencode", "arch=compute_100a,code=sm_100a",', '"-gencode", "arch=compute_103a,code=sm_103a",'):
    assert line in src, line
    src = src.replace(line, "")
path.write_text(src)
print("patched", path)
