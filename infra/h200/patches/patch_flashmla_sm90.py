"""Rename FlashMLA @15f13e5 (the last revision with csrc/sm90) to the `flash_mla_sm90` package so it installs next to
the pinned sm100-only `flash_mla`. Only names change; no kernel source is edited."""
import sys
from pathlib import Path

root = Path(sys.argv[1])
(root / "flash_mla").rename(root / "flash_mla_sm90")
setup = root / "setup.py"
src = setup.read_text()
for old, new in (('name="flash_mla.cuda"', 'name="flash_mla_sm90.cuda"'),
                 ("find_packages(include=['flash_mla'])", "find_packages(include=['flash_mla_sm90'])"),
                 ('name="flash_mla",', 'name="flash_mla_sm90",')):
    assert old in src, old
    src = src.replace(old, new)
setup.write_text(src)
for py in (root / "flash_mla_sm90").glob("*.py"):
    text = py.read_text().replace("import flash_mla.cuda", "import flash_mla_sm90.cuda").replace(
        "from flash_mla.", "from flash_mla_sm90.")
    py.write_text(text)
print("renamed flash_mla -> flash_mla_sm90")
