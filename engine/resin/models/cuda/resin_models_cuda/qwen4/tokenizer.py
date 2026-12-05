"""Native ``tokenizers`` tokenizer from Qwen4's tiktoken checkpoint files.

The checkpoint ships ``tiktoken.model`` (base64 token, rank per line) and a custom
``Qwen4Tokenizer`` class (remote code). Resin's native recipe needs a serializable
tokenizer, so this rebuilds the same byte-level BPE the way transformers'
``TikTokenConverter`` does (ranks become ids, merges are recovered from ranks), with
the pre-tokenization regex and special tokens from ``tokenizer_config.json``. Any id
that does not land where the checkpoint says is an error.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path


def _bytes_to_unicode() -> dict[int, str]:
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    characters = printable[:]
    extra = 0
    for byte in range(256):
        if byte not in printable:
            printable.append(byte)
            characters.append(256 + extra)
            extra += 1
    return dict(zip(printable, map(chr, characters), strict=True))


def load_ranks(path: Path) -> dict[bytes, int]:
    ranks: dict[bytes, int] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        token, rank = line.split()
        ranks[base64.b64decode(token)] = int(rank)
    return ranks


def build_tokenizer(checkpoint: Path):
    from tokenizers import AddedToken, Regex, Tokenizer, decoders, pre_tokenizers
    from tokenizers.models import BPE

    config = json.loads((checkpoint / "tokenizer_config.json").read_text())
    ranks = load_ranks(checkpoint / "tiktoken.model")
    if sorted(ranks.values()) != list(range(len(ranks))):
        raise ValueError("tiktoken ranks are not a dense 0..N-1 range")
    encoder = _bytes_to_unicode()

    def text(token: bytes) -> str:
        return "".join(encoder[byte] for byte in token)

    vocab = {text(token): rank for token, rank in ranks.items()}
    merges = []
    for token, rank in ranks.items():
        if len(token) == 1:
            continue
        local = [
            (token[:split], token[split:], rank)
            for split in range(1, len(token))
            if token[:split] in ranks and token[split:] in ranks
        ]
        local.sort(key=lambda item: (ranks[item[0]], ranks[item[1]]))
        merges.extend(local)
    merges.sort(key=lambda item: item[2])
    model = BPE(
        vocab,
        [(text(left), text(right)) for left, right, _ in merges],
        fuse_unk=False,
    )
    tokenizer = Tokenizer(model)
    if hasattr(tokenizer.model, "ignore_merges"):
        tokenizer.model.ignore_merges = True
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(
                Regex(config["pretokenize_regex"]), behavior="isolated", invert=False
            ),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tokenizer.decoder = decoders.ByteLevel()
    added = sorted(
        ((int(index), entry) for index, entry in config["added_tokens_decoder"].items()),
        key=lambda item: item[0],
    )
    if added and added[0][0] != len(ranks):
        raise ValueError("special token ids do not follow the BPE ranks")
    for index, entry in added:
        token = AddedToken(
            entry["content"],
            lstrip=entry["lstrip"],
            rstrip=entry["rstrip"],
            single_word=entry["single_word"],
            normalized=entry["normalized"],
            special=entry["special"],
        )
        if entry["special"]:
            tokenizer.add_special_tokens([token])
        else:
            tokenizer.add_tokens([token])
        if tokenizer.token_to_id(entry["content"]) != index:
            raise ValueError(f"special token {entry['content']!r} did not get id {index}")
    return tokenizer


def publish_tokenizer_json(checkpoint: Path, tokenizer) -> Path:
    """Write ``tokenizer`` as ``checkpoint/tokenizer.json`` for tools that load it by path.

    The checkpoint ships no ``tokenizer.json`` (its tokenizer is remote-code tiktoken), while
    serving harnesses read one next to the weights. The file is derived only from the
    checkpoint's own ``tiktoken.model`` and ``tokenizer_config.json`` (``build_tokenizer``), so
    it is replaced whenever its content differs, and written atomically (temporary file in the
    same directory, then rename) so a concurrent reader never sees a partial file. The
    checkpoint's ``Qwen4Tokenizer`` is a slow tokenizer with no fast class in ``auto_map``, so
    ``AutoTokenizer`` does not read this file.
    """
    import os
    import tempfile

    target = Path(checkpoint) / "tokenizer.json"
    content = tokenizer.to_str()
    if target.is_file() and target.read_text() == content:
        return target
    descriptor, temporary = tempfile.mkstemp(
        dir=target.parent, prefix=".tokenizer.json.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "w") as stream:
            stream.write(content)
        os.replace(temporary, target)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    print(f"[qwen4] wrote {target} from tiktoken.model ({len(content)} bytes)", flush=True)
    return target


__all__ = ["build_tokenizer", "load_ranks", "publish_tokenizer_json"]
