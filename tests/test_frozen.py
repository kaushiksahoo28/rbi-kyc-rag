"""The instructions were frozen before the 14 fresh questions were seen. Any change to them fails here."""
import hashlib
import json

from rag.answer import CHECK_RULES, CHECK_SCHEMA, RULES, SCHEMA


def fingerprint(instructions, schema):
    return hashlib.sha256((instructions + json.dumps(schema)).encode("utf-8")).hexdigest()


def test_the_instructions_have_not_changed_since_the_freeze():
    assert fingerprint(RULES, SCHEMA) == "959e78d462cc1e896b979eb7502ab18677876a966e780e1b6836c6e316d9ccfb"
    assert fingerprint(CHECK_RULES, CHECK_SCHEMA) == "97e9001210c5453c2ee5db8c3b5b0474c4efd578df719a440fb3a508b6c61e3d"
