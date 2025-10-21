# -*- coding: utf-8 -*-
from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from jsonschema import Draft202012Validator, exceptions as js_exceptions

def load_schema(schema_path: Path) -> Dict[str, Any]:
    with open(schema_path, "r", encoding="utf-8") as f:
        return json.load(f)

def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def validate_object(obj: Dict[str, Any], schema: Dict[str, Any]) -> Tuple[bool, List[str]]:
    validator = Draft202012Validator(schema)
    errors = []
    for err in sorted(validator.iter_errors(obj), key=lambda e: e.path):
        loc = ".".join([str(x) for x in err.path]) or "<root>"
        errors.append(f"{loc}: {err.message}")
    return (len(errors) == 0, errors)

def validate_file(json_path: Path, schema_path: Path) -> Tuple[bool, List[str]]:
    try:
        schema = load_schema(schema_path)
        obj = load_json(json_path)
        return validate_object(obj, schema)
    except (OSError, js_exceptions.SchemaError, js_exceptions.ValidationError, json.JSONDecodeError) as e:
        return (False, [f"Exception: {type(e).__name__}: {e}"])
