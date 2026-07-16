"""Tool registry: schemas and dispatch."""

import os
import tempfile
import unittest

from agent_loop.tools import build_default_registry


class SchemaTests(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = build_default_registry()

    def test_all_tools_present(self) -> None:
        names = {schema["name"] for schema in self.registry.schemas()}
        self.assertEqual(
            names, {"calculator", "read_file", "list_directory", "fetch_url"}
        )

    def test_schemas_are_well_formed(self) -> None:
        for schema in self.registry.schemas():
            self.assertIn("name", schema)
            self.assertIn("description", schema)
            self.assertEqual(schema["input_schema"]["type"], "object")
            self.assertIn("properties", schema["input_schema"])


class DispatchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = build_default_registry()

    def test_unknown_tool_is_error(self) -> None:
        result = self.registry.dispatch("does_not_exist", {})
        self.assertTrue(result.is_error)
        self.assertIn("Unknown tool", result.content)

    def test_read_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "hello.txt")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("hi there")
            result = self.registry.dispatch("read_file", {"path": path})
            self.assertFalse(result.is_error)
            self.assertEqual(result.content, "hi there")

    def test_read_missing_file_is_error(self) -> None:
        result = self.registry.dispatch("read_file", {"path": "/no/such/file.txt"})
        self.assertTrue(result.is_error)

    def test_list_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            open(os.path.join(directory, "a.txt"), "w").close()
            os.mkdir(os.path.join(directory, "sub"))
            result = self.registry.dispatch("list_directory", {"path": directory})
            self.assertFalse(result.is_error)
            self.assertIn("a.txt", result.content)
            self.assertIn("sub/", result.content)

    def test_fetch_url_rejects_non_http_scheme(self) -> None:
        result = self.registry.dispatch("fetch_url", {"url": "file:///etc/passwd"})
        self.assertTrue(result.is_error)


if __name__ == "__main__":
    unittest.main()
