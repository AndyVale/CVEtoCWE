from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from build_dataset.dataset.cwe import load_view_cwes, load_view_definitions


class CweCsvTests(unittest.TestCase):
    def test_identifiers_support_standard_and_padded_headers(self):
        variants = [
            'ID,CWE-ID,Name,Weakness Abstraction,Status,Description\n'
            '20,Input Validation,Class,Stable,Definition 20,extended\n'
            '79,Cross-site Scripting,Class,Stable,Definition 79,extended\n',
            '\ufeffID  , CWE-ID , Name , Weakness Abstraction , Status , Description \n'
            '  20 , "Input Validation, General" , Class , Stable , "Receives input, but does not validate it." , extended\n'
            ' CWE-79 , "Cross-site Scripting" , Class , Stable , "Accepts input, causing script execution." , extended\n',
        ]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "1003.csv"
            for contents in variants:
                with self.subTest(padded=contents.startswith('\ufeff')):
                    path.write_text(contents, encoding="utf-8")
                    self.assertEqual(load_view_cwes(path), {"CWE-20", "CWE-79"})

    def test_padding_does_not_break_quoted_names_and_descriptions(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "1003.csv"
            path.write_text(
                '\ufeffID  , CWE-ID , Name , Weakness Abstraction , Status , Description \n'
                '  20 , "Input Validation, General" , Class , Stable , "Receives input, but does not validate it." , extended\n',
                encoding="utf-8",
            )
            definition = load_view_definitions(path)["CWE-20"]
            self.assertEqual(definition.name, "Input Validation, General")
            self.assertEqual(definition.description, "Receives input, but does not validate it.")


if __name__ == "__main__":
    unittest.main()
