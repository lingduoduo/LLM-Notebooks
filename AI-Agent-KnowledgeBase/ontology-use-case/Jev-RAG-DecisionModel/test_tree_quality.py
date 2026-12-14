import unittest

from tree_quality import audit_keyword_tree


class TreeQualityTest(unittest.TestCase):
    def test_reports_empty_and_fallback_nodes_without_judging_root_label(self):
        data = {"tree": {"id": "root", "description": "All keywords", "children": [
            {"id": "blank", "description": " ", "children": []},
            {"id": "fallback", "description": "Terms such as: a", "description_source": "fallback",
             "children": [{"id": "a", "keyword": "a"}]}]}}
        report = audit_keyword_tree(data)
        self.assertEqual(report["leaf_count"], 1)
        self.assertEqual(report["max_depth"], 2)
        self.assertEqual([(issue["node_id"], issue["code"]) for issue in report["issues"]],
                         [("blank", "empty_description"), ("blank", "empty_branch"),
                          ("fallback", "fallback_description")])

    def test_malformed_tree_reports_validation_error(self):
        for data in ({}, {"tree": {"id": "r", "children": {}}},
                     {"meta": {"split_over": 0}, "tree": {"id": "r"}}):
            with self.subTest(data=data), self.assertRaises(ValueError):
                audit_keyword_tree(data)
