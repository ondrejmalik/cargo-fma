"""Issue collection regression tests for governance decisions."""
import json
import unittest
from unittest.mock import patch

from scripts.gh_ci import config


def issue(number, labels, milestone=None):
    return {
        "number": number, "title": f"Issue {number}", "body": "body", "state": "OPEN",
        "milestone": None if milestone is None else {"number": milestone, "title": "active", "state": "OPEN"},
        "labels": {"totalCount": len(labels), "pageInfo": {"hasNextPage": False},
                   "nodes": [{"name": label} for label in labels]},
    }


def response(nodes, *, count, cursor=None):
    return json.dumps({"data": {"repository": {"issues": {
        "nodes": nodes, "totalCount": count,
        "pageInfo": {"hasNextPage": cursor is not None, "endCursor": cursor},
    }}}})


class IssueListingTests(unittest.TestCase):
    def test_paginated_unfiltered_graphql_collection_filters_exactly_locally(self):
        first = response([issue(1, ["roadmap", "stage:active"], 2),
                          issue(2, ["roadmap"], 1)], count=4, cursor="next")
        second = response([issue(3, ["roadmap", "stage:active"], 1),
                           issue(4, ["roadmap", "stage:active-extra"], 1)], count=4)
        with patch.object(config, "gh", side_effect=[first, second]) as gh:
            found = config.pages("owner/repo", "issues?state=open&milestone=1&labels=roadmap,stage%3Aactive")
        self.assertEqual(found, [{"number": 3, "title": "Issue 3", "body": "body", "state": "open",
                                  "milestone": {"number": 1, "title": "active", "state": "open"},
                                  "labels": [{"name": "roadmap"}, {"name": "stage:active"}]}])
        self.assertIn("cursor=next", gh.call_args_list[1].args)
        self.assertNotIn("cursor=next", gh.call_args_list[0].args)

    def test_incomplete_or_duplicate_issue_collection_fails_closed(self):
        cases = [
            [response([], count=1)],
            [response([issue(1, [])], count=2, cursor="next"), response([issue(1, [])], count=2)],
            [response([issue(1, [])], count=2, cursor="next"), response([], count=1)],
            [json.dumps({"data": {"repository": None}, "errors": [{"message": "forbidden"}]})],
        ]
        for replies in cases:
            with self.subTest(replies=replies), patch.object(config, "gh", side_effect=replies):
                with self.assertRaises(RuntimeError):
                    config.pages("owner/repo", "issues?state=open")

    def test_partial_nested_labels_cannot_hide_claim_reservation(self):
        item = issue(2, ["ready"])
        item["labels"]["pageInfo"]["hasNextPage"] = True
        item["labels"]["totalCount"] = 2
        with patch.object(config, "gh", return_value=response([item], count=1)):
            with self.assertRaises(RuntimeError):
                config.pages("owner/repo", "issues?state=open&labels=in-progress")

    def test_non_issue_collections_keep_rest_pagination(self):
        with patch.object(config, "gh", return_value='[[{"id": 17}]]') as gh:
            self.assertEqual(config.pages("owner/repo", "issues/comments?sort=created"), [{"id": 17}])
        self.assertEqual(gh.call_args.args, ("api", "--paginate", "--slurp", "repos/owner/repo/issues/comments?sort=created&per_page=100"))


if __name__ == "__main__":
    unittest.main()
