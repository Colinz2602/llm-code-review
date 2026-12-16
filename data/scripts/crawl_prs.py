import argparse
import json
import os
import pathlib
import time
from datetime import datetime

import requests

REPOS = {
    "python": [
        "tiangolo/fastapi",
        "django/django",
        "psf/requests",
        "pallets/flask",
        "pandas-dev/pandas",
        "scikit-learn/scikit-learn",
        "encode/httpx",
        "pydantic/pydantic",
    ],
    "javascript": [
        "facebook/react",
        "expressjs/express",
        "vuejs/core",
        "axios/axios",
        "webpack/webpack",
        "eslint/eslint",
        "prettier/prettier",
        "jestjs/jest",
    ],
}

RAW = pathlib.Path("data/raw")
RAW.mkdir(parents=True, exist_ok=True)
TOKENS = [t.strip() for t in os.environ["GITHUB_TOKENS"].split(",") if t.strip()]

QUERY = """
query($owner:String!, $name:String!, $after:String) {
  rateLimit { remaining resetAt }
  repository(owner:$owner, name:$name) {
    pullRequests(states:MERGED, first:30, after:$after,
                 orderBy:{field:CREATED_AT, direction:DESC}) {
      pageInfo { hasNextPage endCursor }
      nodes {
        number title body mergedAt additions deletions changedFiles
        baseRefOid headRefOid
        author { login __typename }
        files(first:50) { nodes { path additions deletions } }
        reviewThreads(first:30) { nodes {
          path line originalLine isOutdated
          comments(first:5) { nodes { body createdAt author { login __typename } } }
        } }
      }
    }
  }
}"""

state = {"i": 0}


def gql(variables, retries=6):
    for attempt in range(retries):
        tok = TOKENS[state["i"] % len(TOKENS)]
        try:
            r = requests.post(
                "https://api.github.com/graphql",
                json={"query": QUERY, "variables": variables},
                headers={"Authorization": f"bearer {tok}"},
                timeout=60,
            )
            if r.status_code == 401:
                raise SystemExit(
                    f"401 Bad credentials: kiểm tra GITHUB_TOKENS. Phản hồi: {r.text[:200]}"
                )
            if r.status_code in (502, 503, 504, 403, 429):
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
            data = r.json()
            if "errors" in data and "data" not in data:
                raise RuntimeError(str(data["errors"])[:200])
            rl = data["data"]["rateLimit"]
            if rl["remaining"] < 30:
                reset = datetime.fromisoformat(rl["resetAt"].replace("Z", "+00:00")).timestamp()
                if len(TOKENS) > 1:
                    state["i"] += 1
                else:
                    wait = max(0, reset - time.time()) + 5
                    print(f"[rate] sleep {wait:.0f}s")
                    time.sleep(wait)
            return data["data"]
        except SystemExit:
            raise
        except Exception as e:
            wait = 2**attempt * 3
            print(f"[retry {attempt}] {e} -> sleep {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError("GraphQL failed")


def crawl(repo, max_prs):
    owner, name = repo.split("/")
    out = RAW / f"{owner}__{name}.jsonl"
    cur = RAW / f"{owner}__{name}.cursor"
    after = cur.read_text().strip() if cur.exists() else None
    n = sum(1 for _ in open(out)) if out.exists() else 0
    while n < max_prs:
        d = gql({"owner": owner, "name": name, "after": after})
        prs = d["repository"]["pullRequests"]
        with open(out, "a") as f:
            for pr in prs["nodes"]:
                pr["repo"] = repo
                f.write(json.dumps(pr, ensure_ascii=False) + "\n")
        n += len(prs["nodes"])
        after = prs["pageInfo"]["endCursor"]
        cur.write_text(after or "")
        print(f"{repo}: {n} PRs")
        if not prs["pageInfo"]["hasNextPage"]:
            break


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-prs", type=int, default=500)
    a = ap.parse_args()
    for repos in REPOS.values():
        for r in repos:
            crawl(r, a.max_prs)
