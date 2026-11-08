#!/usr/bin/env python3
"""
Synchronizes the local workspace to the GitHub repository using GitHub's REST API.
Bypasses Apple Git-157 delta packfile inflate errors on macOS.
"""

import os
import sys
import json
import base64
import subprocess
from pathlib import Path

REPO = "lqSky7/stroop-compression"
BRANCH = "main"

def run_cmd(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed: {cmd}\nStderr: {p.stderr}")
    return p.stdout.strip()

def gh_api(endpoint, method="GET", data=None):
    cmd = ["gh", "api", f"repos/{REPO}/{endpoint}", "-X", method]
    if data:
        cmd.extend(["--input", "-"])
        json_str = json.dumps(data)
        p = subprocess.run(cmd, input=json_str, capture_output=True, text=True)
    else:
        p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"gh api error ({method} {endpoint}): {p.stderr}")
    return json.loads(p.stdout) if p.stdout else {}

def push_commit_with_files(files_dict, commit_message):
    """
    files_dict: mapping of repo-relative path to (content_bytes, mode)
    """
    print(f"Syncing {len(files_dict)} files to {REPO}:{BRANCH}...")
    
    # 1. Get latest commit SHA on BRANCH
    ref = gh_api(f"git/ref/heads/{BRANCH}")
    latest_commit_sha = ref["object"]["sha"]
    commit_obj = gh_api(f"git/commits/{latest_commit_sha}")
    base_tree_sha = commit_obj["tree"]["sha"]
    print(f"Base commit: {latest_commit_sha[:8]}, Base tree: {base_tree_sha[:8]}")

    # 2. Create blobs for each file
    tree_items = []
    for rel_path, (data_bytes, mode) in files_dict.items():
        b64_content = base64.b64encode(data_bytes).decode("ascii")
        blob_resp = gh_api("git/blobs", method="POST", data={
            "content": b64_content,
            "encoding": "base64"
        })
        tree_items.append({
            "path": rel_path,
            "mode": mode,
            "type": "blob",
            "sha": blob_resp["sha"]
        })
        print(f"  + Uploaded blob: {rel_path} ({len(data_bytes)} bytes)")

    # 3. Create tree
    tree_resp = gh_api("git/trees", method="POST", data={
        "base_tree": base_tree_sha,
        "tree": tree_items
    })
    new_tree_sha = tree_resp["sha"]
    print(f"Created new tree: {new_tree_sha[:8]}")

    # 4. Create commit
    commit_resp = gh_api("git/commits", method="POST", data={
        "message": commit_message,
        "tree": new_tree_sha,
        "parents": [latest_commit_sha]
    })
    new_commit_sha = commit_resp["sha"]
    print(f"Created commit: {new_commit_sha[:8]}")

    # 5. Update branch ref
    gh_api(f"git/refs/heads/{BRANCH}", method="PATCH", data={
        "sha": new_commit_sha,
        "force": False
    })
    print(f"Successfully updated {BRANCH} -> {new_commit_sha[:8]}")

    # 6. Fast-forward local git if on main
    subprocess.run(f"git fetch origin {BRANCH} && git reset --hard {new_commit_sha}", shell=True, capture_output=True)
    return new_commit_sha

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python sync_to_github.py '<commit message>' <file1> [file2 ...]")
        sys.exit(1)
    msg = sys.argv[1]
    paths = sys.argv[2:]
    to_push = {}
    for p in paths:
        path_obj = Path(p)
        if not path_obj.exists():
            print(f"Warning: {p} does not exist, skipping")
            continue
        rel = os.path.relpath(path_obj.resolve(), Path.cwd().resolve())
        is_exec = os.access(path_obj, os.X_OK)
        mode = "100755" if is_exec else "100644"
        with open(path_obj, "rb") as f:
            to_push[rel] = (f.read(), mode)
    push_commit_with_files(to_push, msg)
