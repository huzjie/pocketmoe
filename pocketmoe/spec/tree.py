"""Draft trees: verify several candidate continuations in one target pass.

A linear draft verifies K tokens in K target forwards (one per position, each
conditioned on the accepted prefix). A tree verifies several branches sharing a
prefix in *one* batched pass, because attention can be masked to the branch.

The cost model that matters: a tree with B branches and depth D costs one pass
over B*D positions, but positions at the same depth share a target forward in a
batched implementation, so effective target calls ~ D (not B*D). This module
keeps the accounting honest in terms of *positions* and lets the caller divide by
the batch width it can actually sustain.
"""
from dataclasses import dataclass, field


@dataclass
class Node:
    token: int
    parent: int = -1
    depth: int = 0
    children: list = field(default_factory=list)


class DraftTree(object):
    def __init__(self):
        self.nodes = []

    def add(self, token, parent=-1):
        depth = 0 if parent < 0 else self.nodes[parent].depth + 1
        self.nodes.append(Node(token, parent, depth))
        if parent >= 0:
            self.nodes[parent].children.append(len(self.nodes) - 1)
        return len(self.nodes) - 1

    def path_to(self, idx):
        out = []
        while idx >= 0:
            out.append(self.nodes[idx].token)
            idx = self.nodes[idx].parent
        return list(reversed(out))

    @property
    def depth(self):
        return max((n.depth for n in self.nodes), default=0) + (1 if self.nodes else 0)

    @property
    def width(self):
        leaf_depths = {}
        for n in self.nodes:
            leaf_depths.setdefault(n.depth, 0)
            leaf_depths[n.depth] += 1
        return max(leaf_depths.values()) if leaf_depths else 0

    def describe(self):
        return {"nodes": len(self.nodes), "depth": self.depth, "width": self.width,
                "positions_verified": len(self.nodes)}


def build(branches):
    """Build a tree from a list of token paths: [[a,b],[a,c],[d]]."""
    tree = DraftTree()
    root_children = {}
    for path in branches:
        parent = -1
        for depth, tok in enumerate(path):
            key = (parent, tok)
            if key in root_children:
                parent = root_children[key]
                continue
            parent = tree.add(tok, parent)
            root_children[key] = parent
    return tree


def cost(nodes, batch_width=1):
    """Target passes needed: positions / batch width, rounded up."""
    return max(1, -(-nodes // max(1, batch_width)))
