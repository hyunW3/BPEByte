"""Port of lingua ec6cd2f's root1/root2 placement into the SVT snapshot: every place that turned
bpe_online_placement into a byte offset ("root" -> 0, else 1) now uses the full table
{before_root: 1, root: 0, root1: -1, root2: -2}. rootN delays each boundary by N bytes (causal);
all call sites already clamp to n-1. Unknown placements raise instead of silently meaning 1."""
import sys
L = sys.argv[1]
TABLE = '{"before_root": 1, "root": 0, "root1": -1, "root2": -2}'


def sub(path, old, new, count):
    s = open(path).read()
    assert s.count(old) == count, (path, old, s.count(old))
    s = s.replace(old, new)
    open(path, "w").write(s)


rc = f"{L}/apps/aunet/data/regex_cutting.py"
bt = f"{L}/apps/aunet/data/byte_trie.py"
sub(rc, 'off = 0 if self.bpe_online_placement == "root" else 1',
    f'off = {TABLE}[self.bpe_online_placement]  # rootN = N bytes after root (lingua ec6cd2f)', 2)
sub(bt, 'off = 0 if self.placement == "root" else 1',
    f'off = {TABLE}[self.placement]  # rootN = N bytes after root (lingua ec6cd2f)', 2)
print("patched placement table")
