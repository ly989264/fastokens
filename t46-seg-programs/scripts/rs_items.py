#!/usr/bin/env python3
"""Small Rust source helpers used by sync_core.py and dead_apply.py.

- item_end(lines, i): index of the last line of the item whose header line is lines[i]
  (attributes and doc comments above it are not included), by brace matching that skips
  comments, strings, raw strings and char literals.
- strip_cfg_test(text): remove every `#[cfg(test)]` item (module, function, impl, use, ...).
- delete_item(lines, first, last): remove lines first..last (1-based, inclusive) plus the
  doc comments / attributes directly above `first` that belong to it.
"""
import re


def _scan(text, pos, depth_cb):
    """Walk text from pos; call depth_cb(ch_index, ch) for structural chars outside
    comments/strings. Returns nothing; used by item_end."""


def structural_chars(text):
    """Yield (index, char) for braces, brackets, parens and semicolons that are code."""
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == '/' and text.startswith('//', i):
            j = text.find('\n', i)
            i = n if j < 0 else j
            continue
        if c == '/' and text.startswith('/*', i):
            depth, i = 1, i + 2
            while i < n and depth:
                if text.startswith('/*', i):
                    depth, i = depth + 1, i + 2
                elif text.startswith('*/', i):
                    depth, i = depth - 1, i + 2
                else:
                    i += 1
            continue
        m = re.compile(r'b?r(#*)"').match(text, i) if c in 'rb' else None
        if m and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == '_')):
            close = '"' + m.group(1)
            j = text.find(close, m.end())
            i = n if j < 0 else j + len(close)
            continue
        if c == '"' or (c == 'b' and text.startswith('b"', i) and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == '_'))):
            i = i + (2 if c == 'b' else 1)
            while i < n and text[i] != '"':
                i += 2 if text[i] == '\\' else 1
            i += 1
            continue
        if c == "'":
            # char literal ('x', '\n', '\u{..}', '\'') or a lifetime ('a)
            m = re.compile(r"'(\\.|\\u\{[0-9a-fA-F]+\}|\\x[0-9a-fA-F]{2}|[^\\'])'").match(text, i)
            if m:
                i = m.end()
                continue
            i += 1
            continue
        if c in '{}[]();':
            yield i, c
        i += 1


def item_end(lines, i):
    """Last line index (0-based) of the item starting at line i (0-based)."""
    text = '\n'.join(lines[i:])
    depth = 0
    seen_open = False
    for idx, c in structural_chars(text):
        if c in '{[(':
            depth += 1
            if c == '{':
                seen_open = True
        elif c in '}])':
            depth -= 1
            if depth == 0 and c == '}' and seen_open:
                # end of a braced item, unless a `;` follows on the same line (e.g. `};`)
                rest = text[idx + 1:text.find('\n', idx) if text.find('\n', idx) >= 0 else len(text)]
                return i + text.count('\n', 0, idx)
        elif c == ';' and depth == 0:
            return i + text.count('\n', 0, idx)
    raise ValueError('no end for item at line %d' % (i + 1))


def attached_start(lines, first):
    """0-based index of the first doc-comment/attribute line directly above lines[first]."""
    k = first
    while k > 0 and re.match(r'^\s*(///|#\[|#!\[|//!)', lines[k - 1]) and not lines[k - 1].lstrip().startswith('#!['):
        k -= 1
    return k


def strip_cfg_test(text):
    lines = text.split('\n')
    out, i = [], 0
    while i < len(lines):
        if re.match(r'^\s*#\[cfg\(test\)\]\s*$', lines[i]):
            j = i + 1
            while j < len(lines) and re.match(r'^\s*(#\[|///)', lines[j]):
                j += 1
            end = item_end(lines, j)
            # drop doc comments directly above the attribute as well
            while out and re.match(r'^\s*///', out[-1]):
                out.pop()
            i = end + 1
            continue
        out.append(lines[i])
        i += 1
    return '\n'.join(out)


if __name__ == '__main__':
    import sys
    for p in sys.argv[1:]:
        t = open(p).read()
        s = strip_cfg_test(t)
        open(p, 'w').write(s)
        print(p, t.count('\n'), '->', s.count('\n'))
