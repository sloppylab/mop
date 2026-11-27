#!/usr/bin/env python3 -I
"""Generate configs/dclm_plus.yaml = vendor dclm config + a doc-level regex_text_filter built from configs/banlist_botwall.txt.
Run from conveyor/:  python3 -I configs/make_dclm_plus.py"""
import re
root = __file__.rsplit('/configs/', 1)[0] if '/configs/' in __file__ else '.'
ban = [l.rstrip('\n') for l in open(f'{root}/configs/banlist_botwall.txt') if l.strip() and not l.startswith('#')]
anywhere, head = [], {}
for l in ban:
    m = re.match(r'@head:(\d+) (.*)$', l)
    if m: head.setdefault(int(m[1]), []).append(m[2])
    else: anywhere.append(l)
alts = ['(?:' + '|'.join(re.escape(p) for p in anywhere) + ')']
for n, ps in head.items():
    alts.append('\\A.{0,%d}?(?m:^)(?:' % n + '|'.join(re.escape(p) for p in ps) + ')')
rx = '(?is)' + '|'.join(alts)
# regex crate: escape() of python also escapes spaces/'-' etc, which rust regex accepts ('\ ' is valid, '\-' is valid)
rx = rx.replace("\\'", "'")
base = open(f'{root}/vendor/datamap-rs/configs/dclm/dclm_config.yaml').read()
marker = '  - name: newline_removal_modifier'
step = ("  # --- dclm_plus: doc-level bot-wall / challenge-page banlist (configs/banlist_botwall.txt) ---\n"
        "  - name: regex_text_filter\n    kwargs:\n      text_field: text\n      remove_matches: true\n"
        "      regex_string: '%s'\n") % rx.replace("'", "''")
assert base.count(marker) == 1
out = base.replace('name: dclm\n', 'name: dclm_plus\n', 1).replace(marker, step + marker)
open(f'{root}/configs/dclm_plus.yaml', 'w').write(out)
print('regex chars', len(rx), 'entries', len(ban))
